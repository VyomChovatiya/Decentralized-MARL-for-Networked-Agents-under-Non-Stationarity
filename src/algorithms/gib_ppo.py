"""
Graph Information Bottleneck PPO (GIB-PPO) Baseline (Track 3)
Variational message bottleneck compressing transmitted neighbor features with Gaussian KL
regularization to filter redundant or noisy communication channels.
"""
from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from src.models.actors import DecentralizedMLPActor
from src.models.critics import DecentralizedMLPCritic
from src.models.gat_comm import GATCommunicationLayer
from .base import (
    MultiAgentRolloutBuffer,
    compute_gae,
    masked_mean,
    count_trainable_params,
    to_cpu_tensor,
)


class GIBMessageEncoder(nn.Module):
    """Encodes local observations into variational Gaussian communication messages."""

    def __init__(self, obs_dim: int, msg_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, msg_dim),
            nn.Tanh(),
        )
        self.mu_head = nn.Linear(msg_dim, msg_dim)
        self.logvar_head = nn.Linear(msg_dim, msg_dim)

    def forward(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h).clamp(-6.0, 2.0)
        if deterministic or not self.training:
            msg = mu
        else:
            std = torch.exp(0.5 * logvar)
            msg = mu + std * torch.randn_like(std)
        # KL(N(mu, sigma^2) || N(0, I)) averaged over feature dims
        ib_kl = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).mean()
        return msg, ib_kl


class GIBPPOTrainer:
    """Graph Information Bottleneck PPO baseline."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        k_hops: int = 1,
        gnn_dim: int = 64,
        ib_beta: float = 0.015,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        epochs: int = 4,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.ib_beta = float(ib_beta)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.epochs = epochs
        self.k_hops = k_hops
        self.device = torch.device(device)

        self.msg_encoder = GIBMessageEncoder(obs_dim, gnn_dim).to(self.device)
        self.local_proj = nn.Linear(obs_dim, gnn_dim).to(self.device)
        self.comm_gnn = GATCommunicationLayer(
            gnn_dim, gnn_dim, k_hops=k_hops, num_heads=4
        ).to(self.device)
        self.actor = DecentralizedMLPActor(gnn_dim, act_dim, hidden_dim=gnn_dim).to(self.device)
        self.critic = DecentralizedMLPCritic(gnn_dim, hidden_dim=gnn_dim).to(self.device)

        self.all_params = (
            list(self.msg_encoder.parameters())
            + list(self.local_proj.parameters())
            + list(self.comm_gnn.parameters())
            + list(self.actor.parameters())
            + list(self.critic.parameters())
        )
        self.optimizer = optim.Adam(self.all_params, lr=lr)

        self.buffer = MultiAgentRolloutBuffer()
        self.last_edge_mask: Optional[np.ndarray] = None
        self.last_comm_cost: float = 1.0
        self.last_hard_comm_cost: float = 1.0
        self.last_discrete_messages: float = 0.0

    def reset_episode(self, num_agents: Optional[int] = None) -> None:
        pass

    def set_progress(self, progress: float) -> None:
        pass

    def count_parameters(self) -> int:
        return count_trainable_params(
            [self.msg_encoder, self.local_proj, self.comm_gnn, self.actor, self.critic]
        )

    def _encode(
        self, obs: torch.Tensor, adj: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        msg, ib_kl = self.msg_encoder(obs, deterministic=deterministic)
        comm_emb, attn = self.comm_gnn(msg, adj)
        node_emb = torch.tanh(self.local_proj(obs) + comm_emb)
        return node_emb, ib_kl, attn

    def compute_value(self, obs_tensor: torch.Tensor, adj_tensor: torch.Tensor) -> torch.Tensor:
        self.msg_encoder.eval()
        with torch.no_grad():
            node_emb, _, _ = self._encode(obs_tensor, adj_tensor, deterministic=True)
            val = self.critic(node_emb)
        return val

    def select_action(
        self,
        obs_tensor: torch.Tensor,
        adj_tensor: torch.Tensor,
        eval_mode: bool = False,
        prev_action: Optional[torch.Tensor] = None,
    ):
        self.msg_encoder.eval()
        with torch.no_grad():
            # Use deterministic bottleneck mean during rollout so PPO log-probs stay consistent
            node_emb, _, attn = self._encode(obs_tensor, adj_tensor, deterministic=True)
            actions, log_probs = self.actor.get_action(node_emb, deterministic=eval_mode)
            values = self.critic(node_emb)

            N = adj_tensor.shape[0]
            eye = torch.eye(N, device=adj_tensor.device)
            off_diag = ((adj_tensor > 0).float() * (1.0 - eye)).sum().item()
            self.last_edge_mask = attn.detach().cpu().numpy()
            self.last_comm_cost = 1.0
            self.last_hard_comm_cost = 1.0
            self.last_discrete_messages = float(off_diag * self.k_hops)
        return actions, log_probs, values

    def store_transition(
        self,
        obs,
        action,
        log_prob,
        reward,
        done,
        val,
        adj=None,
        terminated: Optional[bool] = None,
        truncated: bool = False,
        next_val=None,
        agent_mask=None,
        edge_mask=None,
        edge_probs=None,
        prev_action=None,
    ):
        self.buffer.obs.append(to_cpu_tensor(obs, torch.float32))
        self.buffer.actions.append(to_cpu_tensor(action, torch.int64))
        self.buffer.log_probs.append(to_cpu_tensor(log_prob, torch.float32))
        self.buffer.rewards.append(
            reward.detach().cpu().numpy().astype(np.float32)
            if isinstance(reward, torch.Tensor)
            else np.asarray(reward, dtype=np.float32)
        )
        is_trunc = bool(truncated)
        is_term = bool(done) and not is_trunc if terminated is None else bool(terminated)
        self.buffer.dones.append(bool(done))
        self.buffer.terminateds.append(is_term)
        self.buffer.truncateds.append(is_trunc)
        self.buffer.values.append(to_cpu_tensor(val, torch.float32))
        self.buffer.next_values.append(
            to_cpu_tensor(next_val, torch.float32) if next_val is not None else None
        )
        if adj is not None:
            self.buffer.adjs.append(to_cpu_tensor(adj, torch.float32))
        if agent_mask is not None:
            self.buffer.agent_masks.append(to_cpu_tensor(agent_mask, torch.float32))

    def update(self, adj_tensor: Optional[torch.Tensor] = None) -> Dict[str, float]:
        if len(self.buffer.rewards) == 0:
            return {}

        obs_t = torch.stack(self.buffer.obs).to(self.device)
        actions_t = torch.stack(self.buffer.actions).to(self.device)
        old_log_probs_t = torch.stack(self.buffer.log_probs).to(self.device)
        values_t = torch.stack(self.buffer.values).to(self.device)
        rewards_np = np.stack(self.buffer.rewards, axis=0).astype(np.float32)

        T = len(self.buffer.rewards)
        if len(self.buffer.adjs) == T:
            adj_seq = torch.stack(self.buffer.adjs).to(self.device)
        elif adj_tensor is not None:
            adj_seq = adj_tensor.to(self.device)
        elif len(self.buffer.adjs) > 0:
            adj_seq = self.buffer.adjs[0].to(self.device)
        else:
            adj_seq = torch.eye(obs_t.shape[1], device=self.device)

        values_np = values_t.detach().cpu().numpy()
        has_next = any(nv is not None for nv in self.buffer.next_values)
        next_vals_np = (
            np.stack(
                [
                    nv.numpy() if nv is not None else np.zeros_like(values_np[0])
                    for nv in self.buffer.next_values
                ],
                axis=0,
            ).astype(np.float32)
            if has_next
            else None
        )

        advantages, returns = compute_gae(
            rewards_np,
            values_np,
            next_vals_np,
            self.buffer.terminateds,
            self.buffer.truncateds,
            self.gamma,
            self.gae_lambda,
        )

        adv_t = torch.tensor(advantages, dtype=torch.float32, device=self.device).reshape(-1)
        returns_t = torch.tensor(returns, dtype=torch.float32, device=self.device).reshape(-1)
        mask_flat = (
            torch.stack(self.buffer.agent_masks).to(self.device).reshape(-1)
            if len(self.buffer.agent_masks) == T
            else None
        )

        if adv_t.numel() > 1:
            if mask_flat is not None and mask_flat.sum() > 1:
                m_bool = mask_flat > 0.5
                adv_t = (adv_t - adv_t[m_bool].mean()) / adv_t[m_bool].std().clamp(min=0.5)
            else:
                adv_t = (adv_t - adv_t.mean()) / torch.clamp(adv_t.std(), min=0.5)

        actions_flat = actions_t.reshape(-1)
        old_log_probs_flat = old_log_probs_t.reshape(-1)

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_ib_loss = 0.0
        total_entropy = 0.0

        self.msg_encoder.train(True)
        for _ in range(self.epochs):
            node_emb, ib_kl, _ = self._encode(obs_t, adj_seq, deterministic=False)
            emb_flat = node_emb.reshape(-1, node_emb.shape[-1])

            new_log_probs, entropy = self.actor.evaluate_actions(emb_flat, actions_flat)
            ratio = torch.exp(new_log_probs - old_log_probs_flat)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * adv_t
            actor_loss = -masked_mean(torch.min(surr1, surr2), mask_flat)
            ent_mean = masked_mean(entropy, mask_flat)

            values_pred = self.critic(emb_flat)
            critic_loss = 0.5 * masked_mean((values_pred - returns_t) ** 2, mask_flat)

            loss = (
                actor_loss
                + self.value_coef * critic_loss
                - self.entropy_coef * ent_mean
                + self.ib_beta * ib_kl
            )
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.all_params, 0.5)
            self.optimizer.step()

            total_actor_loss += actor_loss.item()
            total_critic_loss += critic_loss.item()
            total_ib_loss += ib_kl.item()
            total_entropy += ent_mean.item()

        self.buffer.clear()
        return {
            "actor_loss": total_actor_loss / self.epochs,
            "critic_loss": total_critic_loss / self.epochs,
            "ib_loss": total_ib_loss / self.epochs,
            "entropy": total_entropy / self.epochs,
            "comm_cost": 1.0,
        }
