"""
Networked PPO with GNN Communication (Track 1 / Track 2)
Agents exchange observation embeddings over static or dynamic k-hop graph neighborhoods.
"""
from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from src.models.actors import DecentralizedMLPActor
from src.models.critics import DecentralizedMLPCritic
from src.models.gnn_comm import GNNCommunicationLayer
from .base import (
    MultiAgentRolloutBuffer,
    compute_gae,
    masked_mean,
    count_trainable_params,
    to_cpu_tensor,
)


def _count_off_diag_edges(adj_tensor: torch.Tensor) -> int:
    N = adj_tensor.shape[0]
    eye = torch.eye(N, device=adj_tensor.device)
    return int(((adj_tensor > 0).float() * (1.0 - eye)).sum().item())


class NetworkedPPOTrainer:
    """
    Networked Actor-Critic with static/time-varying k-hop GNN communication.
    Agents aggregate messages from their k-hop graph neighborhood.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        k_hops: int = 1,
        gnn_dim: int = 64,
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
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.epochs = epochs
        self.k_hops = k_hops
        self.device = torch.device(device)

        self.gnn = GNNCommunicationLayer(obs_dim, gnn_dim, k_hops=k_hops).to(self.device)
        self.actor = DecentralizedMLPActor(gnn_dim, act_dim, hidden_dim=gnn_dim).to(self.device)
        self.critic = DecentralizedMLPCritic(gnn_dim, hidden_dim=gnn_dim).to(self.device)

        all_params = (
            list(self.gnn.parameters())
            + list(self.actor.parameters())
            + list(self.critic.parameters())
        )
        self.optimizer = optim.Adam(all_params, lr=lr)

        self.buffer = MultiAgentRolloutBuffer()
        self.last_comm_cost: float = 1.0
        self.last_hard_comm_cost: float = 1.0
        self.last_discrete_messages: float = 0.0

    def reset_episode(self, num_agents: Optional[int] = None) -> None:
        pass

    def set_progress(self, progress: float) -> None:
        pass

    def count_parameters(self) -> int:
        return count_trainable_params([self.gnn, self.actor, self.critic])

    def compute_value(self, obs_tensor: torch.Tensor, adj_tensor: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            node_emb = self.gnn(obs_tensor, adj_tensor)
            return self.critic(node_emb)

    def encode_and_act(
        self,
        obs_tensor: torch.Tensor,
        adj_tensor: torch.Tensor,
        eval_mode: bool = False,
    ):
        with torch.no_grad():
            node_emb = self.gnn(obs_tensor, adj_tensor)
            actions, log_probs = self.actor.get_action(node_emb, deterministic=eval_mode)
            values = self.critic(node_emb)
        return actions, log_probs, values, node_emb

    def select_action(
        self,
        obs_tensor: torch.Tensor,
        adj_tensor: torch.Tensor,
        eval_mode: bool = False,
        prev_action: Optional[torch.Tensor] = None,
    ):
        actions, log_probs, values, _ = self.encode_and_act(
            obs_tensor, adj_tensor, eval_mode=eval_mode
        )
        self.last_comm_cost = 1.0
        self.last_hard_comm_cost = 1.0
        self.last_discrete_messages = float(_count_off_diag_edges(adj_tensor) * self.k_hops)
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
        if has_next:
            next_vals_np = np.stack(
                [
                    nv.numpy() if nv is not None else np.zeros_like(values_np[0])
                    for nv in self.buffer.next_values
                ],
                axis=0,
            ).astype(np.float32)
        else:
            next_vals_np = None

        advantages, returns = compute_gae(
            rewards_np=rewards_np,
            values_np=values_np,
            next_values_np=next_vals_np,
            terminateds=self.buffer.terminateds,
            truncateds=self.buffer.truncateds,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )

        adv_t = torch.tensor(advantages, dtype=torch.float32, device=self.device).reshape(-1)
        returns_t = torch.tensor(returns, dtype=torch.float32, device=self.device).reshape(-1)

        if len(self.buffer.agent_masks) == T:
            mask_flat = torch.stack(self.buffer.agent_masks).to(self.device).reshape(-1)
        else:
            mask_flat = None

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
        total_entropy = 0.0
        all_params = (
            list(self.gnn.parameters())
            + list(self.actor.parameters())
            + list(self.critic.parameters())
        )

        for _ in range(self.epochs):
            node_emb = self.gnn(obs_t, adj_seq)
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
            )

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(all_params, 0.5)
            self.optimizer.step()

            total_actor_loss += actor_loss.item()
            total_critic_loss += critic_loss.item()
            total_entropy += ent_mean.item()

        self.buffer.clear()

        return {
            "actor_loss": total_actor_loss / self.epochs,
            "critic_loss": total_critic_loss / self.epochs,
            "entropy": total_entropy / self.epochs,
            "comm_cost": 1.0,
        }
