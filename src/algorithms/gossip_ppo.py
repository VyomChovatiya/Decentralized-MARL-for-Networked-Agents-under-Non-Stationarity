"""
Non-Shared Independent PPO & DER-AC-Style Gossip Parameter Consensus PPO (Track 3)
Maintains N genuinely independent actor-critic policies (theta_1, ..., theta_N) with
optional staggered multi-timescale learning rates and Metropolis-Hastings neighbor
parameter averaging (Hu et al., Automatica 2024 inspiration).
"""
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from src.models.actors import DecentralizedMLPActor
from src.models.critics import DecentralizedMLPCritic
from .base import (
    MultiAgentRolloutBuffer,
    compute_gae,
    masked_mean,
    count_trainable_params,
    to_cpu_tensor,
)


class IndependentGossipPPOTrainer:
    """
    Truly non-shared decentralized per-agent PPO learners.
    - gossip_enabled=False ('independent_ppo'): zero communication, endogenous non-stationarity.
    - gossip_enabled=True  ('gossip_ppo'): Metropolis-Hastings neighbor parameter consensus.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_agents: int = 10,
        hidden_dim: int = 48,
        gossip_enabled: bool = False,
        gossip_alpha: float = 0.35,
        multi_timescale: bool = True,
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
        self.num_agents = int(num_agents)
        self.hidden_dim = hidden_dim
        self.gossip_enabled = bool(gossip_enabled)
        self.gossip_alpha = float(gossip_alpha)
        self.multi_timescale = bool(multi_timescale)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.epochs = epochs
        self.device = torch.device(device)

        self.actors = nn.ModuleList(
            [
                DecentralizedMLPActor(obs_dim, act_dim, hidden_dim=hidden_dim).to(self.device)
                for _ in range(self.num_agents)
            ]
        )
        self.critics = nn.ModuleList(
            [
                DecentralizedMLPCritic(obs_dim, hidden_dim=hidden_dim).to(self.device)
                for _ in range(self.num_agents)
            ]
        )

        if self.multi_timescale and self.num_agents > 1:
            lr_factors = np.linspace(0.75, 1.25, self.num_agents)
        else:
            lr_factors = np.ones(self.num_agents)

        self.optimizers: List[optim.Optimizer] = [
            optim.Adam(
                list(self.actors[i].parameters()) + list(self.critics[i].parameters()),
                lr=float(lr * lr_factors[i]),
            )
            for i in range(self.num_agents)
        ]

        self.buffer = MultiAgentRolloutBuffer()
        self.last_comm_cost: float = 1.0 if self.gossip_enabled else 0.0
        self.last_hard_comm_cost: float = self.last_comm_cost
        self.last_discrete_messages: float = 0.0

    def reset_episode(self, num_agents: Optional[int] = None) -> None:
        pass

    def set_progress(self, progress: float) -> None:
        pass

    def count_parameters(self) -> int:
        return count_trainable_params(list(self.actors) + list(self.critics))

    def compute_value(
        self, obs_tensor: torch.Tensor, adj_tensor: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        with torch.no_grad():
            vals = [self.critics[i](obs_tensor[i]) for i in range(self.num_agents)]
            return torch.stack(vals, dim=0)

    def select_action(
        self,
        obs_tensor: torch.Tensor,
        adj_tensor: Optional[torch.Tensor] = None,
        eval_mode: bool = False,
        prev_action: Optional[torch.Tensor] = None,
    ):
        with torch.no_grad():
            acts = []
            logps = []
            vals = []
            for i in range(self.num_agents):
                a, lp = self.actors[i].get_action(obs_tensor[i : i + 1], deterministic=eval_mode)
                v = self.critics[i](obs_tensor[i : i + 1])
                acts.append(a.squeeze(0))
                logps.append(lp.squeeze(0))
                vals.append(v.squeeze(0))
            actions = torch.stack(acts, dim=0)
            log_probs = torch.stack(logps, dim=0)
            values = torch.stack(vals, dim=0)

        if self.gossip_enabled and adj_tensor is not None:
            N = adj_tensor.shape[0]
            eye = torch.eye(N, device=adj_tensor.device)
            off_diag = ((adj_tensor > 0).float() * (1.0 - eye)).sum().item()
            self.last_comm_cost = 1.0
            self.last_hard_comm_cost = 1.0
            self.last_discrete_messages = float(off_diag)
        else:
            self.last_comm_cost = 0.0
            self.last_hard_comm_cost = 0.0
            self.last_discrete_messages = 0.0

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

    def _gossip_consensus_step(self, adj_tensor: torch.Tensor, active_agent_mask: Optional[torch.Tensor]) -> None:
        """Doubly-stochastic Metropolis-Hastings parameter gossip across physical neighbors."""
        adj_bin = (adj_tensor > 0).float().clone()
        N = self.num_agents
        adj_bin.fill_diagonal_(0.0)

        # Do not pull parameters from known compromised agents if agent_mask indicates 0
        if active_agent_mask is not None:
            op = (active_agent_mask > 0.5).float()
            adj_bin = adj_bin * op.unsqueeze(0) * op.unsqueeze(1)

        degs = adj_bin.sum(dim=1)
        W = torch.zeros(N, N, device=adj_tensor.device)
        for i in range(N):
            nbrs = (adj_bin[i] > 0).nonzero(as_tuple=True)[0]
            w_sum = 0.0
            for j in nbrs.tolist():
                w_ij = 1.0 / (1.0 + max(float(degs[i].item()), float(degs[j].item())))
                W[i, j] = w_ij
                w_sum += w_ij
            W[i, i] = max(0.0, 1.0 - w_sum)

        alpha = self.gossip_alpha
        with torch.no_grad():
            for module_list in (self.actors, self.critics):
                # Snapshot current params per agent
                param_snapshots = [
                    [p.data.clone() for p in module_list[i].parameters()]
                    for i in range(N)
                ]
                for i in range(N):
                    if active_agent_mask is not None and active_agent_mask[i].item() < 0.5:
                        continue
                    for p_idx, p in enumerate(module_list[i].parameters()):
                        mixed = torch.zeros_like(p.data)
                        for j in range(N):
                            w_ij = float(W[i, j].item())
                            if w_ij > 0.0:
                                mixed += w_ij * param_snapshots[j][p_idx]
                        p.data.copy_((1.0 - alpha) * param_snapshots[i][p_idx] + alpha * mixed)

    def update(self, adj_tensor: Optional[torch.Tensor] = None) -> Dict[str, float]:
        if len(self.buffer.rewards) == 0:
            return {}

        obs_t = torch.stack(self.buffer.obs).to(self.device)
        actions_t = torch.stack(self.buffer.actions).to(self.device)
        old_log_probs_t = torch.stack(self.buffer.log_probs).to(self.device)
        values_t = torch.stack(self.buffer.values).to(self.device)
        rewards_np = np.stack(self.buffer.rewards, axis=0).astype(np.float32)

        T = len(self.buffer.rewards)
        if adj_tensor is not None:
            adj_use = adj_tensor.to(self.device)
        elif len(self.buffer.adjs) > 0:
            adj_use = self.buffer.adjs[-1].to(self.device)
        else:
            adj_use = torch.eye(self.num_agents, device=self.device)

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

        adv_t = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        returns_t = torch.tensor(returns, dtype=torch.float32, device=self.device)

        if len(self.buffer.agent_masks) == T:
            agent_masks_t = torch.stack(self.buffer.agent_masks).to(self.device)  # (T, N)
            final_agent_mask = agent_masks_t[-1]
        else:
            agent_masks_t = None
            final_agent_mask = None

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        active_updates = 0

        for i in range(self.num_agents):
            m_i = agent_masks_t[:, i] if agent_masks_t is not None else None
            if m_i is not None and m_i.sum().item() < 0.5:
                continue

            adv_i = adv_t[:, i]
            if adv_i.numel() > 1:
                adv_i = (adv_i - adv_i.mean()) / adv_i.std().clamp(min=0.5)

            obs_i = obs_t[:, i, :]
            act_i = actions_t[:, i]
            old_lp_i = old_log_probs_t[:, i]
            ret_i = returns_t[:, i]
            params_i = list(self.actors[i].parameters()) + list(self.critics[i].parameters())

            for _ in range(self.epochs):
                new_lp, ent = self.actors[i].evaluate_actions(obs_i, act_i)
                ratio = torch.exp(new_lp - old_lp_i)
                surr1 = ratio * adv_i
                surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * adv_i
                actor_loss = -masked_mean(torch.min(surr1, surr2), m_i)
                ent_mean = masked_mean(ent, m_i)

                val_pred = self.critics[i](obs_i)
                critic_loss = 0.5 * masked_mean((val_pred - ret_i) ** 2, m_i)

                loss = actor_loss + self.value_coef * critic_loss - self.entropy_coef * ent_mean
                self.optimizers[i].zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params_i, 0.5)
                self.optimizers[i].step()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += ent_mean.item()
                active_updates += 1

        if self.gossip_enabled:
            self._gossip_consensus_step(adj_use, final_agent_mask)

        self.buffer.clear()
        denom = max(1, active_updates)
        return {
            "actor_loss": total_actor_loss / denom,
            "critic_loss": total_critic_loss / denom,
            "entropy": total_entropy / denom,
            "comm_cost": 1.0 if self.gossip_enabled else 0.0,
        }
