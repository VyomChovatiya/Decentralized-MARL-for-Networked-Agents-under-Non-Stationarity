"""
BayesG Algorithm (Track 1 / Track 2 / Track 3)
Decentralized Actor-Critic with Bayesian Ego-Graph Variational Inference.
Supports clean ablation modes: 'legacy', 'heuristic_only', 'pure_elbo', and 'temporal_bayesg'.
"""
from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from src.models.actors import DecentralizedMLPActor
from src.models.critics import DecentralizedMLPCritic
from src.models.gnn_comm import GNNCommunicationLayer
from src.models.bayes_ego import BayesGEgoInference, TemporalBayesGEgoInference
from .base import (
    MultiAgentRolloutBuffer,
    compute_gae,
    masked_mean,
    count_trainable_params,
    to_cpu_tensor,
)


class BayesGTrainer:
    """
    BayesG: Joint policy learning and sparse ego-graph variational inference.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        gnn_dim: int = 64,
        k_hops: int = 1,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        elbo_beta: float = 0.08,
        epochs: int = 4,
        device: str = "cpu",
        mode: str = "legacy",
        temp_start: Optional[float] = None,
        temp_end: Optional[float] = None,
        prior_prob: Optional[float] = None,
        pred_coef: Optional[float] = None,
        mask_kl_coef: float = 0.05,
        hard_eval: Optional[bool] = None,
    ):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.elbo_beta = elbo_beta
        self.epochs = epochs
        self.k_hops = k_hops
        self.device = torch.device(device)
        self.mode = mode.lower()
        if self.mode == "temporal_bayesg":
            self.temp_start = 0.9 if temp_start is None else float(temp_start)
            self.temp_end = 0.35 if temp_end is None else float(temp_end)
            self.pred_coef = 0.5 if pred_coef is None else float(pred_coef)
            resolved_prior = 0.85 if prior_prob is None else float(prior_prob)
        else:
            self.temp_start = 1.2 if temp_start is None else float(temp_start)
            self.temp_end = 0.3 if temp_end is None else float(temp_end)
            self.pred_coef = 0.25 if pred_coef is None else float(pred_coef)
            resolved_prior = 0.75 if prior_prob is None else float(prior_prob)
        self.mask_kl_coef = float(mask_kl_coef)
        self.hard_eval = (self.mode == "legacy") if hard_eval is None else bool(hard_eval)

        if self.mode == "temporal_bayesg":
            self.bayes_ego = TemporalBayesGEgoInference(
                feat_dim=obs_dim,
                act_dim=act_dim,
                hidden_dim=gnn_dim,
                temperature=self.temp_start,
                prior_prob=resolved_prior,
            ).to(self.device)
        else:
            init_temp = 0.8 if self.mode == "legacy" else self.temp_start
            self.bayes_ego = BayesGEgoInference(
                feat_dim=obs_dim,
                hidden_dim=gnn_dim,
                temperature=init_temp,
                prior_prob=resolved_prior,
                mode=self.mode,
            ).to(self.device)

        self.gnn = GNNCommunicationLayer(obs_dim, gnn_dim, k_hops=k_hops).to(self.device)
        self.actor = DecentralizedMLPActor(gnn_dim, act_dim, hidden_dim=gnn_dim).to(self.device)
        self.critic = DecentralizedMLPCritic(gnn_dim, hidden_dim=gnn_dim).to(self.device)

        trainable_modules = [self.gnn, self.actor, self.critic]
        if self.mode != "heuristic_only":
            trainable_modules.insert(0, self.bayes_ego)

        self.all_params = [
            p for m in trainable_modules for p in m.parameters() if p.requires_grad
        ]
        self.optimizer = optim.Adam(self.all_params, lr=lr)

        self.buffer = MultiAgentRolloutBuffer()
        self.last_edge_mask: Optional[np.ndarray] = None
        self.last_edge_probs: Optional[torch.Tensor] = None
        self._last_actor_logits: Optional[torch.Tensor] = None
        self._last_surprise_snap: Optional[torch.Tensor] = None
        self.last_comm_cost: float = 1.0
        self.last_hard_comm_cost: float = 1.0
        self.last_discrete_messages: float = 0.0

    def reset_episode(self, num_agents: Optional[int] = None) -> None:
        self._last_actor_logits = None
        self._last_surprise_snap = None
        if self.mode == "temporal_bayesg" and num_agents is not None:
            self.bayes_ego.reset_episode_state(num_agents, self.device)

    def observe_executed_actions(self, executed_actions: torch.Tensor) -> None:
        if len(self.buffer.executed_actions) < len(self.buffer.actions):
            self.buffer.executed_actions.append(executed_actions.detach().cpu())
        if self.mode == "temporal_bayesg" and self._last_actor_logits is not None:
            self.bayes_ego.observe_action(executed_actions, self._last_actor_logits)

    def get_temporal_state(self):
        if self.mode == "temporal_bayesg":
            return self.bayes_ego.get_state_dict_snapshot()
        return None

    def set_temporal_state(self, state) -> None:
        if self.mode == "temporal_bayesg" and state is not None:
            self.bayes_ego.restore_state_dict_snapshot(state)

    def set_progress(self, progress: float) -> None:
        if self.mode != "legacy":
            p = max(0.0, min(1.0, float(progress)))
            self.bayes_ego.temperature = self.temp_start + p * (self.temp_end - self.temp_start)

    def count_parameters(self) -> int:
        return count_trainable_params([self.bayes_ego, self.gnn, self.actor, self.critic])

    def _compute_comm_stats(self, probs_mask: torch.Tensor, adj_tensor: torch.Tensor):
        N = adj_tensor.shape[0]
        eye = torch.eye(N, device=adj_tensor.device)
        off_diag_phys = (adj_tensor > 0).float() * (1.0 - eye)
        total_phys_edges = off_diag_phys.sum().clamp(min=1.0)
        if probs_mask.dim() == 3:
            soft_edges = (probs_mask * off_diag_phys.unsqueeze(0)).sum(dim=(-2, -1)).mean()
            hard_edges = ((probs_mask > 0.5).float() * off_diag_phys.unsqueeze(0)).sum(dim=(-2, -1)).mean()
        else:
            soft_edges = (probs_mask * off_diag_phys).sum()
            hard_edges = ((probs_mask > 0.5).float() * off_diag_phys).sum()
        soft_ratio = float((soft_edges / total_phys_edges).item())
        hard_ratio = float((hard_edges / total_phys_edges).item())
        discrete_msgs = float(hard_edges.item() * self.k_hops)
        return soft_ratio, hard_ratio, discrete_msgs

    def compute_value(self, obs_tensor, adj_tensor):
        was_training = self.bayes_ego.training
        self.bayes_ego.eval()
        with torch.no_grad():
            if self.mode == "temporal_bayesg":
                snap = self.bayes_ego.get_state_dict_snapshot()
                pa = self.buffer.executed_actions[-1].to(self.device) if self.buffer.executed_actions else None
                _, _, probs = self.bayes_ego.step_infer(obs_tensor, adj_tensor, prev_action=pa)
                self.bayes_ego.restore_state_dict_snapshot(snap)
            else:
                _, _, probs = self.bayes_ego.forward_with_probs(obs_tensor, adj_tensor)
            eye = torch.eye(obs_tensor.shape[0], device=self.device)
            mask = probs * (adj_tensor > 0) * (1-eye) + eye
            if self.mode == "legacy":
                mask, _ = self.bayes_ego(obs_tensor, adj_tensor, hard=self.hard_eval)
            vals = self.critic(self.gnn(obs_tensor, adj_tensor, edge_mask=mask))
        self.bayes_ego.train(was_training)
        return vals

    def select_action(
        self,
        obs_tensor: torch.Tensor,
        adj_tensor: torch.Tensor,
        eval_mode: bool = False,
        prev_action: Optional[torch.Tensor] = None,
    ):
        """
        Infers ego-graph communication mask, performs message passing, and samples actions.
        """
        self.bayes_ego.train(not eval_mode)
        with torch.no_grad():
            if self.mode == "temporal_bayesg":
                edge_mask, kl_loss, det_mask = self.bayes_ego.step_infer(
                    obs_tensor,
                    adj_tensor,
                    prev_action=prev_action,
                    hard=(eval_mode and self.hard_eval),
                )
            else:
                edge_mask, kl_loss, det_mask = self.bayes_ego.forward_with_probs(
                    obs_tensor, adj_tensor, hard=(eval_mode and self.hard_eval)
                )

            if self.mode in {"pure_elbo", "temporal_bayesg"}:
                eye = torch.eye(adj_tensor.shape[0], device=adj_tensor.device)
                edge_mask = det_mask * (adj_tensor > 0) * (1 - eye) + eye
            node_emb = self.gnn(obs_tensor, adj_tensor, edge_mask=edge_mask)
            dist = self.actor(node_emb)
            actions = dist.logits.argmax(dim=-1) if eval_mode else dist.sample()
            log_probs = dist.log_prob(actions)
            values = self.critic(node_emb)

            if self.mode == "temporal_bayesg":
                self._last_actor_logits = dist.logits.detach()
                self._last_surprise_snap = self.bayes_ego._surprise_state.detach().clone()

            self.last_edge_mask = det_mask.detach().cpu().numpy()
            self.last_edge_probs = det_mask.detach()
            soft_r, hard_r, d_msgs = self._compute_comm_stats(det_mask, adj_tensor)
            self.last_comm_cost = soft_r
            self.last_hard_comm_cost = hard_r
            self.last_discrete_messages = d_msgs

        return actions, log_probs, values, edge_mask, kl_loss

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
        if edge_probs is not None:
            self.buffer.edge_probs.append(to_cpu_tensor(edge_probs, torch.float32))
        elif self.last_edge_probs is not None:
            self.buffer.edge_probs.append(self.last_edge_probs.cpu())
        if prev_action is not None:
            self.buffer.prev_actions.append(to_cpu_tensor(prev_action, torch.int64))
        else:
            N = self.buffer.obs[-1].shape[0]
            self.buffer.prev_actions.append(torch.full((N,), -1, dtype=torch.int64))
        if self.mode == "temporal_bayesg" and self._last_surprise_snap is not None:
            self.buffer.surprise_emas.append(self._last_surprise_snap.cpu())

    def update(self, adj_tensor: Optional[torch.Tensor] = None) -> Dict[str, float]:
        if len(self.buffer.rewards) == 0:
            return {}

        obs_t = torch.stack(self.buffer.obs).to(self.device)
        actions_t = torch.stack(self.buffer.actions).to(self.device)
        old_log_probs_t = torch.stack(self.buffer.log_probs).to(self.device)
        values_t = torch.stack(self.buffer.values).to(self.device)
        rewards_np = np.stack(self.buffer.rewards, axis=0).astype(np.float32)

        T = len(self.buffer.rewards)
        N = obs_t.shape[1]

        if len(self.buffer.adjs) == T:
            adj_seq = torch.stack(self.buffer.adjs).to(self.device)
        elif adj_tensor is not None:
            adj_seq = adj_tensor.to(self.device)
        elif len(self.buffer.adjs) > 0:
            adj_seq = self.buffer.adjs[0].to(self.device)
        else:
            adj_seq = torch.eye(N, device=self.device)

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
            agent_mask_seq = torch.stack(self.buffer.agent_masks).to(self.device)
            mask_flat = agent_mask_seq.reshape(-1)
        else:
            agent_mask_seq = None
            mask_flat = None

        if adv_t.numel() > 1:
            if mask_flat is not None and mask_flat.sum() > 1:
                m_bool = mask_flat > 0.5
                adv_t = (adv_t - adv_t[m_bool].mean()) / adv_t[m_bool].std().clamp(min=0.5)
            else:
                adv_t = (adv_t - adv_t.mean()) / torch.clamp(adv_t.std(), min=0.5)

        actions_flat = actions_t.reshape(-1)
        old_log_probs_flat = old_log_probs_t.reshape(-1)

        old_probs_seq = (
            torch.stack(self.buffer.edge_probs).to(self.device)
            if len(self.buffer.edge_probs) == T
            else None
        )
        prev_actions_seq = (
            torch.stack(self.buffer.prev_actions).to(self.device)
            if len(self.buffer.prev_actions) == T
            else None
        )
        surprise_seq = (
            torch.stack(self.buffer.surprise_emas).to(self.device)
            if self.mode == "temporal_bayesg" and len(self.buffer.surprise_emas) == T
            else None
        )

        eye = torch.eye(N, device=self.device).unsqueeze(0)
        adj_b = adj_seq.unsqueeze(0).expand(T, -1, -1) if adj_seq.dim() == 2 else adj_seq
        off_diag_mask = (adj_b > 0).float() * (1.0 - eye)

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_kl_loss = 0.0
        total_pred_loss = 0.0
        total_entropy = 0.0
        total_loss = 0.0
        total_mask_trust = 0.0

        self.bayes_ego.train(True)
        for _ in range(self.epochs):
            if self.mode == "temporal_bayesg":
                exec_target = torch.stack(self.buffer.executed_actions).to(self.device) if len(self.buffer.executed_actions) == T else actions_t
                exec_mask = agent_mask_seq
                edge_mask, kl_loss, pred_loss, cur_probs = self.bayes_ego.forward_sequence(
                    obs_t,
                    adj_seq,
                    prev_actions_seq=prev_actions_seq,
                    executed_actions_seq=exec_target,
                    agent_mask_seq=exec_mask,
                    surprise_seq=surprise_seq,
                    hard=False,
                )
            else:
                edge_mask, kl_loss, cur_probs = self.bayes_ego.forward_with_probs(
                    obs_t, adj_seq, hard=False
                )
                pred_loss = torch.tensor(0.0, device=self.device)

            # For non-legacy learned modes, use smooth soft probabilities for low-variance
            # PPO update consistency while keeping trust-region KL toward rollout edge_probs.
            if self.mode in {"pure_elbo", "temporal_bayesg"}:
                gnn_mask = cur_probs * off_diag_mask + eye * (adj_b > 0).float()
            else:
                gnn_mask = edge_mask

            node_emb = self.gnn(obs_t, adj_seq, edge_mask=gnn_mask)
            emb_flat = node_emb.reshape(-1, node_emb.shape[-1])

            new_log_probs, entropy = self.actor.evaluate_actions(emb_flat, actions_flat)
            ratio = torch.exp(new_log_probs - old_log_probs_flat)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * adv_t
            actor_loss = -masked_mean(torch.min(surr1, surr2), mask_flat)
            ent_mean = masked_mean(entropy, mask_flat)

            values_pred = self.critic(emb_flat)
            critic_loss = 0.5 * masked_mean((values_pred - returns_t) ** 2, mask_flat)

            mask_trust_kl = torch.tensor(0.0, device=self.device)
            if (
                old_probs_seq is not None
                and self.mode in {"pure_elbo", "temporal_bayesg"}
                and self.mask_kl_coef > 0.0
            ):
                eps = 1e-6
                p_new = cur_probs.clamp(eps, 1.0 - eps)
                p_old = old_probs_seq.clamp(eps, 1.0 - eps)
                kl_tr = (
                    p_old * torch.log(p_old / p_new)
                    + (1.0 - p_old) * torch.log((1.0 - p_old) / (1.0 - p_new))
                )
                mask_trust_kl = (kl_tr * off_diag_mask).sum() / off_diag_mask.sum().clamp(min=1.0)

            loss = (
                actor_loss
                + self.value_coef * critic_loss
                - self.entropy_coef * ent_mean
                + self.elbo_beta * kl_loss
                + self.pred_coef * pred_loss
                + (0.0 if hasattr(self.bayes_ego, "extra_loss") else self.mask_kl_coef) * mask_trust_kl
                + getattr(self.bayes_ego, "extra_loss", 0.0)
            )

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.all_params, 0.5)
            self.optimizer.step()

            total_loss += loss.item()
            total_mask_trust += mask_trust_kl.item()
            total_actor_loss += actor_loss.item()
            total_critic_loss += critic_loss.item()
            total_kl_loss += kl_loss.item()
            total_pred_loss += pred_loss.item()
            total_entropy += ent_mean.item()

        self.buffer.clear()

        return {
            "total_loss": total_loss / self.epochs,
            "rollout_mask_kl": total_mask_trust / self.epochs,
            "actor_loss": total_actor_loss / self.epochs,
            "critic_loss": total_critic_loss / self.epochs,
            "kl_loss": total_kl_loss / self.epochs,
            "pred_loss": total_pred_loss / self.epochs,
            "entropy": total_entropy / self.epochs,
            "comm_cost": self.last_comm_cost,
        }
