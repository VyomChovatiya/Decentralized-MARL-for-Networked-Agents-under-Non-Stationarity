"""
BayesG: Bayesian Ego-Graph Inference Modules (Track 2 / Track 3)
Provides:
  1. BayesGEgoInference: supports 'legacy', 'heuristic_only', and 'pure_elbo' ablation modes.
  2. TemporalBayesGEgoInference: experimental multi-channel ego-graph variational inference
     with GRU trajectory encoding, neighbor policy fingerprints, and self-supervised
     behavioral prediction surprise (fixed median-calibrated surprise thresholds).
"""
import math
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class BayesGEgoInference(nn.Module):
    """
    Bayesian Ego-Graph Latent Mask Inference.
    Supports three cleanly separated modes:
      - 'legacy': original scoring + anomaly penalty (preserved for backwards compat)
      - 'heuristic_only': frozen observation-distance rule (ablation baseline)
      - 'pure_elbo': learned variational MLP + Bernoulli KL prior ONLY (no anomaly threshold)
    """

    def __init__(
        self,
        feat_dim: int,
        hidden_dim: int = 64,
        temperature: float = 0.8,
        prior_prob: float = 0.75,
        mode: str = "legacy",
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.temperature = float(temperature)
        self.prior_prob = float(prior_prob)
        self.mode = mode.lower()
        if self.mode not in {"legacy", "heuristic_only", "pure_elbo"}:
            raise ValueError(
                f"Unknown BayesGEgoInference mode '{mode}'. "
                "Choose from 'legacy', 'heuristic_only', 'pure_elbo'."
            )

        # Pairwise edge relevance scoring network: [h_i, h_j, |h_i - h_j|] -> logit
        self.edge_mlp = nn.Sequential(
            nn.Linear(feat_dim * 3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        for layer in self.edge_mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight, gain=0.3)
                nn.init.zeros_(layer.bias)
        nn.init.constant_(self.edge_mlp[-1].bias, 2.2)

        if self.mode == "heuristic_only":
            for p in self.edge_mlp.parameters():
                p.requires_grad_(False)

    def _compute_logits_and_reg(
        self, node_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_agents, _ = node_features.shape
        feat_i = node_features.unsqueeze(2).expand(-1, -1, num_agents, -1)
        feat_j = node_features.unsqueeze(1).expand(-1, num_agents, -1, -1)
        feat_diff = torch.abs(feat_i - feat_j)
        feature_dist = torch.mean(feat_diff, dim=-1)

        if self.mode == "heuristic_only":
            logits = 2.2 - 4.5 * F.relu(feature_dist - 1.75)
            anomaly_penalty = torch.zeros_like(feature_dist)
        elif self.mode == "pure_elbo":
            pair_feat = torch.cat([feat_i, feat_j, feat_diff], dim=-1)
            logits = self.edge_mlp(pair_feat).squeeze(-1)
            anomaly_penalty = torch.zeros_like(feature_dist)
        else:  # legacy
            pair_feat = torch.cat([feat_i, feat_j, feat_diff], dim=-1)
            learned_logits = self.edge_mlp(pair_feat).squeeze(-1)
            logits = learned_logits - 4.5 * F.relu(feature_dist - 1.75)
            probs_tmp = torch.sigmoid(logits)
            anomaly_penalty = probs_tmp * F.relu(feature_dist - 1.75)

        return logits, anomaly_penalty

    def forward_with_probs(
        self,
        node_features: torch.Tensor,
        adj_matrix: torch.Tensor,
        hard: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (active_mask, kl_loss, probs)."""
        is_batched = node_features.dim() == 3
        if not is_batched:
            node_features = node_features.unsqueeze(0)

        batch_size, num_agents, _ = node_features.shape
        logits, anomaly_penalty = self._compute_logits_and_reg(node_features)
        probs = torch.sigmoid(logits)

        if adj_matrix.dim() == 2:
            adj_expanded = adj_matrix.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            adj_expanded = adj_matrix
            if adj_expanded.shape[0] == 1 and batch_size > 1:
                adj_expanded = adj_expanded.expand(batch_size, -1, -1)

        eye = torch.eye(num_agents, device=node_features.device, dtype=node_features.dtype).unsqueeze(0)
        off_diag_mask = (adj_expanded > 0).float() * (1.0 - eye)

        if self.training and self.mode != "heuristic_only":
            u = torch.rand_like(logits).clamp(1e-6, 1.0 - 1e-6)
            noise_scale = 0.2 if self.mode == "legacy" else 1.0
            logistic_noise = noise_scale * (torch.log(u) - torch.log(1.0 - u))
            y_soft = torch.sigmoid((logits + logistic_noise) / max(0.1, self.temperature))
            if hard:
                y_hard = (y_soft > 0.5).float()
                sampled_mask = (y_hard - y_soft).detach() + y_soft
            else:
                sampled_mask = y_soft
        else:
            sampled_mask = (probs > 0.5).float() if hard else probs

        active_mask = sampled_mask * off_diag_mask + eye * (adj_expanded > 0).float()

        p0 = torch.tensor(self.prior_prob, device=probs.device, dtype=probs.dtype)
        eps = 1e-6
        p_clamped = probs.clamp(eps, 1.0 - eps)
        kl = (
            p_clamped * torch.log(p_clamped / p0)
            + (1.0 - p_clamped) * torch.log((1.0 - p_clamped) / (1.0 - p0))
        )

        if self.mode == "legacy":
            total_edge_reg = (kl + 3.0 * anomaly_penalty) * off_diag_mask
        elif self.mode == "heuristic_only":
            total_edge_reg = kl.detach() * off_diag_mask
        else:
            total_edge_reg = kl * off_diag_mask

        kl_loss = total_edge_reg.sum() / off_diag_mask.sum().clamp(min=1.0)

        if not is_batched:
            active_mask = active_mask.squeeze(0)
            probs = probs.squeeze(0)

        return active_mask, kl_loss, probs

    def forward(
        self,
        node_features: torch.Tensor,
        adj_matrix: torch.Tensor,
        hard: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        active_mask, kl_loss, _ = self.forward_with_probs(node_features, adj_matrix, hard=hard)
        return active_mask, kl_loss


class TemporalBayesGEgoInference(nn.Module):
    """
    BayesG-inspired temporal PPO extension; not an exact paper implementation.

    Combines three local observation/trajectory channels per agent:
      1. Local observation o_{i, t}
      2. Executed neighbor policy fingerprint EMA f_{i, t} in Delta^{|A|}
      3. GRU trajectory state h_{i, t} summarizing episode history

    Computes a self-supervised behavioral surprise s_{j, t} via a learned cooperative
    next-action predictor (with surprise > uniform random policy entropy log(|A|) indicating
    anti-cooperative / non-stationary shifts), plus learned pairwise variational inference
    over [h_i, h_j, |h_i - h_j|, s_j_ema, o_diff_ij]. Uses fixed, median-calibrated surprise thresholds.
    """

    def __init__(
        self,
        feat_dim: int,
        act_dim: int,
        hidden_dim: int = 64,
        temperature: float = 0.8,
        prior_prob: float = 0.75,
        fp_ema: float = 0.35,
        surprise_ema: float = 0.50,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim
        self.temperature = float(temperature)
        self.prior_prob = float(prior_prob)
        self.fp_ema = float(fp_ema)
        self.surprise_ema_alpha = float(surprise_ema)

        # Input per agent: [obs, policy_fingerprint_ema, prev_action_onehot]
        in_dim = feat_dim + 2 * act_dim
        self.traj_gru = nn.GRUCell(in_dim, hidden_dim)

        # Self-supervised cooperative action predictor from purely local obs + trajectory h
        self.action_pred_head = nn.Sequential(
            nn.Linear(feat_dim + hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )

        # Learned sensitivity to behavioral surprise (positive scale via softplus)
        self.raw_surprise_weight = nn.Parameter(torch.tensor(2.5))

        # Pairwise variational posterior encoder:
        # [h_i, h_j, |h_i - h_j|, surprise_j, |surprise_i - surprise_j|, mean_obs_diff_ij]
        pair_in_dim = hidden_dim * 3 + 3
        self.edge_mlp = nn.Sequential(
            nn.Linear(pair_in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        for layer in self.edge_mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight, gain=0.3)
                nn.init.zeros_(layer.bias)
        nn.init.constant_(self.edge_mlp[-1].bias, 2.0)

        # Episode & slow cross-episode EMA state buffers (detached across steps/episodes)
        self._h_state: Optional[torch.Tensor] = None
        self._fp_state: Optional[torch.Tensor] = None
        self._surprise_state: Optional[torch.Tensor] = None
        self._ep_surprise_carry: Optional[torch.Tensor] = None
        self._last_pred_logits: Optional[torch.Tensor] = None
        self._observed_external: bool = False

    def reset_episode_state(self, num_agents: int, device: torch.device) -> None:
        self._h_state = torch.zeros(num_agents, self.hidden_dim, device=device)
        self._fp_state = torch.full(
            (num_agents, self.act_dim), 1.0 / self.act_dim, device=device
        )
        if (
            self._surprise_state is not None
            and self._surprise_state.shape[0] == num_agents
            and self._surprise_state.device == device
        ):
            carry = 0.55 * self._surprise_state.detach()
        else:
            carry = torch.zeros(num_agents, device=device)
        self._ep_surprise_carry = carry
        self._surprise_state = carry.clone()
        self._last_pred_logits = None
        self._observed_external = False

    def observe_action(
        self, executed_actions: torch.Tensor, ref_policy_logits: torch.Tensor
    ) -> None:
        """
        Update policy fingerprint EMA and cooperative policy surprise after actions execute.
        Runs on every step including T=1 episodes where t+1 never happens.
        """
        num_agents = executed_actions.shape[0]
        device = ref_policy_logits.device
        if (
            self._fp_state is None
            or self._fp_state.shape[0] != num_agents
            or self._fp_state.device != device
        ):
            self.reset_episode_state(num_agents, device)

        exec_a = executed_actions.long().clamp(0, self.act_dim - 1)
        oh = F.one_hot(exec_a, self.act_dim).to(ref_policy_logits.dtype)
        self._fp_state = (1.0 - self.fp_ema) * self._fp_state + self.fp_ema * oh
        ce = F.cross_entropy(
            ref_policy_logits.detach(), exec_a, reduction="none"
        ).clamp(max=6.0)
        self._surprise_state = (
            (1.0 - self.surprise_ema_alpha) * self._surprise_state
            + self.surprise_ema_alpha * ce
        )
        self._observed_external = True

    def get_state_dict_snapshot(self) -> Dict[str, Any]:
        return {
            "h": self._h_state.clone() if self._h_state is not None else None,
            "fp": self._fp_state.clone() if self._fp_state is not None else None,
            "surprise": self._surprise_state.clone() if self._surprise_state is not None else None,
            "carry": self._ep_surprise_carry.clone() if self._ep_surprise_carry is not None else None,
            "pred": self._last_pred_logits.clone() if self._last_pred_logits is not None else None,
            "ext": self._observed_external,
        }

    def restore_state_dict_snapshot(self, snap: Dict[str, Any]) -> None:
        self._h_state = snap["h"].clone() if snap["h"] is not None else None
        self._fp_state = snap["fp"].clone() if snap["fp"] is not None else None
        self._surprise_state = snap["surprise"].clone() if snap["surprise"] is not None else None
        self._ep_surprise_carry = snap["carry"].clone() if snap["carry"] is not None else None
        self._last_pred_logits = snap["pred"].clone() if snap["pred"] is not None else None
        self._observed_external = bool(snap["ext"])

    def get_rollout_snapshot(
        self,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return current policy fingerprint and surprise state for rollout buffer storage."""
        fp = self._fp_state.detach().clone() if self._fp_state is not None else None
        sp = self._surprise_state.detach().clone() if self._surprise_state is not None else None
        return fp, sp

    def _infer_edges(
        self,
        obs_batch: torch.Tensor,
        h_batch: torch.Tensor,
        surprise_batch: torch.Tensor,
        adj_batch: torch.Tensor,
        hard: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            obs_batch: (B, N, feat_dim)
            h_batch: (B, N, hidden_dim)
            surprise_batch: (B, N)
            adj_batch: (B, N, N)
        """
        B, N, _ = h_batch.shape
        h_i = h_batch.unsqueeze(2).expand(-1, -1, N, -1)
        h_j = h_batch.unsqueeze(1).expand(-1, N, -1, -1)
        h_diff = torch.abs(h_i - h_j)

        s_i = surprise_batch.unsqueeze(2).expand(-1, -1, N)
        s_j = surprise_batch.unsqueeze(1).expand(-1, N, -1)
        s_diff = torch.abs(s_i - s_j)

        o_i = obs_batch.unsqueeze(2).expand(-1, -1, N, -1)
        o_j = obs_batch.unsqueeze(1).expand(-1, N, -1, -1)
        o_diff = torch.mean(torch.abs(o_i - o_j), dim=-1)

        pair_feat = torch.cat(
            [
                h_i,
                h_j,
                h_diff,
                s_j.unsqueeze(-1),
                s_diff.unsqueeze(-1),
                o_diff.unsqueeze(-1),
            ],
            dim=-1,
        )

        # Ego-graph median-calibrated relative surprise:
        # Compute local median surprise across i's physical neighborhood + self so healthy neighbors
        # remain un-penalized (excess ~ 0) even when predictor baseline CE > log(|A|).
        is_nbr = adj_batch > 0
        s_for_sort = torch.where(is_nbr, s_j.detach(), torch.full_like(s_j, 1e6))
        s_sorted, _ = torch.sort(s_for_sort, dim=-1)
        deg_i = is_nbr.sum(dim=-1, keepdim=True).clamp(min=1)
        k_idx = torch.clamp((deg_i - 1) // 2, min=0)
        m_i = torch.gather(s_sorted, dim=-1, index=k_idx)

        rand_entropy = math.log(max(2, self.act_dim))
        baseline = torch.maximum(torch.full_like(m_i, 1.15 * rand_entropy), m_i + 0.35)
        surprise_excess = F.relu(s_j - baseline)
        surprise_weight = F.softplus(self.raw_surprise_weight)
        raw_mlp = self.edge_mlp(pair_feat).squeeze(-1)
        bounded_mlp = 3.0 * torch.tanh(raw_mlp / 3.0)
        logits = bounded_mlp - surprise_weight * surprise_excess
        probs = torch.sigmoid(logits)

        eye = torch.eye(N, device=h_batch.device, dtype=h_batch.dtype).unsqueeze(0)
        off_diag_mask = (adj_batch > 0).float() * (1.0 - eye)

        if self.training:
            u = torch.rand_like(logits).clamp(1e-6, 1.0 - 1e-6)
            logistic_noise = 0.25 * (torch.log(u) - torch.log(1.0 - u))
            y_soft = torch.sigmoid((logits + logistic_noise) / max(0.1, self.temperature))
            if hard:
                y_hard = (y_soft > 0.5).float()
                sampled_mask = (y_hard - y_soft).detach() + y_soft
            else:
                sampled_mask = y_soft
        else:
            sampled_mask = (probs > 0.5).float() if hard else probs

        active_mask = sampled_mask * off_diag_mask + eye * (adj_batch > 0).float()

        p0 = torch.tensor(self.prior_prob, device=probs.device, dtype=probs.dtype)
        eps = 1e-6
        p_clamped = probs.clamp(eps, 1.0 - eps)
        kl = (
            p_clamped * torch.log(p_clamped / p0)
            + (1.0 - p_clamped) * torch.log((1.0 - p_clamped) / (1.0 - p0))
        )
        kl_loss = (kl * off_diag_mask).sum() / off_diag_mask.sum().clamp(min=1.0)
        return active_mask, kl_loss, probs

    def step_infer(
        self,
        obs: torch.Tensor,
        adj_matrix: torch.Tensor,
        prev_action: Optional[torch.Tensor] = None,
        hard: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-step online rollout inference: updates GRU trajectory, policy fingerprint EMA,
        and neighbor behavioral surprise EMA.
        """
        num_agents = obs.shape[0]
        device = obs.device
        if self._h_state is None or self._h_state.shape[0] != num_agents or self._h_state.device != device:
            self.reset_episode_state(num_agents, device)

        if prev_action is None:
            prev_oh = torch.zeros(num_agents, self.act_dim, device=device, dtype=obs.dtype)
        else:
            prev_oh = F.one_hot(prev_action.long().clamp(0, self.act_dim - 1), self.act_dim).to(obs.dtype)
            if not self._observed_external:
                self._fp_state = (1.0 - self.fp_ema) * self._fp_state + self.fp_ema * prev_oh
                if self._last_pred_logits is not None:
                    ce = F.cross_entropy(
                        self._last_pred_logits,
                        prev_action.long().clamp(0, self.act_dim - 1),
                        reduction="none",
                    ).clamp(max=6.0)
                    self._surprise_state = (
                        (1.0 - self.surprise_ema_alpha) * self._surprise_state
                        + self.surprise_ema_alpha * ce
                    )

        gru_in = torch.cat([obs, self._fp_state, prev_oh], dim=-1)
        h_next = self.traj_gru(gru_in, self._h_state)
        self._h_state = h_next.detach()

        # Predict action at current state using purely local [obs, h] to evaluate at next step
        pred_logits = self.action_pred_head(torch.cat([obs, h_next], dim=-1))
        self._last_pred_logits = pred_logits.detach()

        adj_b = adj_matrix.unsqueeze(0) if adj_matrix.dim() == 2 else adj_matrix
        active_mask, kl_loss, probs = self._infer_edges(
            obs.unsqueeze(0),
            h_next.unsqueeze(0),
            self._surprise_state.unsqueeze(0),
            adj_b,
            hard=hard,
        )
        return active_mask.squeeze(0), kl_loss, probs.squeeze(0)

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        adj_seq: torch.Tensor,
        prev_actions_seq: Optional[torch.Tensor] = None,
        executed_actions_seq: Optional[torch.Tensor] = None,
        agent_mask_seq: Optional[torch.Tensor] = None,
        surprise_seq: Optional[torch.Tensor] = None,
        hard: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Differentiable episode-sequence pass for PPO update.
        Args:
            obs_seq: (T, N, feat_dim)
            adj_seq: (N, N) or (T, N, N)
            prev_actions_seq: optional (T, N) executed actions at t-1 (-1 means none)
            executed_actions_seq: optional (T, N) actions to train self-supervised predictor
            agent_mask_seq: optional (T, N) mask of operational agents
        Returns:
            masks: (T, N, N)
            kl_loss: scalar
            pred_loss: scalar self-supervised cooperative action-prediction loss
            probs: (T, N, N)
        """
        T, N, _ = obs_seq.shape
        device = obs_seq.device
        dtype = obs_seq.dtype

        if adj_seq.dim() == 2:
            adj_batch = adj_seq.unsqueeze(0).expand(T, -1, -1)
        else:
            adj_batch = adj_seq

        h = torch.zeros(N, self.hidden_dim, device=device, dtype=dtype)
        fp = torch.full((N, self.act_dim), 1.0 / self.act_dim, device=device, dtype=dtype)
        if (
            self._ep_surprise_carry is not None
            and self._ep_surprise_carry.shape[0] == N
            and self._ep_surprise_carry.device == device
        ):
            surprise = self._ep_surprise_carry.detach().clone()
        else:
            surprise = torch.zeros(N, device=device, dtype=dtype)
        last_pred_logits: Optional[torch.Tensor] = None

        h_list = []
        surprise_list = []
        pred_logits_list = []

        for t in range(T):
            if prev_actions_seq is not None and t > 0:
                pa = prev_actions_seq[t]
                valid = pa >= 0
                if valid.any():
                    pa_clamped = pa.clamp(0, self.act_dim - 1).long()
                    prev_oh = F.one_hot(pa_clamped, self.act_dim).to(dtype)
                    prev_oh = prev_oh * valid.unsqueeze(-1).to(dtype)
                    fp = torch.where(
                        valid.unsqueeze(-1),
                        (1.0 - self.fp_ema) * fp + self.fp_ema * prev_oh,
                        fp,
                    )
                    if last_pred_logits is not None:
                        ce = F.cross_entropy(
                            last_pred_logits.detach(), pa_clamped, reduction="none"
                        ).clamp(max=6.0)
                        surprise = torch.where(
                            valid,
                            (1.0 - self.surprise_ema_alpha) * surprise
                            + self.surprise_ema_alpha * ce,
                            surprise,
                        )
                else:
                    prev_oh = torch.zeros(N, self.act_dim, device=device, dtype=dtype)
            else:
                prev_oh = torch.zeros(N, self.act_dim, device=device, dtype=dtype)

            gru_in = torch.cat([obs_seq[t], fp, prev_oh], dim=-1)
            h = self.traj_gru(gru_in, h)
            pred_logits = self.action_pred_head(torch.cat([obs_seq[t], h], dim=-1))
            last_pred_logits = pred_logits

            h_list.append(h)
            surprise_list.append(surprise)
            pred_logits_list.append(pred_logits)

        h_seq = torch.stack(h_list, dim=0)  # (T, N, H)
        eff_surprise_seq = (
            surprise_seq if surprise_seq is not None else torch.stack(surprise_list, dim=0)
        )  # (T, N)
        pred_logits_seq = torch.stack(pred_logits_list, dim=0)  # (T, N, act_dim)

        masks, kl_loss, probs = self._infer_edges(
            obs_seq, h_seq, eff_surprise_seq, adj_batch, hard=hard
        )

        # Self-supervised cooperative action predictor loss (robust clamped CE so outliers can't corrupt it)
        pred_loss = torch.tensor(0.0, device=device, dtype=dtype)
        if executed_actions_seq is not None:
            targets = executed_actions_seq.long().clamp(0, self.act_dim - 1).reshape(-1)
            ce_all = F.cross_entropy(
                pred_logits_seq.reshape(-1, self.act_dim), targets, reduction="none"
            )
            # Robust Huber-style saturation prevents adversarial/compromised steps from hijacking predictor
            ce_robust = torch.clamp(ce_all, max=2.0)
            if agent_mask_seq is not None:
                m = agent_mask_seq.reshape(-1).to(dtype)
                pred_loss = (ce_robust * m).sum() / m.sum().clamp(min=1.0)
            else:
                pred_loss = ce_robust.mean()

        return masks, kl_loss, pred_loss, probs

    def forward(
        self,
        node_features: torch.Tensor,
        adj_matrix: torch.Tensor,
        hard: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compatibility forward for stateless single-tensor tests."""
        if node_features.dim() == 2:
            masks, kl_loss, _, _ = self.forward_sequence(
                node_features.unsqueeze(0), adj_matrix, hard=hard
            )
            return masks.squeeze(0), kl_loss
        masks, kl_loss, _, _ = self.forward_sequence(node_features, adj_matrix, hard=hard)
        return masks, kl_loss
