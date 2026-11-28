"""Experimental soft-posterior BayesG with causal reward/behavior change detection."""

import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .bayesg import BayesGTrainer
from src.models.bayes_ego import TemporalBayesGEgoInference


class AdaptiveInference(TemporalBayesGEgoInference):
    def __init__(
        self,
        *args,
        reward_coef=0.5,
        temporal_coef=0.05,
        adaptive_weighting=True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.reward_head = nn.Sequential(
            nn.Linear(self.hidden_dim + self.act_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 1),
        )
        self.reward_coef = reward_coef
        self.temporal_coef = temporal_coef
        self.adaptive_weighting = adaptive_weighting
        self.reward_targets = None
        self.extra_loss = torch.tensor(0.0)
        self.diagnostics = {}

    def _infer_edges(self, obs_batch, h_batch, surprise_batch, adj_batch, hard=False):
        # Change is context, never a hard-coded penalty on a sender.
        n = h_batch.shape[1]
        hi = h_batch.unsqueeze(2).expand(-1, -1, n, -1)
        hj = h_batch.unsqueeze(1).expand(-1, n, -1, -1)
        si = surprise_batch.unsqueeze(2).expand(-1, -1, n)
        sj = surprise_batch.unsqueeze(1).expand(-1, n, -1)
        diff = (obs_batch.unsqueeze(2) - obs_batch.unsqueeze(1)).abs().mean(-1)
        features = torch.cat(
            [
                hi,
                hj,
                (hi - hj).abs(),
                sj[..., None],
                (si - sj).abs()[..., None],
                diff[..., None],
            ],
            -1,
        )
        p = self.edge_mlp(features).squeeze(-1).sigmoid()
        eye = torch.eye(n, device=p.device)[None]
        physical = (adj_batch > 0).float() * (1 - eye)
        mask = p * physical + eye
        pc = p.clamp(1e-6, 1 - 1e-6)
        kl = (
            pc * (pc / self.prior_prob).log()
            + (1 - pc) * ((1 - pc) / (1 - self.prior_prob)).log()
        )
        return mask, (kl * physical).sum() / physical.sum().clamp(min=1), p

    def forward_sequence(
        self,
        obs_seq,
        adj_seq,
        prev_actions_seq=None,
        executed_actions_seq=None,
        agent_mask_seq=None,
        surprise_seq=None,
        hard=False,
    ):
        tmax, n, _ = obs_seq.shape
        h = obs_seq.new_zeros(n, self.hidden_dim)
        fp = obs_seq.new_full((n, self.act_dim), 1 / self.act_dim)
        hs, preds = [], []
        for t in range(tmax):
            oh = obs_seq.new_zeros(n, self.act_dim)
            if prev_actions_seq is not None:
                pa = prev_actions_seq[t]
                oh = F.one_hot(pa.clamp(0, self.act_dim - 1).long(), self.act_dim).to(
                    obs_seq.dtype
                )
                oh = oh * (pa >= 0)[:, None]
                if t > 0:
                    fp = (1 - self.fp_ema) * fp + self.fp_ema * oh
            h = self.traj_gru(torch.cat([obs_seq[t], fp, oh], -1), h)
            hs.append(h)
            preds.append(self.action_pred_head(torch.cat([obs_seq[t], h], -1)))
        hs = torch.stack(hs)
        changes = (
            surprise_seq if surprise_seq is not None else obs_seq.new_zeros(tmax, n)
        )
        adj = adj_seq.expand(tmax, -1, -1) if adj_seq.dim() == 2 else adj_seq
        masks, kl, probs = self._infer_edges(obs_seq, hs, changes, adj)
        weights = (
            agent_mask_seq if agent_mask_seq is not None else obs_seq.new_ones(tmax, n)
        )
        action_loss = obs_seq.new_zeros(())
        reward_loss = obs_seq.new_zeros(())
        if executed_actions_seq is not None:
            targets = executed_actions_seq.long()
            ce = F.cross_entropy(
                torch.stack(preds).reshape(-1, self.act_dim),
                targets.reshape(-1),
                reduction="none",
            ).reshape(tmax, n)
            action_loss = (ce * weights).sum() / weights.sum().clamp(min=1)
            if self.reward_targets is not None:
                oh = F.one_hot(targets, self.act_dim).to(obs_seq.dtype)
                rp = self.reward_head(torch.cat([hs, oh], -1)).squeeze(-1)
                err = F.smooth_l1_loss(rp, self.reward_targets, reduction="none")
                reward_loss = (err * weights).sum() / weights.sum().clamp(min=1)
        temporal = obs_seq.new_zeros(())
        if tmax > 1:
            p = probs[1:].clamp(1e-6, 1 - 1e-6)
            old = probs[:-1].detach().clamp(1e-6, 1 - 1e-6)
            d = torch.maximum(changes[1:, :, None], changes[1:, None, :]).detach()
            keep = (adj[1:] > 0) * (adj[:-1] > 0) * (1 - torch.eye(n, device=p.device))
            weight = (1 - d) if self.adaptive_weighting else torch.ones_like(d)
            div = p * (p / old).log() + (1 - p) * ((1 - p) / (1 - old)).log()
            temporal = (div * weight * keep).sum() / keep.sum().clamp(min=1)
        self.extra_loss = self.reward_coef * reward_loss + self.temporal_coef * temporal
        self.diagnostics = dict(
            reward_pred_loss=float(reward_loss.detach()),
            temporal_kl=float(temporal.detach()),
            change_score=float(changes.mean()),
        )
        return masks, kl, action_loss, probs


class AdaptiveBayesGTrainer(BayesGTrainer):
    def __init__(
        self,
        obs_dim,
        reward_coef=0.5,
        temporal_coef=0.05,
        adaptive_weighting=True,
        **kwargs,
    ):
        super().__init__(obs_dim=obs_dim + 1, mode="temporal_bayesg", **kwargs)
        old = self.bayes_ego
        self.bayes_ego = AdaptiveInference(
            feat_dim=obs_dim + 1,
            act_dim=self.act_dim,
            hidden_dim=old.hidden_dim,
            prior_prob=0.85,
            reward_coef=reward_coef,
            temporal_coef=temporal_coef,
            adaptive_weighting=adaptive_weighting,
        ).to(self.device)
        self.all_params = (
            list(self.bayes_ego.parameters())
            + list(self.gnn.parameters())
            + list(self.actor.parameters())
            + list(self.critic.parameters())
        )
        self.optimizer = torch.optim.Adam(self.all_params, lr=kwargs.get("lr", 3e-4))
        self.calibration = None
        self.previous_reward = None
        self.change = None
        self.reward_targets = []

    def reset_episode(self, num_agents=None):
        super().reset_episode(num_agents)
        if num_agents is not None:
            if (
                self.calibration is None
                or self.calibration["mean"].shape[0] != num_agents
            ):
                self.calibration = dict(
                    mean=np.zeros((num_agents, 2)),
                    var=np.ones((num_agents, 2)),
                    reward_mean=np.zeros(num_agents),
                    reward_var=np.ones(num_agents),
                )
            self.previous_reward = torch.zeros(num_agents, device=self.device)
            self.change = torch.zeros(num_agents, device=self.device)
            self.bayes_ego._surprise_state.zero_()
        self.reward_targets = []

    def _augment(self, obs):
        if self.previous_reward is None:
            self.reset_episode(obs.shape[0])
        return torch.cat([obs, self.previous_reward[:, None]], -1)

    def select_action(self, obs_tensor, adj_tensor, **kwargs):
        self.bayes_ego._surprise_state = (
            self.change.clone()
            if self.change is not None
            else torch.zeros(obs_tensor.shape[0], device=self.device)
        )
        return super().select_action(self._augment(obs_tensor), adj_tensor, **kwargs)

    def store_transition(self, obs, *args, **kwargs):
        return super().store_transition(self._augment(obs), *args, **kwargs)

    def compute_value(self, obs_tensor, adj_tensor):
        return super().compute_value(self._augment(obs_tensor), adj_tensor)

    def observe_outcome(self, actions, rewards):
        """After executing an action; only received rewards are visible here."""
        c = self.calibration
        r = np.asarray(rewards, dtype=float)
        normalized = (r - c["reward_mean"]) / np.maximum(c["reward_var"] ** 0.5, 1e-6)
        target = torch.tensor(normalized, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            ce = F.cross_entropy(
                self.bayes_ego._last_pred_logits, actions, reduction="none"
            )
            oh = F.one_hot(actions, self.act_dim).float()
            prediction = self.bayes_ego.reward_head(
                torch.cat([self.bayes_ego._h_state, oh], -1)
            ).squeeze(-1)
            error = torch.stack([ce, (prediction - target).abs()], -1).cpu().numpy()
        z = (error - c["mean"]) / np.maximum(np.sqrt(c["var"]), 1e-6)
        if self.bayes_ego.reward_coef == 0:
            z[:, 1] = 0
        self.change = torch.tensor(
            1 - np.exp(-np.maximum(z, 0).max(-1)),
            dtype=torch.float32,
            device=self.device,
        )
        residual = error - c["mean"]
        c["mean"] = 0.99 * c["mean"] + 0.01 * error
        c["var"] = 0.99 * c["var"] + 0.01 * (residual**2)
        c["reward_var"] = 0.99 * c["reward_var"] + 0.01 * (r - c["reward_mean"]) ** 2
        c["reward_mean"] = 0.99 * c["reward_mean"] + 0.01 * r
        self.previous_reward = target.detach()
        self.reward_targets.append(target)
        self.observe_executed_actions(actions)
        self.bayes_ego._surprise_state = self.change.clone()

    def update(self, adj_tensor=None):
        self.bayes_ego.reward_targets = (
            torch.stack(self.reward_targets) if self.reward_targets else None
        )
        out = super().update(adj_tensor)
        self.bayes_ego.extra_loss = self.bayes_ego.extra_loss.detach()
        out.update(self.bayes_ego.diagnostics)
        self.reward_targets = []
        return out

    def get_temporal_state(self):
        return dict(
            base=super().get_temporal_state(),
            calibration=copy.deepcopy(self.calibration),
            reward=(
                self.previous_reward.clone()
                if self.previous_reward is not None
                else None
            ),
            change=self.change.clone() if self.change is not None else None,
        )

    def set_temporal_state(self, state):
        super().set_temporal_state(state["base"])
        self.calibration = copy.deepcopy(state["calibration"])
        self.previous_reward = (
            state["reward"].clone() if state["reward"] is not None else None
        )
        self.change = state["change"].clone() if state["change"] is not None else None
