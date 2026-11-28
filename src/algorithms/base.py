"""
Shared Rollout Buffer, Corrected GAE Computation, and Trainer Utilities (Track 1/2).
Properly distinguishes environment termination from timeout truncation.
"""
from typing import Dict, Iterable, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn


class MultiAgentRolloutBuffer:
    """
    Stores multi-agent episode transitions including separate termination/truncation flags,
    bootstrap next values for timeouts, operational agent masks, and optional graph/mask traces.
    """

    def __init__(self):
        self.obs: List[torch.Tensor] = []
        self.executed_actions = []
        self.actions: List[torch.Tensor] = []
        self.log_probs: List[torch.Tensor] = []
        self.rewards: List[np.ndarray] = []
        self.dones: List[bool] = []
        self.terminateds: List[bool] = []
        self.truncateds: List[bool] = []
        self.values: List[torch.Tensor] = []
        self.next_values: List[Optional[torch.Tensor]] = []
        self.adjs: List[torch.Tensor] = []
        self.agent_masks: List[Optional[torch.Tensor]] = []
        self.edge_masks: List[Optional[torch.Tensor]] = []
        self.edge_probs: List[Optional[torch.Tensor]] = []
        self.prev_actions: List[Optional[torch.Tensor]] = []
        self.fingerprints: List[Optional[torch.Tensor]] = []
        self.surprise_emas: List[Optional[torch.Tensor]] = []

    def clear(self):
        self.obs.clear()
        self.executed_actions.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.terminateds.clear()
        self.truncateds.clear()
        self.values.clear()
        self.next_values.clear()
        self.adjs.clear()
        self.agent_masks.clear()
        self.edge_masks.clear()
        self.edge_probs.clear()
        self.prev_actions.clear()
        self.fingerprints.clear()
        self.surprise_emas.clear()


def compute_gae(
    rewards_np: np.ndarray,
    values_np: np.ndarray,
    next_values_np: Optional[np.ndarray],
    terminateds: List[bool],
    truncateds: List[bool],
    gamma: float,
    gae_lambda: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Generalized Advantage Estimation (GAE) with proper timeout truncation bootstrapping.

    - If terminated[t] is True: bootstrap V(s_{t+1}) = 0 and reset GAE trace.
    - If truncated[t] is True (and not terminated[t]): bootstrap V(s_{t+1}) from next_values_np[t]
      and reset GAE trace so returns do not bleed across episode boundaries.
    """
    T = len(terminateds)
    advantages = np.zeros_like(values_np, dtype=np.float32)
    last_gae = np.zeros_like(values_np[0], dtype=np.float32)
    zeros_val = np.zeros_like(values_np[0], dtype=np.float32)

    for t in reversed(range(T)):
        is_term = bool(terminateds[t])
        is_trunc = bool(truncateds[t])

        if is_term:
            next_val = zeros_val
            gae_mask = 0.0
        elif is_trunc:
            if next_values_np is not None and next_values_np[t] is not None:
                next_val = next_values_np[t]
            else:
                next_val = values_np[t]
            gae_mask = 0.0
        elif t == T - 1:
            if next_values_np is not None and next_values_np[t] is not None:
                next_val = next_values_np[t]
            else:
                next_val = zeros_val
            gae_mask = 0.0
        else:
            next_val = values_np[t + 1]
            gae_mask = 1.0

        delta = rewards_np[t] + gamma * next_val - values_np[t]
        last_gae = delta + gamma * gae_lambda * gae_mask * last_gae
        advantages[t] = last_gae

    returns = advantages + values_np
    return advantages, returns


def masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Compute elementwise mean, respecting optional binary/float mask."""
    if mask is None:
        return x.mean()
    m = mask.to(dtype=x.dtype, device=x.device).reshape_as(x)
    denom = m.sum().clamp(min=1.0)
    return (x * m).sum() / denom


def count_trainable_params(modules: Iterable[nn.Module]) -> int:
    """Count unique trainable parameters across modules."""
    seen = set()
    total = 0
    for mod in modules:
        for p in mod.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
    return int(total)


def to_cpu_tensor(x: Any, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(dtype=dtype)
    return torch.tensor(x, dtype=dtype)
