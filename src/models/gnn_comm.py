"""
Graph Neural Network Communication Layer (Track 2 / Track 3)
Implements k-hop message passing over static or dynamic agent graph topologies
with pluggable neighborhood aggregators ('mean', 'median', 'trimmed_mean').
"""
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_sparse_edge_index(adj_matrix: torch.Tensor) -> torch.Tensor:
    """Convert a 2D adjacency matrix (N, N) into COO edge_index of shape (2, E)."""
    if adj_matrix.dim() != 2:
        raise ValueError(f"Expected 2D adj_matrix, got shape {tuple(adj_matrix.shape)}")
    edges = (adj_matrix > 0).nonzero(as_tuple=False)
    return edges.t().contiguous()


class GNNCommunicationLayer(nn.Module):
    """
    k-hop Graph Message Passing Layer.
    Propagates local features across neighboring agents using normalized adjacency
    or Byzantine-resilient coordinate-wise aggregators ('median', 'trimmed_mean').
    Includes a local self-projection skip path so agents retain local state awareness
    alongside aggregated neighborhood messages.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        k_hops: int = 1,
        aggregator: str = "mean",
        trim_ratio: float = 0.25,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.k_hops = max(1, k_hops)
        self.aggregator = aggregator.lower()
        self.trim_ratio = float(trim_ratio)
        if self.aggregator not in {"mean", "median", "trimmed_mean"}:
            raise ValueError(
                f"Unknown aggregator '{aggregator}'. Choose from 'mean', 'median', 'trimmed_mean'."
            )

        self.weights = nn.ParameterList(
            [
                nn.Parameter(
                    torch.empty(in_features if l == 0 else out_features, out_features)
                )
                for l in range(self.k_hops)
            ]
        )
        self.self_linears = nn.ModuleList(
            [
                nn.Linear(in_features if l == 0 else out_features, out_features)
                for l in range(self.k_hops)
            ]
        )
        for w in self.weights:
            nn.init.xavier_uniform_(w)

    def _robust_aggregate(self, H: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """
        Vectorized degree-grouped coordinate-wise median or trimmed-mean over active neighbors.
        Avoids NaN/Inf padding so gradients flow cleanly through selected coordinates.
        """
        batch_size, num_agents, feat_dim = H.shape
        A_flat = (A > 0).reshape(batch_size * num_agents, num_agents)
        degs = A_flat.sum(dim=-1)
        H_agg_flat = torch.zeros(
            batch_size * num_agents, feat_dim, device=H.device, dtype=H.dtype
        )

        for deg_val in torch.unique(degs).tolist():
            d = int(deg_val)
            rows = (degs == d).nonzero(as_tuple=True)[0]
            if d <= 0:
                b_idx = rows // num_agents
                n_idx = rows % num_agents
                H_agg_flat[rows] = H[b_idx, n_idx]
                continue

            nbrs = A_flat[rows].nonzero(as_tuple=True)[1].reshape(len(rows), d)
            b_idx = (rows // num_agents).unsqueeze(1).expand(-1, d)
            gathered = H[b_idx, nbrs]  # (num_rows, d, feat_dim)

            if self.aggregator == "median":
                agg = gathered.median(dim=1).values
            else:  # trimmed_mean
                if d >= 3:
                    sorted_vals, _ = gathered.sort(dim=1)
                    b_trim = min((d - 1) // 2, max(1, int(math.floor(self.trim_ratio * d))))
                    agg = sorted_vals[:, b_trim : d - b_trim, :].mean(dim=1)
                else:
                    agg = gathered.mean(dim=1)

            H_agg_flat[rows] = agg

        return H_agg_flat.reshape(batch_size, num_agents, feat_dim)

    def forward(
        self,
        node_features: torch.Tensor,
        adj_matrix: torch.Tensor,
        edge_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            node_features: (batch_size, num_agents, feat_dim) or (num_agents, feat_dim)
            adj_matrix: (num_agents, num_agents) or (batch_size, num_agents, num_agents)
            edge_mask: optional binary or continuous mask (num_agents, num_agents)
                       or (batch_size, num_agents, num_agents) for BayesG
        """
        is_batched = node_features.dim() == 3
        if not is_batched:
            node_features = node_features.unsqueeze(0)

        batch_size, num_agents, _ = node_features.shape

        if adj_matrix.dim() == 2:
            A = adj_matrix.unsqueeze(0).expand(batch_size, -1, -1)
        elif adj_matrix.dim() == 3:
            A = adj_matrix
            if A.shape[0] == 1 and batch_size > 1:
                A = A.expand(batch_size, -1, -1)
        else:
            raise ValueError(f"Expected 2D or 3D adj_matrix, got {tuple(adj_matrix.shape)}")

        if edge_mask is not None:
            if edge_mask.dim() == 2:
                mask_exp = edge_mask.unsqueeze(0).expand(batch_size, -1, -1)
            else:
                mask_exp = edge_mask
            # Gate neighbor connections while preserving self-loops on the diagonal
            eye = torch.eye(num_agents, device=A.device, dtype=A.dtype).unsqueeze(0)
            effective_mask = mask_exp * (1.0 - eye) + eye
            A = A * effective_mask

        if self.aggregator == "mean":
            deg = torch.sum(A, dim=-1, keepdim=True).clamp(min=1e-6)
            A_norm = A / deg
        else:
            A_norm = A

        H = node_features
        for l in range(self.k_hops):
            if self.aggregator == "mean":
                H_agg = torch.bmm(A_norm, H)
            else:
                H_agg = self._robust_aggregate(H, A_norm)

            msg_proj = torch.matmul(H_agg, self.weights[l])
            self_proj = self.self_linears[l](H)
            H = torch.tanh(msg_proj + self_proj)

        if not is_batched:
            H = H.squeeze(0)
        return H
