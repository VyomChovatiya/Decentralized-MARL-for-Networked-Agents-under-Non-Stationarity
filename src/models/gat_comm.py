"""
Multi-Head Graph Attention Communication Layer (Track 3)
Implements GATv2-style dynamic neighbor attention over k-hop graph topologies (MAGIC/DGN baseline).
"""
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class GATCommunicationLayer(nn.Module):
    """
    k-hop Multi-Head Graph Attention (GATv2) Communication Layer.
    Dynamically weights neighbor messages using learned attention scores over physical edges.
    Returns both node embeddings and the mean attention matrix for interpretability.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        k_hops: int = 1,
        num_heads: int = 4,
        negative_slope: float = 0.2,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.k_hops = max(1, k_hops)
        self.num_heads = max(1, num_heads)
        self.head_dim = max(4, out_features // self.num_heads)
        self.negative_slope = negative_slope

        inner_dim = self.num_heads * self.head_dim

        self.src_projs = nn.ModuleList()
        self.dst_projs = nn.ModuleList()
        self.val_projs = nn.ModuleList()
        self.attn_vecs = nn.ParameterList()
        self.out_projs = nn.ModuleList()
        self.self_linears = nn.ModuleList()

        for l in range(self.k_hops):
            d_in = in_features if l == 0 else out_features
            self.src_projs.append(nn.Linear(d_in, inner_dim, bias=False))
            self.dst_projs.append(nn.Linear(d_in, inner_dim, bias=False))
            self.val_projs.append(nn.Linear(d_in, inner_dim, bias=False))
            vec = nn.Parameter(torch.empty(1, self.num_heads, 1, 1, self.head_dim))
            nn.init.xavier_uniform_(vec)
            self.attn_vecs.append(vec)
            self.out_projs.append(nn.Linear(inner_dim, out_features))
            self.self_linears.append(nn.Linear(d_in, out_features))

    def forward(
        self,
        node_features: torch.Tensor,
        adj_matrix: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            node_features: (N, F) or (B, N, F)
            adj_matrix: (N, N) or (B, N, N)
        Returns:
            embeddings: (N, out_features) or (B, N, out_features)
            mean_attn: (N, N) or (B, N, N) attention weights from final hop
        """
        is_batched = node_features.dim() == 3
        if not is_batched:
            node_features = node_features.unsqueeze(0)

        B, N, _ = node_features.shape

        if adj_matrix.dim() == 2:
            A = adj_matrix.unsqueeze(0).expand(B, -1, -1)
        else:
            A = adj_matrix
            if A.shape[0] == 1 and B > 1:
                A = A.expand(B, -1, -1)

        # Ensure diagonal self-loops are valid so softmax never sees an all-masked row
        eye = torch.eye(N, device=A.device, dtype=A.dtype).unsqueeze(0)
        valid_edges = (A + eye) > 0  # (B, N, N)
        attn_mask = valid_edges.unsqueeze(1)  # (B, 1, N, N)

        H = node_features
        mean_attn = None

        for l in range(self.k_hops):
            # (B, N, H_num, d_h) -> (B, H_num, N, d_h)
            q = self.dst_projs[l](H).view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            k = self.src_projs[l](H).view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            v = self.val_projs[l](H).view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

            # GATv2 dynamic attention: e_{ij} = a^T LeakyReLU(q_i + k_j)
            pair = F.leaky_relu(q.unsqueeze(3) + k.unsqueeze(2), negative_slope=self.negative_slope)
            scores = (pair * self.attn_vecs[l]).sum(dim=-1)  # (B, H_num, N, N)
            scores = scores.masked_fill(~attn_mask, -1e9)
            attn = torch.softmax(scores, dim=-1)  # (B, H_num, N, N)

            # Aggregate neighbor values: (B, H_num, N, d_h)
            agg = torch.matmul(attn, v)
            agg = agg.permute(0, 2, 1, 3).reshape(B, N, self.num_heads * self.head_dim)

            H = torch.tanh(self.out_projs[l](agg) + self.self_linears[l](H))
            mean_attn = attn.mean(dim=1)  # (B, N, N)

        if not is_batched:
            H = H.squeeze(0)
            mean_attn = mean_attn.squeeze(0)

        return H, mean_attn
