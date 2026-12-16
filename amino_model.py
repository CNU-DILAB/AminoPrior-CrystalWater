from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from .utils import torch_unit_vector


@dataclass
class ModelConfig:
    aa_vocab_size: int = 20
    max_atoms: int = 64
    hidden_dim: int = 96
    num_layers: int = 4
    num_rbf: int = 24
    rbf_cutoff: float = 9.0
    coord_step: float = 0.20
    dropout: float = 0.05
    use_aa_embedding: bool = True
    use_atom_index_embedding: bool = True
    use_count_head: bool = False


class RBFExpansion(nn.Module):
    """Gaussian radial basis expansion for inter-node distances."""

    def __init__(self, num_rbf: int, cutoff: float) -> None:
        super().__init__()
        centers = torch.linspace(0.0, cutoff, num_rbf)
        self.register_buffer("centers", centers)
        self.gamma = nn.Parameter(torch.tensor(10.0 / max(cutoff, 1e-6)), requires_grad=False)
        self.cutoff = float(cutoff)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        d = distances.unsqueeze(-1)
        rbf = torch.exp(-self.gamma * (d - self.centers) ** 2)
        cutoff = 0.5 * (torch.cos(torch.clamp(distances, max=self.cutoff) * torch.pi / self.cutoff) + 1.0)
        cutoff = torch.where(distances <= self.cutoff, cutoff, torch.zeros_like(cutoff))
        return rbf * cutoff.unsqueeze(-1)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EquivariantQueryBlock(nn.Module):
    """One sparse query-water message-passing block.

    Scalar updates depend only on invariant quantities.  Coordinate updates are
    sums of relative vectors multiplied by invariant scalar weights, making the
    refined coordinates E(3)-equivariant.
    """

    def __init__(self, hidden_dim: int, num_rbf: int, dropout: float, coord_step: float) -> None:
        super().__init__()
        self.atom_edge = MLP(2 * hidden_dim + num_rbf, hidden_dim, hidden_dim + 1, dropout)
        self.query_edge = MLP(2 * hidden_dim + num_rbf, hidden_dim, hidden_dim + 1, dropout)
        self.node_update = MLP(3 * hidden_dim, hidden_dim, hidden_dim, dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        self.coord_step = float(coord_step)

    def _aggregate_edges(
        self,
        h_i: torch.Tensor,
        h_j: torch.Tensor,
        rbf: torch.Tensor,
        rel: torch.Tensor,
        mask: torch.Tensor,
        edge_mlp: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # h_i: (B,Q,H), h_j: (B,N,H), rbf: (B,Q,N,R), rel: (B,Q,N,3), mask: (B,Q,N)
        b, q, n, _ = rbf.shape
        h_i_exp = h_i[:, :, None, :].expand(-1, -1, n, -1)
        h_j_exp = h_j[:, None, :, :].expand(-1, q, -1, -1)
        edge_in = torch.cat([h_i_exp, h_j_exp, rbf], dim=-1)
        edge_out = edge_mlp(edge_in)
        msg = edge_out[..., :-1]
        vec_w = torch.tanh(edge_out[..., -1:])
        mask_f = mask.unsqueeze(-1).to(msg.dtype)
        denom = torch.clamp(mask_f.sum(dim=2), min=1.0)
        scalar = (msg * mask_f).sum(dim=2) / denom
        vector = (rel * vec_w * mask_f).sum(dim=2) / denom
        return scalar, vector

    def forward(
        self,
        h_q: torch.Tensor,
        x_q: torch.Tensor,
        h_a: torch.Tensor,
        x_a: torch.Tensor,
        atom_mask: torch.Tensor,
        query_mask: torch.Tensor,
        rbf_layer: RBFExpansion,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rel_a = x_q[:, :, None, :] - x_a[:, None, :, :]
        d_a = torch.linalg.norm(rel_a, dim=-1)
        mask_a = (atom_mask[:, None, :] > 0.5) & (d_a <= rbf_layer.cutoff)
        rbf_a = rbf_layer(d_a)
        scalar_a, vector_a = self._aggregate_edges(h_q, h_a, rbf_a, rel_a, mask_a, self.atom_edge)

        rel_q = x_q[:, :, None, :] - x_q[:, None, :, :]
        d_q = torch.linalg.norm(rel_q, dim=-1)
        eye = torch.eye(x_q.shape[1], dtype=torch.bool, device=x_q.device)[None, :, :]
        mask_q = (query_mask[:, None, :] > 0.5) & (~eye) & (d_q <= rbf_layer.cutoff)
        rbf_q = rbf_layer(d_q)
        scalar_q, vector_q = self._aggregate_edges(h_q, h_q, rbf_q, rel_q, mask_q, self.query_edge)

        dh = self.node_update(torch.cat([h_q, scalar_a, scalar_q], dim=-1))
        h_q = self.norm(h_q + dh)
        dx = self.coord_step * (vector_a + 0.35 * vector_q)
        x_q = x_q + dx * query_mask.unsqueeze(-1).to(dx.dtype)
        return h_q, x_q


class EquivariantWaterGNN(nn.Module):
    """Residue-conditioned E(3)-equivariant query GNN.

    Inputs:
      atom_coords: (B,A,3)
      atom_mask: (B,A)
      aa_type: (B,)
      candidate_coords: (B,Q,3)
      candidate_mask: (B,Q)

    Outputs:
      logits: water occupancy logits for each query, invariant to rigid motion
      offsets: refined_coord - candidate_coord, equivariant vector
      coords: refined candidate coordinates, equivariant vector
      dipoles: unit vector dipole direction, equivariant vector
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = ModelConfig() if config is None else config
        h = self.config.hidden_dim
        self.aa_embedding = nn.Embedding(self.config.aa_vocab_size, h)
        self.atom_index_embedding = nn.Embedding(self.config.max_atoms, h)
        self.atom_mlp = MLP(2 * h, h, h, self.config.dropout)
        self.query_token = nn.Parameter(torch.zeros(h))
        nn.init.normal_(self.query_token, mean=0.0, std=0.02)
        self.query_mlp = MLP(h + 2, h, h, self.config.dropout)
        self.rbf = RBFExpansion(self.config.num_rbf, self.config.rbf_cutoff)
        self.layers = nn.ModuleList(
            [
                EquivariantQueryBlock(
                    hidden_dim=h,
                    num_rbf=self.config.num_rbf,
                    dropout=self.config.dropout,
                    coord_step=self.config.coord_step,
                )
                for _ in range(self.config.num_layers)
            ]
        )
        self.logit_head = MLP(h, h, 1, self.config.dropout)
        if self.config.use_count_head:
            self.count_head = MLP(h, h, 1, self.config.dropout)
        self.dipole_edge = MLP(2 * h + self.config.num_rbf, h, 1, self.config.dropout)

    def _make_atom_features(self, aa_type: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
        b, a = atom_mask.shape
        aa = torch.clamp(aa_type.long(), 0, self.config.aa_vocab_size - 1)
        aa_emb = self.aa_embedding(aa)[:, None, :].expand(-1, a, -1)
        if not self.config.use_aa_embedding:
            aa_emb = torch.zeros_like(aa_emb)
        atom_idx = torch.arange(a, device=atom_mask.device)
        atom_idx = torch.clamp(atom_idx, max=self.config.max_atoms - 1)
        idx_emb = self.atom_index_embedding(atom_idx)[None, :, :].expand(b, -1, -1)
        if not self.config.use_atom_index_embedding:
            idx_emb = torch.zeros_like(idx_emb)
        h_a = self.atom_mlp(torch.cat([aa_emb, idx_emb], dim=-1))
        return h_a * atom_mask.unsqueeze(-1).to(h_a.dtype)

    def _make_query_features(
        self,
        candidate_coords: torch.Tensor,
        atom_coords: torch.Tensor,
        atom_mask: torch.Tensor,
        query_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, q, _ = candidate_coords.shape
        atom_mask_f = atom_mask.unsqueeze(-1).to(candidate_coords.dtype)
        center = (atom_coords * atom_mask_f).sum(dim=1) / torch.clamp(atom_mask_f.sum(dim=1), min=1.0)
        rel_center = candidate_coords - center[:, None, :]
        radius = torch.linalg.norm(rel_center, dim=-1, keepdim=True)
        # nearest atom distance is an invariant scalar that helps discriminate shell candidates.
        rel_atom = candidate_coords[:, :, None, :] - atom_coords[:, None, :, :]
        d_atom = torch.linalg.norm(rel_atom, dim=-1)
        d_atom = torch.where(atom_mask[:, None, :] > 0.5, d_atom, torch.full_like(d_atom, 1e4))
        nearest = d_atom.min(dim=-1, keepdim=True).values
        token = self.query_token[None, None, :].expand(b, q, -1)
        h_q = self.query_mlp(torch.cat([token, radius / 8.0, nearest / 4.0], dim=-1))
        return h_q * query_mask.unsqueeze(-1).to(h_q.dtype)

    def _dipole_from_atoms(
        self,
        h_q: torch.Tensor,
        coords: torch.Tensor,
        h_a: torch.Tensor,
        atom_coords: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, q, h = h_q.shape
        a = h_a.shape[1]
        rel = coords[:, :, None, :] - atom_coords[:, None, :, :]
        dist = torch.linalg.norm(rel, dim=-1)
        rbf = self.rbf(dist)
        edge_in = torch.cat(
            [
                h_q[:, :, None, :].expand(-1, -1, a, -1),
                h_a[:, None, :, :].expand(-1, q, -1, -1),
                rbf,
            ],
            dim=-1,
        )
        weights = torch.tanh(self.dipole_edge(edge_in))
        mask = (atom_mask[:, None, :] > 0.5).unsqueeze(-1).to(weights.dtype)
        vec = (rel * weights * mask).sum(dim=2)
        return torch_unit_vector(vec)

    def forward(
        self,
        atom_coords: torch.Tensor,
        atom_mask: torch.Tensor,
        aa_type: torch.Tensor,
        candidate_coords: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        atom_coords = atom_coords.float()
        candidate_coords = candidate_coords.float()
        atom_mask = atom_mask.float()
        candidate_mask = candidate_mask.float()
        initial_coords = candidate_coords
        h_a = self._make_atom_features(aa_type, atom_mask)
        h_q = self._make_query_features(candidate_coords, atom_coords, atom_mask, candidate_mask)
        x_q = candidate_coords
        for layer in self.layers:
            h_q, x_q = layer(h_q, x_q, h_a, atom_coords, atom_mask, candidate_mask, self.rbf)

        logits = self.logit_head(h_q).squeeze(-1)
        logits = logits.masked_fill(candidate_mask <= 0.5, -1e6)
        dipoles = self._dipole_from_atoms(h_q, x_q, h_a, atom_coords, atom_mask)
        dipoles = dipoles * candidate_mask.unsqueeze(-1).to(dipoles.dtype)
        outputs = {
            "logits": logits,
            "offsets": x_q - initial_coords,
            "coords": x_q,
            "dipoles": dipoles,
        }
        if self.config.use_count_head:
            mask = candidate_mask.unsqueeze(-1).to(h_q.dtype)
            denom = torch.clamp(mask.sum(dim=1), min=1.0)
            pooled = (h_q * mask).sum(dim=1) / denom
            count_logits = self.count_head(pooled).squeeze(-1)
            count_fraction = torch.sigmoid(count_logits)
            outputs["count_logits"] = count_logits
            outputs["count_fraction"] = count_fraction
            outputs["count_pred"] = count_fraction * candidate_mask.sum(dim=1).to(count_fraction.dtype)
        return outputs
