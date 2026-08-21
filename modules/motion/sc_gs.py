import math

import torch
import torch.nn as nn

from .base import MotionModule
from .mlp_deformable import positional_encoding
from .proxy_utils import chunked_knn, procrustes_rotation
from ..utils import quat_mul, quat_normalize, quat_to_rotmat


def _conj(q):
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def _inverse_softplus(y):
    return math.log(math.expm1(y))


class SCGSMotion(MotionModule):
    """SC-GS sparse control points (Huang et al., arXiv:2312.14937).

    N_p learnable control points carry SE(3) transforms predicted by a
    deformation MLP Psi(p_i, t) -> (r_i^t, T_i^t) (Eq. 4); Gaussians are
    skinned with K-nearest-node RBF weights (Eq. 5) via linear blend
    skinning (Eqs. 6-7):

        mu' = sum_jk w_jk [R_k (mu - p_k) + p_k + T_k]
        q'  = normalize(sum_jk w_jk r_k^t (*) q)

    Node transforms are re-baselined against their t=0 values so deltas
    vanish at t=0 (canonical-space convention of this harness). ARAP
    regularization (Eqs. 8-10) keeps neighboring node trajectories locally
    rigid, estimated with weighted Procrustes rotations.
    """

    rot_composition = "multiplicative"
    has_per_gaussian_state = True

    def __init__(
        self,
        n_gaussians,
        n_nodes=256,
        knn_k=4,
        pe_nodes=6,
        pe_t=6,
        width=256,
        depth=8,
        radius_init=0.35,
        arap=True,
        arap_weight=0.01,
        arap_neighbors=6,
        knn_refresh=50,
        lr=1.6e-4,
    ):
        super().__init__()
        self.n_gaussians = n_gaussians
        self.knn_k = knn_k
        self.arap_enabled = arap
        self.arap_weight = arap_weight
        self.arap_neighbors = arap_neighbors
        self.knn_refresh = knn_refresh
        self.lr = lr

        self.node_positions = nn.Parameter(torch.randn(n_nodes, 3) * 0.1)
        self.node_radius_raw = nn.Parameter(torch.full((n_nodes,), _inverse_softplus(radius_init)))
        self.register_buffer("knn_idx", torch.zeros(n_gaussians, knn_k, dtype=torch.long))
        self.register_buffer("node_knn_idx", torch.zeros(n_nodes, arap_neighbors, dtype=torch.long))
        self._knn_ready = False
        self._knn_dirty = True

        in_dim = 2 * pe_nodes * 3 + 2 * pe_t
        layers = [nn.Linear(in_dim, width)]
        for layer_i in range(1, depth):
            layers.append(nn.Linear(width + (in_dim if layer_i == 4 else 0), width))
        self.layers = nn.ModuleList(layers)
        self.act = nn.ReLU(inplace=True)
        self.pe_nodes = pe_nodes
        self.pe_t = pe_t
        self.head_T = nn.Linear(width, 3)
        self.head_r = nn.Linear(width, 4)
        nn.init.zeros_(self.head_T.weight)
        nn.init.zeros_(self.head_T.bias)
        # rotation head must emit identity quaternions at init (a zero quat
        # is not a rotation under multiplicative composition)
        nn.init.zeros_(self.head_r.weight)
        with torch.no_grad():
            self.head_r.bias.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]))

    def radii(self):
        return torch.nn.functional.softplus(self.node_radius_raw) + 1e-5

    def _psi(self, node_enc, t_enc):
        h = torch.cat([node_enc, t_enc], dim=-1)
        inp = h
        for i, layer in enumerate(self.layers):
            if i == 4:
                h = torch.cat([h, inp], dim=-1)
            h = self.act(layer(h))
        return self.head_r(h), self.head_T(h)

    def _node_transforms(self, times):
        """times: (U,) unique times -> quats (Np, U, 4), translations (Np, U, 3).

        Differentiable through node positions and MLP weights."""
        enc_n = positional_encoding(self.node_positions, self.pe_nodes)
        outs_r, outs_T = [], []
        for tv in times:
            enc_t = positional_encoding(
                tv.reshape(1).expand(self.node_positions.shape[0]), self.pe_t
            )
            r, T = self._psi(enc_n, enc_t)
            outs_r.append(r)
            outs_T.append(T)
        return torch.stack(outs_r, dim=1), torch.stack(outs_T, dim=1)

    def forward(self, xyz, t, idx=None):
        dev = xyz.device
        M = xyz.shape[0]
        if not self._knn_ready or self.knn_idx.shape[0] != self.n_gaussians:
            self._ensure_knn(xyz, M)
        rows = idx if idx is not None else torch.arange(M, device=dev)
        nn_idx = self.knn_idx[rows]
        nodes = self.node_positions

        # node transforms at queried times. Rendering-style calls (full
        # cloud, few unique times) evaluate Psi once per unique time on all
        # nodes and gather -- the paper's deployment pattern; batched
        # regression calls fall back to per-row evaluation.
        enc_n_all = positional_encoding(nodes, self.pe_nodes)
        uniq_t, inverse = torch.unique(t.reshape(-1).to(dev).float(), return_inverse=True)
        if uniq_t.numel() <= 64:
            qr_u, T_u = self._node_transforms(uniq_t)
            inv_k = inverse.view(-1, 1).expand(-1, self.knn_k)
            qr_t = quat_normalize(qr_u[nn_idx, inv_k])
            T_t = T_u[nn_idx, inv_k]
        else:
            enc_n_rows = enc_n_all[nn_idx].reshape(M * self.knn_k, -1)
            t_flat = t.reshape(-1).to(dev).float().view(-1, 1).expand(M, self.knn_k).reshape(-1)
            qr_t, T_t = self._psi(enc_n_rows, positional_encoding(t_flat, self.pe_t))
            qr_t = quat_normalize(qr_t.view(M, self.knn_k, 4))
            T_t = T_t.view(M, self.knn_k, 3)

        # t=0 baseline (differentiable), evaluated once per call on all nodes
        z = torch.zeros(1, device=dev)
        qr_0, T_0 = self._node_transforms(z)
        gqr_0 = qr_0[:, 0][nn_idx]
        gT_0 = T_0[:, 0][nn_idx]

        dqr = quat_mul(qr_t, _conj(gqr_0))
        A = quat_to_rotmat(dqr)
        pk = nodes[nn_idx]
        b = (pk + T_t) - torch.einsum("mkij,mkj->mki", A, (pk + gT_0))

        d = (xyz.unsqueeze(1) - pk).norm(dim=-1)
        sig = self.radii()[nn_idx]
        w = torch.exp(-(d ** 2) / (2 * sig ** 2))
        w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-10)

        y = (A @ xyz.unsqueeze(1).unsqueeze(-1)).squeeze(-1) + b
        dx = (w.unsqueeze(-1) * (y - xyz.unsqueeze(1))).sum(dim=1)
        dq = quat_normalize((w.unsqueeze(-1) * dqr).sum(dim=1))
        return dx, dq, torch.zeros_like(dx)

    def _ensure_knn(self, xyz, m_rows):
        with torch.no_grad():
            src = xyz[:m_rows].detach()
            self.knn_idx = chunked_knn(src, self.node_positions.detach(), self.knn_k)
            self.node_knn_idx = chunked_knn(
                self.node_positions.detach(),
                self.node_positions.detach(),
                self.arap_neighbors + 1,
            )[:, 1:]
        self._knn_ready = True

    def aux_losses(self):
        if not self.arap_enabled or not self._knn_ready:
            return {}
        dev = self.node_positions.device
        t1 = torch.rand(1, device=dev)
        t2 = torch.rand(1, device=dev)
        P = self.node_positions
        _, T_all = self._node_transforms(torch.cat([t1, t2]))
        p1 = P + T_all[:, 0]
        p2 = P + T_all[:, 1]

        nb = self.node_knn_idx
        w_nb = torch.exp(
            -(P.unsqueeze(1) - P[nb]).norm(dim=-1) ** 2 / (2 * self.radii().unsqueeze(1) ** 2)
        )
        c1 = (w_nb.unsqueeze(-1) * p1[nb]).sum(dim=1)
        c2 = (w_nb.unsqueeze(-1) * p2[nb]).sum(dim=1)
        R_hat = procrustes_rotation(p2[nb] - c2.unsqueeze(1), p1[nb] - c1.unsqueeze(1))
        resid = (p1.unsqueeze(1) - p1[nb]) - torch.einsum(
            "nij,nkj->nki", R_hat, (p2.unsqueeze(1) - p2[nb])
        )
        loss = (w_nb.unsqueeze(-1) * resid ** 2).sum(dim=1).mean()
        return {"arap": self.arap_weight * loss}

    def set_step(self, step, total_steps):
        if step % self.knn_refresh == 0:
            self._knn_dirty = True

    @torch.no_grad()
    def post_step(self, xyz=None, step=None, **kw):
        if xyz is not None and self._knn_dirty:
            self._ensure_knn(xyz, xyz.shape[0])
            self._knn_dirty = False
        return {}

    def add_gaussians(self, new_xyz, new_quat, new_log_s):
        n = new_xyz.shape[0]
        dev = self.knn_idx.device
        self.knn_idx = torch.cat(
            [self.knn_idx, torch.zeros(n, self.knn_k, dtype=torch.long, device=dev)], dim=0
        )
        self.n_gaussians += n
        self._knn_dirty = True

    def prune_gaussians(self, keep_mask):
        self.knn_idx = self.knn_idx[keep_mask]
        self.n_gaussians = int(keep_mask.sum())
        self._knn_dirty = True
