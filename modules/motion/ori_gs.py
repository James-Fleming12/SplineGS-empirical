import math

import torch
import torch.nn as nn

from .base import MotionModule
from .proxy_utils import (
    chunked_knn,
    dual_quat_blend,
    dual_quat_from_rigid,
    procrustes_rotation,
    quat_exp,
    quat_log,
)
from ..utils import quat_mul, quat_normalize, quat_to_rotmat, rotmat_to_quat


def _conj(q):
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def _pca_frame(points):
    """points (B, W, 3) -> orientation quats (B, 4) from dominant PCA axis.
    Covariance is jittered to keep eigh gradients finite when trajectories
    are locally static (degenerate repeated eigenvalues)."""
    c = points.mean(dim=1, keepdim=True)
    cov = (points - c).transpose(-1, -2) @ (points - c) / points.shape[1]
    cov = cov + torch.eye(3, device=cov.device, dtype=cov.dtype) * 1e-4
    evals, evecs = torch.linalg.eigh(cov)
    v1 = evecs[..., -1]
    sign = torch.gather(v1, -1, v1.abs().argmax(dim=-1, keepdim=True))
    v1 = v1 * torch.where(sign < 0, -torch.ones_like(sign), torch.ones_like(sign))
    helper = torch.zeros_like(v1)
    helper[torch.arange(v1.shape[0]), v1.abs().argmin(dim=-1)] = 1.0
    v2 = torch.linalg.cross(helper, v1)
    v2 = v2 / v2.norm(dim=-1, keepdim=True).clamp(min=1e-10)
    v3 = torch.linalg.cross(v1, v2)
    R = torch.stack([v1, v2, v3], dim=-1)
    return rotmat_to_quat(R)


class OriGSMotion(MotionModule):
    """OriGS base: oriented anchors + dual-quaternion skinning + an
    orientation-conditioned hyper-Gaussian response (arXiv:2509.23492).

    Sparse anchors carry per-frame poses initialized along tracked points
    (GT tracks emulate the SpatialTracker prior here; static when cold).
    Anchor orientations come from PCA over a temporal window of the
    trajectory, propagated across frames by localized Procrustes alignment
    of neighboring anchor configurations (the Global Orientation Field,
    recomputed whenever anchor poses change). Gaussians are deformed by
    weighted dual-quaternion blending of relative anchor transforms
    (Eqs. 14-15). An orientation-aware hyper-Gaussian state per Gaussian
    (mean + Cholesky covariance over xi = (dp, dS, dR, t, O)) refines the
    deformation via closed-form conditional slicing at the query (t', O')
    (Eqs. 6-13) — a learned linear response with no neural network pass.
    Opacity gating (Eq. 14) is omitted: the harness keeps opacity static.
    """

    rot_composition = "multiplicative"
    has_per_gaussian_state = True

    def __init__(
        self,
        n_gaussians,
        n_frames=48,
        n_anchors=256,
        knn_k=4,
        pca_window=5,
        pca_neighbors=6,
        radius_init=0.35,
        hyper_state=True,
        lr=1.6e-3,
    ):
        super().__init__()
        self.n_gaussians = n_gaussians
        self.n_frames = n_frames
        self.n_anchors = n_anchors
        self.knn_k = knn_k
        self.pca_window = pca_window
        self.pca_neighbors = pca_neighbors
        self.hyper_state_enabled = hyper_state
        self.lr = lr

        self.anchor_pos = nn.Parameter(torch.zeros(n_frames, n_anchors, 3))
        self.anchor_quats = nn.Parameter(torch.zeros(n_frames, n_anchors, 4))
        with torch.no_grad():
            self.anchor_quats[..., 0] = 1.0
        # learnable Global Orientation Field, initialized from the
        # PCA + localized-Procrustes prior (see refresh_orientation_field)
        self.anchor_orient = nn.Parameter(torch.zeros(n_frames, n_anchors, 4))
        with torch.no_grad():
            self.anchor_orient[..., 0] = 1.0
        self.anchor_radius_raw = nn.Parameter(
            torch.full((n_anchors,), float(math.log(math.expm1(radius_init))))
        )

        self.register_buffer("knn_idx", torch.zeros(n_gaussians, knn_k, dtype=torch.long))
        self.register_buffer("anchor_knn_idx", torch.zeros(n_anchors, pca_neighbors, dtype=torch.long))
        self._knn_ready = False
        self._knn_dirty = True

        state_dim = 13  # dp(3), dS(3), dR-rv(3) | t(1), O-residual(3)
        self.state_dim = state_dim
        self.hyper_state_enabled = hyper_state
        if hyper_state:
            self.hyper_mean = nn.Parameter(torch.zeros(n_gaussians, state_dim))
            init_diag = (torch.eye(state_dim) * 0.1)[torch.tril(torch.ones(state_dim, state_dim)) == 1]
            self.hyper_chol_raw = nn.Parameter(init_diag.unsqueeze(0).expand(n_gaussians, -1).contiguous())
        tri = torch.tril(torch.ones(state_dim, state_dim)) == 1
        self.register_buffer("tril_mask", tri)

    def _chol(self):
        G = self.hyper_mean.shape[0]
        L = torch.zeros(G, self.state_dim, self.state_dim, device=self.hyper_mean.device)
        L[:, self.tril_mask] = self.hyper_chol_raw
        return L

    def init_from_tracks(self, pos_frames):
        """pos_frames (Na, T, 3): anchor trajectories from observed tracks
        (oracle-prior emulation of OriGS's SpatialTracker input)."""
        with torch.no_grad():
            self.anchor_pos.copy_(pos_frames.permute(1, 0, 2))
        self.refresh_orientation_field()

    def init_from_cloud(self, xyz, quat, log_s):
        gen = torch.Generator().manual_seed(0)
        sel = torch.randperm(xyz.shape[0], generator=gen)[: self.n_anchors].to(xyz.device)
        static = xyz[sel].unsqueeze(0).expand(self.n_frames, -1, -1)
        with torch.no_grad():
            self.anchor_pos.copy_(static)
        self.refresh_orientation_field()

    @torch.no_grad()
    def refresh_orientation_field(self):
        """Re-derive the learnable orientation field from current anchor
        trajectories via the PCA + localized-Procrustes prior."""
        self.anchor_orient.copy_(self._orientation_field())

    def _orientation_field(self):
        """Global Orientation Field (T, Na, 4): initial PCA orientations
        propagated per frame by localized Procrustes alignment of neighboring
        anchors. Computed detached: it is a derived conditioning signal
        (SVD/eigh gradients are undefined for degenerate configurations,
        e.g. locally static anchors), so learning flows only through the
        position path and the hyper-state."""
        with torch.no_grad():
            W = min(self.pca_window, self.n_frames)
            window = self.anchor_pos[:W].permute(1, 0, 2)
            O1 = _pca_frame(window)
            O1_mat = quat_to_rotmat(O1)

            nb = self.anchor_knn_idx
            f_idx = torch.arange(self.n_frames, device=nb.device).view(-1, 1, 1)
            src = self.anchor_pos[0][nb].unsqueeze(0)
            dst = self.anchor_pos[f_idx, nb.unsqueeze(0).expand(self.n_frames, -1, -1)]
            c_src = src.mean(dim=2, keepdim=True)
            c_dst = dst.mean(dim=2, keepdim=True)
            R = procrustes_rotation(src - c_src, dst - c_dst)
            Ot_mat = R @ O1_mat
            Oq = rotmat_to_quat(Ot_mat)
            # temporal coherence: flip frames antipodal to the previous one
            # (quaternions double-cover SO(3))
            flipped = [Oq[0]]
            for f in range(1, self.n_frames):
                dsign = (flipped[-1] * Oq[f]).sum(dim=-1, keepdim=True)
                flipped.append(Oq[f] * torch.where(dsign < 0, -torch.ones_like(dsign), torch.ones_like(dsign)))
            return torch.stack(flipped)

    def forward(self, xyz, t, idx=None):
        dev = xyz.device
        M = xyz.shape[0]
        if not self._knn_ready or self.knn_idx.shape[0] != self.n_gaussians:
            self._ensure_knn(xyz, M)
        rows = idx if idx is not None else torch.arange(M, device=dev)
        tn = t.reshape(-1).to(dev).float()

        nn_idx = self.knn_idx[rows]
        k0 = torch.floor(tn.clamp(0, 1) * (self.n_frames - 1)).long().clamp(0, self.n_frames - 1)
        w = (tn.clamp(0, 1) * (self.n_frames - 1) - k0.float()).view(-1, 1, 1)
        k1 = (k0 + 1).clamp(max=self.n_frames - 1)

        # gather per-(row, anchor) quantities directly from frame tensors
        pos_k0 = self.anchor_pos[k0.unsqueeze(-1), nn_idx]
        pos_k1 = self.anchor_pos[k1.unsqueeze(-1), nn_idx]
        pos_t = pos_k0 * (1 - w) + pos_k1 * w
        pos_0 = self.anchor_pos[0][nn_idx]

        ori_q = quat_normalize(
            self.anchor_orient[k0.unsqueeze(-1), nn_idx] * (1 - w)
            + self.anchor_orient[k1.unsqueeze(-1), nn_idx] * w
        )
        O1 = self.anchor_orient[0][nn_idx]

        # relative anchor transforms Delta Q^{1->t}
        R_rel = quat_to_rotmat(ori_q) @ quat_to_rotmat(O1).transpose(-1, -2)
        q_rel = rotmat_to_quat(R_rel)
        tau_rel = pos_t - (R_rel @ pos_0.unsqueeze(-1)).squeeze(-1)

        d = (xyz.unsqueeze(1) - pos_0).norm(dim=-1)
        sig = (torch.nn.functional.softplus(self.anchor_radius_raw) + 1e-5)[nn_idx]
        w_sk = torch.exp(-(d ** 2) / (2 * sig ** 2))
        w_sk = w_sk / w_sk.sum(dim=-1, keepdim=True).clamp(min=1e-10)

        qd = dual_quat_from_rigid(q_rel, tau_rel)[1]
        qr_b, qd_b, t_b = dual_quat_blend(w_sk, q_rel, qd)
        R_b = quat_to_rotmat(qr_b)
        dx = torch.einsum("mij,mj->mi", R_b, xyz) + t_b - xyz
        dq = qr_b
        ds = torch.zeros_like(dx)

        if self.hyper_state_enabled:
            O_g = quat_normalize((w_sk.unsqueeze(-1) * ori_q).sum(dim=1))
            mu = self.hyper_mean[rows]
            L = self._chol()[rows]
            Ly = L[..., 9:, 9:]
            Lxy = L[..., :9, 9:]
            eye4 = torch.eye(4, device=dev, dtype=L.dtype)
            Sigma_yy_inv = torch.linalg.inv(Ly @ Ly.transpose(-1, -2) + 1e-5 * eye4)
            gain = Lxy @ Sigma_yy_inv

            mu_t = mu[..., 9]
            mu_O_rv = mu[..., 10:]
            y_t = tn - mu_t
            y_O = quat_log(quat_mul(O_g, _conj(quat_exp(mu_O_rv))))
            y = torch.cat([y_t.unsqueeze(-1), y_O], dim=-1)
            cond = (gain @ y.unsqueeze(-1)).squeeze(-1)

            dx = dx + cond[..., 0:3]
            ds = cond[..., 3:6]
            dq = quat_mul(dq, quat_exp(cond[..., 6:9]))

        return dx, dq, ds

    def _ensure_knn(self, xyz, m_rows):
        with torch.no_grad():
            anchors_canonical = self.anchor_pos[0].detach()
            self.knn_idx = chunked_knn(xyz[:m_rows].detach(), anchors_canonical, self.knn_k)
            self.anchor_knn_idx = chunked_knn(
                anchors_canonical, anchors_canonical, self.pca_neighbors + 1
            )[:, 1:]
        self._knn_ready = True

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
        if self.hyper_state_enabled:
            self.hyper_mean = nn.Parameter(
                torch.cat([self.hyper_mean.data, torch.zeros(n, self.state_dim, device=dev)], dim=0)
            )
            base = (torch.eye(self.state_dim) * 0.1)[self.tril_mask]
            self.hyper_chol_raw = nn.Parameter(
                torch.cat([self.hyper_chol_raw.data, base.unsqueeze(0).expand(n, -1).to(dev)], dim=0)
            )
        self.n_gaussians = int(self.knn_idx.shape[0])
        self._knn_dirty = True

    def prune_gaussians(self, keep_mask):
        self.knn_idx = self.knn_idx[keep_mask]
        if self.hyper_state_enabled:
            self.hyper_mean = nn.Parameter(self.hyper_mean.data[keep_mask])
            self.hyper_chol_raw = nn.Parameter(self.hyper_chol_raw.data[keep_mask])
