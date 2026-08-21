import math

import torch
import torch.nn as nn

from .base import MotionModule
from .proxy_utils import chunked_knn, quat_exp, quat_log, uniform_bspline_matrix
from ..utils import quat_mul, quat_normalize


def _conj(q):
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


class ADGSMotion(MotionModule):
    """AD-GS learnable B-spline motion curves (Xu et al., arXiv:2501.02002).

    Each object Gaussian carries a uniform B-spline position curve of order
    k = 6 with n+1 = frames/3 control points (Eqs. 4-6, matrix form) plus
    global trigonometric terms sum_l a_l sin(l pi t) + b_l cos(l pi t),
    L = 6 (Eq. 7). Rotation uses the Kim-Kim-Shin cumulative quaternion
    B-spline (Eq. 8):

        q(t) = q_{i-k+1} (*) prod_{j=i-k+2}^{i} exp(w_j B~_j,k(t)),
        w_j = log(q_{j-1}^{-1} (*) q_j),  B~_j,k(t) = sum_e B_e,k(t)

    applied as an absolute replacement R = q(t); re-baselined here as
    dq_rel = q(t) (*) q(0)^{-1}. Local rigidity regularization (Eq. 15,
    lambda_r = 0.5) penalizes variance of nearby Gaussians' motion
    parameters beta in {p, a, b}, with cached 8-nearest-neighbour topology
    refreshed every 10 iterations. Driving-scene-specific components
    (LiDAR init, SAM masks, visibility masks, flow/depth supervision) are
    omitted in this base implementation.
    """

    rot_composition = "multiplicative"
    has_per_gaussian_state = True

    def __init__(
        self,
        n_gaussians,
        n_frames=48,
        order=6,
        trig_levels=6,
        rigidity=True,
        rigidity_weight=0.5,
        knn_neighbors=8,
        knn_refresh=10,
        lr=1.6e-3,
    ):
        super().__init__()
        self.n_frames = n_frames
        self.k = order
        self.trig_levels = trig_levels
        self.rigidity_enabled = rigidity
        self.rigidity_weight = rigidity_weight
        self.knn_neighbors = knn_neighbors
        self.knn_refresh = knn_refresh
        self.lr = lr

        n_ctrl = max(order + 1, int(round(n_frames / 3.0)))
        self.n_ctrl = n_ctrl

        self.control_points = nn.Parameter(torch.zeros(n_gaussians, n_ctrl, 3))
        self.trig_a = nn.Parameter(torch.zeros(n_gaussians, trig_levels, 3))
        self.trig_b = nn.Parameter(torch.zeros(n_gaussians, trig_levels, 3))
        self.ctrl_quats = nn.Parameter(torch.zeros(n_gaussians, n_ctrl, 4))
        with torch.no_grad():
            self.ctrl_quats[..., 0] = 1.0
        self.register_buffer("q0", torch.zeros(n_gaussians, 4))
        self.register_buffer("M_k", uniform_bspline_matrix(order).float())

        win = torch.clamp(
            torch.arange(n_ctrl).unsqueeze(-1) - (order - 1) + torch.arange(order).unsqueeze(0),
            min=0,
            max=n_ctrl - 1,
        )
        self.register_buffer("win_idx", win)

        self.register_buffer("knn_idx", torch.zeros(n_gaussians, knn_neighbors, dtype=torch.long))
        self._knn_ready = False
        self._knn_dirty = True
        self._steps_since_knn = 0

    def init_from_cloud(self, xyz, quat, log_s):
        with torch.no_grad():
            self.control_points.copy_(xyz.unsqueeze(1).expand_as(self.control_points))
            self.ctrl_quats.copy_(quat.unsqueeze(1).expand_as(self.ctrl_quats))
            self.q0.copy_(quat)

    @torch.no_grad()
    def _segment_ids(self, tn):
        k = self.k
        s = (k - 1) + tn.reshape(-1).clamp(0, 1) * (self.n_ctrl - k)
        i = torch.floor(s).long().clamp(k - 1, self.n_ctrl - 1)
        u = (s - i.to(tn.dtype)).clamp(0, 1)
        return i, u

    def _basis_rows(self, u):
        U = torch.stack([u ** m for m in range(self.k)], dim=-1)
        return U @ self.M_k.to(u.dtype)

    def forward(self, xyz, t, idx=None):
        dev = xyz.device
        rows = idx if idx is not None else torch.arange(xyz.shape[0], device=dev)
        tn = t.reshape(-1).to(dev).float()
        z = torch.zeros_like(tn)

        i_t, u_t = self._segment_ids(tn)
        phi_t = self._basis_rows(u_t)
        i_z, u_z = self._segment_ids(z)
        phi_z = self._basis_rows(u_z)

        win_t = self.win_idx[i_t]
        win_z = self.win_idx[i_z]

        dx = self._position_delta(rows, phi_t, win_t, phi_z, win_z, tn)
        dq = self._rotation_delta(rows, phi_t, win_t, phi_z, win_z)
        ds = torch.zeros_like(dx)
        return dx, dq, ds

    def _position_delta(self, rows, phi_t, win_t, phi_z, win_z, tn):
        Pc = self.control_points[rows]
        pw_t = torch.gather(Pc, 1, win_t.unsqueeze(-1).expand(*win_t.shape, 3))
        pw_z = torch.gather(Pc, 1, win_z.unsqueeze(-1).expand(*win_z.shape, 3))
        pos_t = (phi_t.unsqueeze(-1) * pw_t).sum(dim=1)
        pos_z = (phi_z.unsqueeze(-1) * pw_z).sum(dim=1)

        lpi = math.pi * torch.arange(1, self.trig_levels + 1, device=tn.device, dtype=tn.dtype)
        ang_t = tn.view(-1, 1) * lpi
        ang_z = torch.zeros_like(ang_t)
        trig_t = (
            (self.trig_a[rows] * ang_t.sin().unsqueeze(-1)).sum(dim=1)
            + (self.trig_b[rows] * ang_t.cos().unsqueeze(-1)).sum(dim=1)
        )
        trig_z = (
            (self.trig_a[rows] * ang_z.sin().unsqueeze(-1)).sum(dim=1)
            + (self.trig_b[rows] * ang_z.cos().unsqueeze(-1)).sum(dim=1)
        )
        return (pos_t + trig_t) - (pos_z + trig_z)

    def _rotation_delta(self, rows, phi_t, win_t, phi_z, win_z):
        Qn = quat_normalize(self.ctrl_quats[rows])
        q_t = self._cumulative_quat(Qn, phi_t, win_t)
        q_z = self._cumulative_quat(Qn, phi_z, win_z)
        return quat_mul(q_t, _conj(q_z))

    def _cumulative_quat(self, Qn, phi, win):
        qw = torch.gather(Qn, 1, win.unsqueeze(-1).expand(*win.shape, 4))
        rel = quat_mul(_conj(qw[:, :-1]), qw[:, 1:])
        wv = quat_log(rel)
        cum = torch.flip(torch.cumsum(torch.flip(phi, dims=[-1]), dim=-1), dims=[-1])
        Btilde = cum[..., 1:]
        q = qw[:, 0]
        for c in range(Btilde.shape[-1]):
            q = quat_mul(q, quat_exp(wv[:, c] * Btilde[..., c : c + 1]))
        return quat_normalize(q)

    def aux_losses(self):
        if not self.rigidity_enabled or not self._knn_ready:
            return {}
        nb = self.knn_idx
        vars_sum = 0.0
        for param in (self.control_points, self.trig_a, self.trig_b):
            gathered = param[nb]
            vars_sum = vars_sum + gathered.var(dim=1).mean()
        return {"rigidity": self.rigidity_weight * vars_sum}

    def set_step(self, step, total_steps):
        if step % self.knn_refresh == 0:
            self._knn_dirty = True

    @torch.no_grad()
    def post_step(self, xyz=None, step=None, **kw):
        if xyz is not None and self._knn_dirty:
            self.knn_idx = chunked_knn(
                xyz[: xyz.shape[0]].detach(), xyz.detach(), self.knn_neighbors + 1
            )[:, 1:]
            self._knn_ready = True
            self._knn_dirty = False
        return {}

    def add_gaussians(self, new_xyz, new_quat, new_log_s):
        n = new_xyz.shape[0]
        dev = self.control_points.device
        self.control_points = nn.Parameter(
            torch.cat([self.control_points.data, new_xyz.to(dev).unsqueeze(1).expand(n, self.n_ctrl, 3)], dim=0)
        )
        self.trig_a = nn.Parameter(
            torch.cat([self.trig_a.data, torch.zeros(n, self.trig_levels, 3, device=dev)], dim=0)
        )
        self.trig_b = nn.Parameter(
            torch.cat([self.trig_b.data, torch.zeros(n, self.trig_levels, 3, device=dev)], dim=0)
        )
        q_new = new_quat.to(dev).unsqueeze(1).expand(n, self.n_ctrl, 4)
        self.ctrl_quats = nn.Parameter(torch.cat([self.ctrl_quats.data, q_new], dim=0))
        self.q0 = torch.cat([self.q0, new_quat.to(dev)], dim=0)
        self.knn_idx = torch.cat(
            [self.knn_idx, torch.zeros(n, self.knn_neighbors, dtype=torch.long, device=dev)], dim=0
        )
        self._knn_dirty = True

    def prune_gaussians(self, keep_mask):
        self.control_points = nn.Parameter(self.control_points.data[keep_mask])
        self.trig_a = nn.Parameter(self.trig_a.data[keep_mask])
        self.trig_b = nn.Parameter(self.trig_b.data[keep_mask])
        self.ctrl_quats = nn.Parameter(self.ctrl_quats.data[keep_mask])
        self.q0 = self.q0[keep_mask]
        self.knn_idx = self.knn_idx[keep_mask]
