import torch
import torch.nn as nn

from .base import MotionModule
from .proxy_utils import chunked_knn, procrustes_rotation
from .spline_gs import design_matrix, eval_spline_rows
from ..utils import quat_to_rotmat, rotmat_to_quat


def _identity_quat_like(ref):
    q = torch.zeros(*ref.shape[:-1], 4, device=ref.device, dtype=ref.dtype)
    q[..., 0] = 1.0
    return q


class WebSplineMotion(MotionModule):
    """WebSpline Structure-Informed Spline (Park et al., arXiv:2606.02096).

    Each dynamic Gaussian's trajectory is a cubic Hermite spline (Eqs. 4-5,
    identical basis to SplineGS) whose control points are initialized by
    least-squares fitting to the trajectory of an associated Structural
    Proxy Graph (SPG) node (Eq. 3). The SPG (M nodes, one per initial
    dynamic Gaussian) is refined first in the SPGF stage under
    orientation-similarity-weighted temporal rigidity (OTR, Eqs. 7-9) plus
    velocity/acceleration smoothness (Eqs. 18-21); the SIS splines are then
    optimized in the SISO stage under spatial (Ksp = 8, Eq. 11) and
    structural (SPG-connectivity, Eq. 12) spline-temporal-rigidity losses
    (STR, Eqs. 13-14) with alpha = beta = 0.1, tau = 1.

    As in the paper, motion is modeled only for POSITION: the module emits
    identity rotation updates and zero scale deltas. Node orientations
    (local Procrustes accumulation, App. D.1) are used exclusively inside
    the OTR loss. At inference the SPG is dropped: only spline evaluation
    remains.
    """

    rot_composition = "multiplicative"
    has_per_gaussian_state = True

    def __init__(
        self,
        n_gaussians,
        n_frames=48,
        n_control_points=48,
        spgf_iters=2000,
        node_neighbors=16,
        sp_neighbors=8,
        tau=1,
        alpha=0.1,
        beta=0.1,
        str_lambda=1.0,
        lr=1.6e-3,
    ):
        super().__init__()
        self.n_frames = n_frames
        self.Nc = max(int(n_control_points), 2)
        self.spgf_iters = spgf_iters
        self.node_neighbors = node_neighbors
        self.sp_neighbors = sp_neighbors
        self.tau = tau
        self.alpha = alpha
        self.beta = beta
        self.str_lambda = str_lambda
        self.lr = lr
        self._phase = "spgf"

        # SPG: M nodes (one per initial dynamic Gaussian, Sec. 3.2); M is
        # fixed after construction (densified Gaussians share nodes)
        self.M = n_gaussians
        self.node_pos = nn.Parameter(torch.zeros(self.M, n_frames, 3))
        # SIS control points, LS-initialized from node trajectories (Eq. 3)
        self.control_points = nn.Parameter(torch.zeros(n_gaussians, self.Nc, 3))
        self.register_buffer("node_assign", torch.arange(self.M, dtype=torch.long))

        self.register_buffer(
            "node_knn_idx", torch.zeros(self.M, node_neighbors, dtype=torch.long)
        )
        self.register_buffer("sp_knn_idx", torch.zeros(n_gaussians, sp_neighbors, dtype=torch.long))
        self._topo_ready = False
        self._topo_dirty = True
        self._ori = None
        self._ori_version = -1

    def init_from_cloud(self, xyz, quat, log_s):
        with torch.no_grad():
            self.node_pos.copy_(xyz.unsqueeze(1).expand(-1, self.n_frames, 3))
            self.control_points.copy_(xyz.unsqueeze(1).expand(-1, self.Nc, 3))

    def init_from_tracks(self, times, deltas):
        """Paper Eq. 3: LS-fit each Gaussian's spline control points to its
        node trajectory (node_pos + observed displacement deltas)."""
        dev = self.node_pos.device
        times = times.to(dev)
        deltas = deltas.to(dev)
        G = deltas.shape[0]
        target = self.node_pos.detach() + deltas
        A = design_matrix(times, self.Nc)
        AtA = A.T @ A + 1e-8 * torch.eye(self.Nc, device=dev, dtype=torch.float64)
        AtY = torch.einsum("tk,gtd->gkd", A, target.double())
        P = torch.linalg.solve(AtA.expand(G, -1, -1), AtY).to(self.control_points.dtype)
        with torch.no_grad():
            self.control_points.copy_(P)

    def phase(self, step):
        return "spgf" if step is not None and step <= self.spgf_iters else "siso"

    def _ensure_topology(self):
        dev = self.node_pos.device
        with torch.no_grad():
            node_base = self.node_pos[:, 0].detach()
            self.node_knn_idx = chunked_knn(node_base, node_base, self.node_neighbors + 1)[:, 1:]
            cp0 = self.control_points.detach()[:, 0]
            self.sp_knn_idx = chunked_knn(cp0, cp0, self.sp_neighbors + 1)[:, 1:]
        self._topo_ready = True
        self._topo_dirty = False

    @torch.no_grad()
    def _node_orientations(self):
        """App. D.1: local Procrustes accumulation, detached (used only for
        OTR weighting/offsets)."""
        if self._ori is not None and self._ori_version == self.node_pos._version:
            return self._ori
        M, T = self.node_pos.shape[:2]
        nb = self.node_knn_idx
        q = self.node_pos
        offsets = q.unsqueeze(2) - q[nb].permute(0, 2, 1, 3)  # (M,T,K,3): i rel to neighbor j
        centered = offsets - offsets.mean(dim=2, keepdim=True)
        R = procrustes_rotation(
            centered[:, :-1].reshape(M * (T - 1), self.node_neighbors, 3),
            centered[:, 1:].reshape(M * (T - 1), self.node_neighbors, 3),
        ).reshape(M, T - 1, 3, 3)
        O = torch.eye(3, device=self.node_pos.device).expand(M, T, 3, 3).clone()
        for t in range(1, T):
            O[:, t] = R[:, t - 1] @ O[:, t - 1]
        self._ori = rotmat_to_quat(O)
        self._ori_version = self.node_pos._version
        return self._ori

    def _otr_loss(self):
        """Eqs. 7-9: orientation-similarity-weighted temporal rigidity."""
        M, T = self.node_pos.shape[:2]
        Om = quat_to_rotmat(self._node_orientations())  # (M,T,3,3)
        nb = self.node_knn_idx

        Om0_nb = Om[:, 0][nb]  # (M,K,3,3)
        sim = (Om0_nb * Om[:, 0].unsqueeze(1)).sum(dim=(-1, -2))
        w = torch.softmax((sim - 1.0) / 2.0, dim=-1)  # (M,K)

        q = self.node_pos  # (M,T,3)
        q_nb = q[nb].permute(0, 2, 1, 3)  # (M,T,K,3)
        Om_nb = Om[nb].permute(0, 2, 1, 3, 4)  # (M,T,K,3,3)
        diff = q.unsqueeze(2) - q_nb
        l = torch.einsum("mtkab,mtkb->mtka", Om_nb, diff)
        d = l.norm(dim=-1)
        lotr = (
            w.unsqueeze(1)
            * ((l[:, 1:] - l[:, :-1]).pow(2).sum(dim=-1) + (d[:, 1:] - d[:, :-1]).abs())
        ).mean()
        return lotr

    def _smoothness_loss(self):
        """Eqs. 18-21: position + orientation velocity/acceleration."""
        M, T = self.node_pos.shape[:2]
        q = self.node_pos
        lvel = ((q[:, 1:] - q[:, :-1]) ** 2).sum(dim=-1).mean()
        lacc = ((q[:, 2:] - 2 * q[:, 1:-1] + q[:, :-2]) ** 2).sum(dim=-1).mean()

        Om = quat_to_rotmat(self._node_orientations())
        dO = torch.einsum("mtij,mtjk->mtik", Om[:, 1:].transpose(-1, -2), Om[:, :-1])
        tr = dO[..., 0, 0] + dO[..., 1, 1] + dO[..., 2, 2]
        angle = torch.arccos(((tr - 1.0) / 2.0).clamp(-1, 1))
        ovel = angle.mean()
        oacc = (angle[:, 1:] - angle[:, :-1]).abs().mean()
        return lvel + ovel, lacc + oacc

    def _str_loss(self):
        """Eqs. 11-14: spatial + structural spline temporal rigidity."""
        P = self.control_points
        tau = self.tau

        def psi(pairs):
            r = P[pairs[:, 1]] - P[pairs[:, 0]]
            rho = r.norm(dim=-1)
            dk = (r[:, :-tau] - r[:, tau:]).abs().sum(dim=-1)
            dk = dk + (rho[:, :-tau] - rho[:, tau:]).abs()
            return dk.mean()

        G = P.shape[0]
        out = 0.0
        if self.alpha > 0 and self.sp_knn_idx.shape[0] == G:
            rows = torch.arange(G, device=P.device).repeat_interleave(self.sp_neighbors)
            pairs = torch.stack([rows, self.sp_knn_idx.reshape(-1)], dim=-1)
            out = out + self.alpha * psi(pairs)
        if self.beta > 0 and self.node_assign.shape[0] == G:
            nb = self.node_knn_idx[self.node_assign]  # (G,K) neighbor nodes per gaussian
            rows = torch.arange(G, device=P.device).repeat_interleave(nb.shape[1])
            pairs = torch.stack([rows, nb.reshape(-1)], dim=-1)
            out = out + self.beta * psi(pairs)
        return self.str_lambda * out

    def forward(self, xyz, t, idx=None):
        dev = xyz.device
        M = xyz.shape[0]
        if not self._topo_ready or self._topo_dirty:
            self._ensure_topology()
        rows = idx if idx is not None else torch.arange(M, device=dev)
        tn = t.reshape(-1).to(dev).float()
        z = torch.zeros_like(tn)
        P = self.control_points[rows]
        dx = eval_spline_rows(P, tn) - eval_spline_rows(P, z)
        dq = _identity_quat_like(dx)
        return dx, dq, torch.zeros_like(dx)

    def aux_losses(self):
        if not self._topo_ready:
            return {}
        if self._phase == "spgf":
            lvel, lacc = self._smoothness_loss()
            return {"otr": self._otr_loss(), "vel": lvel, "acc": lacc}
        return {"str": self._str_loss()}

    def set_step(self, step, total_steps):
        self._phase = "spgf" if step <= self.spgf_iters else "siso"
        if step % 100 == 0:
            self._topo_dirty = True

    @torch.no_grad()
    def post_step(self, xyz=None, step=None, **kw):
        if xyz is not None and self._topo_dirty:
            self._ensure_topology()
        return {}

    def add_gaussians(self, new_xyz, new_quat, new_log_s):
        n = new_xyz.shape[0]
        dev = self.control_points.device
        self.control_points = nn.Parameter(
            torch.cat([self.control_points.data, new_xyz.to(dev).unsqueeze(1).expand(n, self.Nc, 3)], dim=0)
        )
        with torch.no_grad():
            node_base = self.node_pos[:, 0].detach()
            dist = torch.cdist(new_xyz.to(dev), node_base)
            new_assign = dist.argmin(dim=-1)
        self.node_assign = torch.cat([self.node_assign, new_assign])
        self._topo_dirty = True

    def prune_gaussians(self, keep_mask):
        self.control_points = nn.Parameter(self.control_points.data[keep_mask])
        self.node_assign = self.node_assign[keep_mask]
        self._topo_dirty = True
