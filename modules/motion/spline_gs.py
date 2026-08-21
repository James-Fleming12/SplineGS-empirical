import torch
import torch.nn as nn

from .base import MotionModule


def hermite_coeffs(ts, nc_min1):
    """Segment index and cubic Hermite basis values (paper Eq. 4).
    ts: arbitrary shape time scaled to knot space; nc_min1 = Nc - 1
    (scalar or broadcastable-to-ts tensor)."""
    i = torch.clamp(torch.floor(ts), min=0)
    if torch.is_tensor(nc_min1):
        i = torch.minimum(i, (nc_min1 - 1).to(i.dtype))
    else:
        i = torch.clamp(i, max=nc_min1 - 1)
    tr = ts - i
    tr2 = tr * tr
    tr3 = tr2 * tr
    h00 = 2 * tr3 - 3 * tr2 + 1
    h10 = tr3 - 2 * tr2 + tr
    h01 = -2 * tr3 + 3 * tr2
    h11 = tr3 - tr2
    return i.long(), h00, h10, h01, h11


def hermite_tangents(P):
    """Central-difference tangents m_k = (p_{k+1} - p_{k-1}) / 2 (Sec. 4.2).

    Endpoint tangents are unspecified in the paper; one-sided differences
    keep the curve linear in the control points (required for exact LS
    refits in MACP)."""
    M = torch.empty_like(P)
    Nc = P.shape[1]
    if Nc == 2:
        d = P[:, 1:2] - P[:, 0:1]
        return torch.cat([d, d], dim=1)
    M[:, 1:-1] = 0.5 * (P[:, 2:] - P[:, :-2])
    M[:, 0] = P[:, 1] - P[:, 0]
    M[:, -1] = P[:, -1] - P[:, -2]
    return M


def eval_spline(P, tn, nc_active=None):
    """Evaluate S(tn, P) per Gaussian. P: (G, Nc_pad, 3), tn: (M,),
    nc_active: (G,) per-Gaussian control-point counts (ragged MACP state).
    Every Gaussian is evaluated at every time. Returns (G, M, 3)."""
    G, Nc_pad, _ = P.shape
    if nc_active is None:
        nc_active = torch.full((G,), Nc_pad, device=P.device, dtype=torch.long)
    ts = tn.clamp(0, 1).view(1, -1) * (nc_active - 1).float().view(G, 1)
    i, h00, h10, h01, h11 = hermite_coeffs(ts, (nc_active - 1).clamp(min=1).view(-1, 1))
    M = hermite_tangents(P)

    idx = i.unsqueeze(-1).expand(G, i.shape[1], 3)
    p0 = torch.gather(P, 1, idx)
    p1 = torch.gather(P, 1, (i + 1).clamp(max=Nc_pad - 1).unsqueeze(-1).expand_as(idx))
    m0 = torch.gather(M, 1, idx)
    m1 = torch.gather(M, 1, (i + 1).clamp(max=Nc_pad - 1).unsqueeze(-1).expand_as(idx))

    return (
        h00.unsqueeze(-1) * p0
        + h10.unsqueeze(-1) * m0
        + h01.unsqueeze(-1) * p1
        + h11.unsqueeze(-1) * m1
    )


def eval_spline_rows(P, tn, nc_active=None):
    """Row-wise variant: Gaussian g evaluated only at tn[g]. Returns (G, 3)."""
    G, Nc_pad, _ = P.shape
    if nc_active is None:
        nc_active = torch.full((G,), Nc_pad, device=P.device, dtype=torch.long)
    ts = tn.reshape(-1).clamp(0, 1) * (nc_active - 1).float()
    i, h00, h10, h01, h11 = hermite_coeffs(ts, (nc_active - 1).clamp(min=1))
    M = hermite_tangents(P)
    rows = torch.arange(G, device=P.device)
    p0 = P[rows, i]
    p1 = P[rows, (i + 1).clamp(max=Nc_pad - 1)]
    m0 = M[rows, i]
    m1 = M[rows, (i + 1).clamp(max=Nc_pad - 1)]
    return (
        h00.unsqueeze(-1) * p0
        + h10.unsqueeze(-1) * m0
        + h01.unsqueeze(-1) * p1
        + h11.unsqueeze(-1) * m1
    )


def design_matrix(t_grid, nc):
    """A so that S(t, P) = A[t] @ P for any control points P (the curve is
    linear in P). Used by MACP for exact LS refits (Eq. 7). Returns (T, nc)."""
    T = t_grid.shape[0]
    device = t_grid.device
    ts = t_grid.clamp(0, 1) * (nc - 1)
    i, h00, h10, h01, h11 = hermite_coeffs(ts, nc - 1)
    k = torch.arange(nc, device=device, dtype=torch.float64).view(1, -1)
    iv = i.double().view(-1, 1)
    direct = (k == iv) * h00.double().view(-1, 1) + (k == iv + 1) * h01.double().view(-1, 1)

    mi = torch.where(
        (i > 0).view(-1, 1),
        0.5 * (k == iv + 1) - 0.5 * (k == iv - 1),
        (k == 1).double() - (k == 0).double(),
    )
    j = i + 1
    jv = j.double().view(-1, 1)
    mj = torch.where(
        (j == nc - 1).view(-1, 1),
        (k == nc - 1).double() - (k == nc - 2).double(),
        0.5 * (k == jv + 1) - 0.5 * (k == jv - 1),
    )
    return direct + h10.double().view(-1, 1) * mi + h11.double().view(-1, 1) * mj


class SplineGSMotion(MotionModule):
    """SplineGS motion-adaptive spline (Park et al., arXiv:2412.09982).

    Position: per-Gaussian cubic Hermite spline over learnable control
    points (Eqs. 3-4). Rotation: degree-n_q polynomial on quaternion
    coefficients q(t) = q0 + sum_k dq_k t^k, n_q = 1 in the paper
    (Suppl. Eq. 21). Scale: DCT-II basis with K frequencies (Suppl. Eq. 22),
    applied in log-scale space by default (see README deviations).
    MACP (Eqs. 7-8) reduces per-Gaussian Nc by exact ridge-LS refitting of
    the current curve with Nc-1 points, accepting when error < eps.
    """

    has_per_gaussian_state = True

    def __init__(
        self,
        n_gaussians,
        n_frames=48,
        n_control_points=16,
        n_rot_orders=1,
        dct_freqs=10,
        macp=True,
        macp_interval=100,
        macp_eps=1e-4,
        macp_min_points=2,
        macp_start=4000,
        macp_eval_samples=128,
        scale_space="log",
        init_noise=0.0,
        lr=1.6e-3,
    ):
        super().__init__()
        G, Nc = n_gaussians, max(int(n_control_points), 2)
        self.n_frames = n_frames
        self.Nc_pad = Nc
        self.n_rot_orders = n_rot_orders
        self.dct_freqs = dct_freqs
        self.macp_enabled = macp
        self.macp_interval = macp_interval
        self.macp_eps = macp_eps
        self.macp_min_points = macp_min_points
        self.macp_start = macp_start
        self.macp_eval_samples = macp_eval_samples
        self.scale_space = scale_space
        self.lr = lr

        self.control_points = nn.Parameter(torch.zeros(G, Nc, 3))
        self.register_buffer("nc_active", torch.full((G,), Nc, dtype=torch.long))
        self.rot_offsets = nn.Parameter(torch.zeros(G, n_rot_orders, 4))
        self.dct_coeffs = nn.Parameter(torch.zeros(G, dct_freqs, 3))
        if init_noise > 0:
            with torch.no_grad():
                self.control_points.add_(torch.randn_like(self.control_points) * init_noise)

    def init_from_cloud(self, xyz, quat, log_s):
        """Cold start: constant curve at the canonical position (no motion)."""
        with torch.no_grad():
            self.control_points.copy_(xyz.unsqueeze(1).expand_as(self.control_points))

    @torch.no_grad()
    def init_from_tracks(self, times, deltas):
        """Paper Eq. 6: min_P sum_t || W_t - S(t, P) ||^2 solved in closed
        form (the curve is linear in P). In the paper W_t are CoTracker 2D
        tracks lifted by UniDepth depth; here they are supplied directly
        per Gaussian. times (T,), deltas (G, T, 3)."""
        dev = self.control_points.device
        times = times.to(dev)
        deltas = deltas.to(dev)
        G = deltas.shape[0]
        A = design_matrix(times, self.Nc_pad)
        AtA = A.T @ A + 1e-8 * torch.eye(self.Nc_pad, device=dev, dtype=torch.float64)
        AtY = torch.einsum("tk,gtd->gkd", A, deltas.double())
        P = torch.linalg.solve(AtA.expand(G, -1, -1), AtY).to(self.control_points.dtype)
        self.control_points.copy_(P)

    def spline_pos(self, tn):
        return eval_spline(self.control_points, tn, self.nc_active)

    def rot_delta(self, tn):
        pw = tn.clamp(0, 1).view(-1, 1) ** torch.arange(
            1, self.n_rot_orders + 1, device=tn.device, dtype=tn.dtype
        ).view(1, -1)
        return torch.einsum("gqf,mq->gmf", self.rot_offsets, pw)

    def scale_delta(self, tn):
        tf = tn.clamp(0, 1) * (self.n_frames - 1)
        k = torch.arange(1, self.dct_freqs + 1, device=tn.device, dtype=tn.dtype)
        arg = torch.pi * (2 * tf.view(-1, 1) + 1) * k.view(1, -1) / (2 * self.n_frames)
        basis = (2.0 / self.n_frames) ** 0.5 * torch.cos(arg)
        return torch.einsum("gkf,mk->gmf", self.dct_coeffs, basis)

    def forward(self, xyz, t, idx=None):
        """Paper-exact absolute-position splines: mu(t) = S(t, P) (Eq. 3-4).
        The harness composes canonical + delta, so the module returns
        dx(t) = S(t, P) - S(0, P); with the paper's track-based init
        (Eq. 6) S already represents the trajectory. Rotation offsets are
        degree-n_q polynomials on quaternion coefficients (Suppl. Eq. 21)
        and scale deltas use the DCT-II basis (Suppl. Eq. 22)."""
        tn = t.reshape(-1).to(xyz.device).float()
        z = torch.zeros_like(tn)
        if idx is None:
            P, nc, off, zeta = self.control_points, self.nc_active, self.rot_offsets, self.dct_coeffs
        else:
            P = self.control_points[idx]
            nc = self.nc_active[idx]
            off = self.rot_offsets[idx]
            zeta = self.dct_coeffs[idx]
        dx = eval_spline_rows(P, tn, nc) - eval_spline_rows(P, z, nc)

        pw = tn.clamp(0, 1).view(-1, 1) ** torch.arange(
            1, self.n_rot_orders + 1, device=tn.device, dtype=tn.dtype
        ).view(1, -1)
        dq = (off * pw.view(-1, self.n_rot_orders, 1)).sum(dim=1)
        tf = tn.clamp(0, 1) * (self.n_frames - 1)
        k = torch.arange(1, self.dct_freqs + 1, device=tn.device, dtype=tn.dtype)
        arg = torch.pi * (2 * tf.view(-1, 1) + 1) * k.view(1, -1) / (2 * self.n_frames)
        basis = (2.0 / self.n_frames) ** 0.5 * torch.cos(arg)
        ds = (zeta * basis.unsqueeze(-1)).sum(dim=1)
        return dx, dq, ds

    @torch.no_grad()
    def post_step(self, xyz=None, step=None, **kw):
        """MACP (Eqs. 7-8): per-Gaussian attempt to reduce Nc -> Nc-1 by
        ridge-LS refit of the current curve on a dense time grid."""
        if not self.macp_enabled or step is None or step < self.macp_start or step % self.macp_interval != 0:
            return {}
        info = {}
        grid = torch.linspace(0, 1, self.macp_eval_samples, device=self.control_points.device)
        # One reduction per Gaussian per event (paper cadence): iterate over
        # the size-group snapshot from entry, not live counts.
        for nc in torch.unique(self.nc_active).flip(0).tolist():
            if nc <= self.macp_min_points:
                continue
            group = (self.nc_active == nc).nonzero(as_tuple=True)[0]
            if group.numel() == 0:
                continue
            Y = eval_spline(self.control_points[group], grid).double()
            A_red = design_matrix(grid, nc - 1)
            AtA = A_red.T @ A_red + 1e-8 * torch.eye(nc - 1, device=A_red.device, dtype=torch.float64)
            AtY = torch.einsum("tk,gtd->gkd", A_red, Y)
            P_red = torch.linalg.solve(AtA.expand(group.numel(), -1, -1), AtY)
            recon = torch.einsum("tk,gkd->gtd", A_red, P_red)
            err = ((recon - Y) ** 2).mean(dim=(1, 2))
            accept = err < self.macp_eps
            n_acc = int(accept.sum())
            if n_acc == 0:
                continue
            sel = group[accept]
            self.control_points.data[sel, : nc - 1] = P_red[accept].to(self.control_points.dtype)
            self.nc_active[sel] = nc - 1
            info.setdefault("macp_reduced", 0)
            info["macp_reduced"] += n_acc
        if info:
            info["macp_nc_mean"] = float(self.nc_active.float().mean())
        return info

    def add_gaussians(self, new_xyz, new_quat, new_log_s):
        n = new_xyz.shape[0]
        dev = self.control_points.device
        P_new = new_xyz.to(dev).unsqueeze(1).expand(n, self.Nc_pad, 3).clone()
        self.control_points = nn.Parameter(torch.cat([self.control_points.data, P_new], dim=0))
        self.nc_active = torch.cat([self.nc_active, torch.full((n,), self.Nc_pad, dtype=torch.long, device=dev)])
        self.rot_offsets = nn.Parameter(
            torch.cat([self.rot_offsets.data, torch.zeros(n, self.n_rot_orders, 4, device=dev)], dim=0)
        )
        self.dct_coeffs = nn.Parameter(
            torch.cat([self.dct_coeffs.data, torch.zeros(n, self.dct_freqs, 3, device=dev)], dim=0)
        )

    def prune_gaussians(self, keep_mask):
        self.control_points = nn.Parameter(self.control_points.data[keep_mask])
        self.nc_active = self.nc_active[keep_mask]
        self.rot_offsets = nn.Parameter(self.rot_offsets.data[keep_mask])
        self.dct_coeffs = nn.Parameter(self.dct_coeffs.data[keep_mask])

    def param_groups(self, lr_overrides=None):
        lr = (lr_overrides or {}).get("motion", self.lr)
        return [{"params": list(self.parameters()), "lr": lr}]
