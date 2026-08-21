import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import MotionModule

PLANE_PAIRS = ("xy", "xz", "yz", "xt", "yt", "zt")


class HexPlaneDeform(MotionModule):
    """4DGS spatial-temporal structure encoder + multi-head decoder
    (Wu et al., CVPR 2024, Sec. 4.2).

    Six plane pairs (xy, xz, yz, xt, yt, zt) at multiple resolutions
    (base res 64, upsampled by 2/4 per paper App. A.1; D-NeRF variant uses
    a single x2 level). Bilinear features from all planes are concatenated
    and merged by a tiny MLP phi_d, followed by three heads phi_x / phi_r /
    phi_s predicting additive deltas (Eq. 7-8). Head weights are zero-init
    so deltas start at zero after warm-up.
    """

    def __init__(
        self,
        n_gaussians=None,
        base_res=64,
        upsample_rates=(1, 2),
        feat_dim=32,
        hidden_dim=128,
        aabb=(-1.6, 1.6),
        tv_weight=1e-2,
        lr_planes=1.6e-3,
        lr_decoder=1.6e-4,
    ):
        super().__init__()
        self.aabb = torch.tensor(aabb, dtype=torch.float32)
        self.tv_weight = tv_weight
        self.lr_planes = lr_planes
        self.lr_decoder = lr_decoder

        grids = {}
        for pair in PLANE_PAIRS:
            for li, rate in enumerate(upsample_rates):
                res_a = int(base_res * rate)
                res_b = int(base_res * rate)
                grids[f"{pair}_{li}"] = nn.Parameter(torch.randn(1, feat_dim, res_a, res_b) * 0.01)
        self.grids = nn.ParameterDict(grids)
        self.upsample_rates = tuple(upsample_rates)

        in_dim = len(PLANE_PAIRS) * len(upsample_rates) * feat_dim
        self.phi_d = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(inplace=True))
        self.head_dx = nn.Linear(hidden_dim, 3)
        self.head_dq = nn.Linear(hidden_dim, 4)
        self.head_ds = nn.Linear(hidden_dim, 3)
        for head in (self.head_dx, self.head_dq, self.head_ds):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def to_device_hook(self):
        self.aabb = self.aabb.to(next(self.parameters()).device)

    def _normalize(self, xyz, t):
        lo, hi = self.aabb[0], self.aabb[1]
        x = (xyz - lo) / (hi - lo) * 2 - 1
        t = t * 2 - 1
        return x, t

    def _query_plane(self, grid, ca, cb):
        feat = F.grid_sample(
            grid, torch.stack([cb, ca], dim=-1).view(1, -1, 1, 2), mode="bilinear", align_corners=True
        )
        return feat.view(feat.shape[1], -1).T

    def forward(self, xyz, t, idx=None):
        dev = xyz.device
        if self.aabb.device != dev:
            self.aabb = self.aabb.to(dev)
        t = t.reshape(-1).to(dev).float().expand(xyz.shape[0])
        xn, tn = self._normalize(xyz, t)
        coords = {"x": xn[:, 0], "y": xn[:, 1], "z": xn[:, 2], "t": tn}
        feats = []
        for pair in PLANE_PAIRS:
            a, b = pair[0], pair[1]
            for li in range(len(self.upsample_rates)):
                feats.append(self._query_plane(self.grids[f"{pair}_{li}"], coords[a], coords[b]))
        f = self.phi_d(torch.cat(feats, dim=-1))
        return self.head_dx(f), self.head_dq(f), self.head_ds(f)

    def aux_losses(self):
        tv = 0.0
        for grid in self.grids.values():
            g = grid.squeeze(0)
            dh = (g[:, 1:, :] - g[:, :-1, :]).pow(2).mean()
            dw = (g[:, :, 1:] - g[:, :, :-1]).pow(2).mean()
            tv = tv + dh + dw
        return {"tv": self.tv_weight * tv}

    def param_groups(self, lr_overrides=None):
        ov = lr_overrides or {}
        return [
            {"params": list(self.grids.values()), "lr": ov.get("planes", self.lr_planes)},
            {
                "params": list(self.phi_d.parameters()) + list(self.head_dx.parameters())
                + list(self.head_dq.parameters()) + list(self.head_ds.parameters()),
                "lr": ov.get("decoder", self.lr_decoder),
            },
        ]
