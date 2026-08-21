import math

import torch
import torch.nn as nn

from .base import MotionModule


def positional_encoding(p, n_levels):
    """gamma(p) = (sin(2^k pi p), cos(2^k pi p))_{k=0}^{L-1} (DeformableGS Eq. 5)."""
    freqs = 2.0 ** torch.arange(n_levels, device=p.device, dtype=p.dtype) * math.pi
    ang = p.unsqueeze(-1) * freqs
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).flatten(start_dim=1)


class MLPDeform(MotionModule):
    """Deformable 3D Gaussians deformation field (Yang et al., CVPR 2024,
    Sec. 3.2 / App. B.1).

    delta_x, delta_r, delta_s = MLP_8x256( concat(gamma_L10(sg(x)), gamma_Lt(t)) ),
    ReLU activations, input re-concatenated at the fourth layer, three linear
    heads without activation; residual update on canonical Gaussians.
    Includes Annealing Smooth Training: decaying N(0,1) noise added to the
    encoded time (Eq. 6), beta = 0.1, tau = 20000 iterations.
    """

    def __init__(
        self,
        n_gaussians=None,
        pe_xyz=10,
        pe_t=6,
        width=256,
        depth=8,
        ast=True,
        ast_beta=0.1,
        ast_tau=20000,
        n_frames=48,
        lr=8e-4,
    ):
        super().__init__()
        self.pe_xyz = pe_xyz
        self.pe_t = pe_t
        self.ast = ast
        self.ast_beta = ast_beta
        self.ast_tau = ast_tau
        self.n_frames = n_frames
        self.lr = lr
        self._ast_scale = 0.0

        in_dim = 2 * pe_xyz * 3 + 2 * pe_t
        layers = [nn.Linear(in_dim, width)]
        for layer_i in range(1, depth):
            layers.append(nn.Linear(width + (in_dim if layer_i == 4 else 0), width))
        self.layers = nn.ModuleList(layers)
        self.act = nn.ReLU(inplace=True)
        self.head_dx = nn.Linear(width, 3)
        self.head_dq = nn.Linear(width, 4)
        self.head_ds = nn.Linear(width, 3)
        for head in (self.head_dx, self.head_dq, self.head_ds):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def set_step(self, step, total_steps):
        if not self.ast:
            self._ast_scale = 0.0
            return
        dt_mean = 1.0 / max(self.n_frames - 1, 1)
        self._ast_scale = self.ast_beta * dt_mean * max(0.0, 1.0 - step / self.ast_tau)

    def forward(self, xyz, t, idx=None):
        t = t.reshape(-1).to(xyz.device).float().expand(xyz.shape[0])
        gx = positional_encoding(xyz.detach(), self.pe_xyz)
        gt = positional_encoding(t, self.pe_t)
        if self._ast_scale > 0 and self.training:
            gt = gt + torch.randn_like(gt) * self._ast_scale
        h = torch.cat([gx, gt], dim=-1)
        inp = h
        for i, layer in enumerate(self.layers):
            if i == 4:
                h = torch.cat([h, inp], dim=-1)
            h = self.act(layer(h))
        return self.head_dx(h), self.head_dq(h), self.head_ds(h)

    def param_groups(self, lr_overrides=None):
        lr = (lr_overrides or {}).get("motion", self.lr)
        return [{"params": list(self.parameters()), "lr": lr}]
