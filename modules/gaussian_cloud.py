import torch
import torch.nn as nn

from .utils import quat_normalize


class GaussianCloud(nn.Module):
    """Canonical 3D Gaussian set shared by all three methods.

    Attributes follow 3DGS: mean xyz, wxyz quaternion, log-scale,
    logit-opacity, per-Gaussian RGB (SH omitted; matte synthetic scenes).
    """

    def __init__(self, xyz, quat, log_s, opacity_logit, rgb):
        super().__init__()
        self.xyz = nn.Parameter(xyz)
        self.quat = nn.Parameter(quat)
        self.log_s = nn.Parameter(log_s)
        self.opacity_logit = nn.Parameter(opacity_logit.reshape(-1))
        self.rgb = nn.Parameter(rgb)
        self.xyz_grad_accum = torch.zeros_like(xyz[:, 0])
        self.denom = torch.zeros_like(self.xyz_grad_accum)

    @property
    def n(self):
        return self.xyz.shape[0]

    def state(self):
        return (
            self.xyz,
            quat_normalize(self.quat),
            torch.exp(torch.clamp(self.log_s, max=5.0)),
            torch.sigmoid(self.opacity_logit),
            torch.sigmoid(self.rgb),
        )

    def start_accum(self):
        self.xyz_grad_accum.zero_()
        self.denom.zero_()

    def accum_grads(self):
        if self.xyz.grad is not None:
            self.xyz_grad_accum += self.xyz.grad.norm(dim=-1)
            self.denom += 1.0

    def add_gaussians(self, new_xyz, new_quat, new_log_s, new_op_logit, new_rgb, motion=None):
        for name, val in (
            ("xyz", new_xyz),
            ("quat", new_quat),
            ("log_s", new_log_s),
            ("opacity_logit", new_op_logit),
            ("rgb", new_rgb),
        ):
            p = getattr(self, name)
            setattr(self, name, nn.Parameter(torch.cat([p.data, val.to(p.device)], dim=0)))
        self.xyz_grad_accum = torch.cat([self.xyz_grad_accum, torch.zeros(new_xyz.shape[0], device=self.xyz.device)])
        self.denom = torch.cat([self.denom, torch.zeros(new_xyz.shape[0], device=self.xyz.device)])
        if motion is not None:
            motion.add_gaussians(new_xyz, new_quat, new_log_s)

    def prune_gaussians(self, keep_mask, motion=None):
        for name in ("xyz", "quat", "log_s", "opacity_logit", "rgb"):
            p = getattr(self, name)
            setattr(self, name, nn.Parameter(p.data[keep_mask]))
        self.xyz_grad_accum = self.xyz_grad_accum[keep_mask]
        self.denom = self.denom[keep_mask]
        if motion is not None:
            motion.prune_gaussians(keep_mask)
