import torch
import torch.nn as nn


class MotionModule(nn.Module):
    """Common interface for deformation parameterizations.

    Modules predict residual deltas (dx, dlog_s) plus a rotation update dq
    for a canonical set of Gaussians at continuous time t in [0, 1].
    Rotation composition is controlled by ``rot_composition``:

    - "additive": q' = normalize(q + dq)  (4DGS Eq. 8 / DeformableGS Eq. 4 /
      SplineGS Suppl. Eq. 21 convention)
    - "multiplicative": q' = normalize(dq (*) q)  (SC-GS Eq. 7 LBS,
      AD-GS cumulative quaternion splines, OriGS dual-quaternion blending)

    Per-Gaussian module state is kept aligned with the canonical Gaussian
    cloud; the cloud notifies the module on densification via
    add_gaussians / prune_gaussians.
    """

    has_per_gaussian_state: bool = False
    rot_composition: str = "additive"

    def forward(self, xyz, t, idx=None):
        """xyz: (M, 3) canonical means; t: (M,) broadcast times in [0, 1];
        idx: (M,) optional row -> per-Gaussian-state mapping (modules with
        per-Gaussian parameters need it when evaluating subsets).
        Returns (dx: (M, 3), dq: (M, 4), dlog_s: (M, 3))."""
        raise NotImplementedError

    def set_step(self, step, total_steps):
        pass

    def aux_losses(self):
        return {}

    def add_gaussians(self, new_xyz, new_quat, new_log_s):
        pass

    def prune_gaussians(self, keep_mask):
        pass

    @torch.no_grad()
    def post_step(self, xyz, **kw):
        pass

    def param_groups(self, lr_overrides=None):
        return [{"params": list(self.parameters())}]
