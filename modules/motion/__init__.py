from .base import MotionModule
from .spline_gs import SplineGSMotion
from .hexplane_4dgs import HexPlaneDeform
from .mlp_deformable import MLPDeform

ALIASES = {
    "splinegs": "spline",
    "spline": "spline",
    "mas": "spline",
    "4dgs": "hexplane",
    "hexplane": "hexplane",
    "deformablegs": "mlp",
    "d3dgs": "mlp",
    "mlp": "mlp",
}

DEFAULTS = {
    "spline": dict(n_control_points=48, n_rot_orders=1, dct_freqs=10, macp=True,
                   macp_eps=1e-6, lr=1.6e-3),
    "hexplane": dict(base_res=64, upsample_rates=(1, 2), feat_dim=32, hidden_dim=128, tv_weight=1e-2),
    "mlp": dict(pe_xyz=10, pe_t=6, width=256, depth=8, ast=True, lr=8e-4),
}


def build_motion(method, n_gaussians, overrides=None):
    key = ALIASES[method.lower()]
    kwargs = dict(DEFAULTS[key])
    kwargs.update(overrides or {})
    if key == "spline":
        return SplineGSMotion(n_gaussians=n_gaussians, **kwargs)
    if key == "hexplane":
        return HexPlaneDeform(**kwargs)
    return MLPDeform(n_gaussians=n_gaussians, **kwargs)
