from .base import MotionModule
from .spline_gs import SplineGSMotion
from .hexplane_4dgs import HexPlaneDeform
from .mlp_deformable import MLPDeform
from .sc_gs import SCGSMotion
from .ad_gs import ADGSMotion
from .ori_gs import OriGSMotion
from .webspline import WebSplineMotion

ALIASES = {
    "splinegs": "spline",
    "spline": "spline",
    "mas": "spline",
    "4dgs": "hexplane",
    "hexplane": "hexplane",
    "deformablegs": "mlp",
    "d3dgs": "mlp",
    "mlp": "mlp",
    "sc-gs": "scgs",
    "scgs": "scgs",
    "sparse-control": "scgs",
    "ad-gs": "adgs",
    "adgs": "adgs",
    "origs": "origs",
    "webspline": "webspline",
    "web-spline": "webspline",
    "sis": "webspline",
}

DEFAULTS = {
    "spline": dict(n_control_points=48, n_rot_orders=1, dct_freqs=10, macp=True,
                   macp_eps=1e-6, lr=1.6e-3),
    "hexplane": dict(base_res=64, upsample_rates=(1, 2), feat_dim=32, hidden_dim=128, tv_weight=1e-2),
    "mlp": dict(pe_xyz=10, pe_t=6, width=256, depth=8, ast=True, lr=8e-4),
    "scgs": dict(n_nodes=256, knn_k=4, arap=True, arap_weight=0.01, lr=1.6e-4),
    "adgs": dict(order=6, trig_levels=6, rigidity=True, rigidity_weight=0.5, lr=1.6e-3),
    "origs": dict(n_anchors=256, pca_window=5, hyper_state=True, lr=1.6e-3),
    "webspline": dict(n_control_points=48, spgf_iters=2000, node_neighbors=16,
                      sp_neighbors=8, alpha=0.1, beta=0.1, lr=1.6e-3),
}


def build_motion(method, n_gaussians, overrides=None):
    key = ALIASES[method.lower()]
    kwargs = dict(DEFAULTS[key])
    kwargs.update(overrides or {})
    if key == "spline":
        return SplineGSMotion(n_gaussians=n_gaussians, **kwargs)
    if key == "hexplane":
        return HexPlaneDeform(**kwargs)
    if key == "mlp":
        return MLPDeform(n_gaussians=n_gaussians, **kwargs)
    if key == "scgs":
        return SCGSMotion(n_gaussians=n_gaussians, **kwargs)
    if key == "adgs":
        return ADGSMotion(n_gaussians=n_gaussians, **kwargs)
    if key == "origs":
        return OriGSMotion(n_gaussians=n_gaussians, **kwargs)
    if key == "webspline":
        return WebSplineMotion(n_gaussians=n_gaussians, **kwargs)
    raise KeyError(key)
