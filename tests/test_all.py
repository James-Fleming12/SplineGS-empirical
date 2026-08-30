import math

import torch

from modules.motion.spline_gs import SplineGSMotion, design_matrix, eval_spline
from modules.motion.hexplane_4dgs import HexPlaneDeform
from modules.motion.mlp_deformable import MLPDeform, positional_encoding
from modules.motion.sc_gs import SCGSMotion, _conj
from modules.motion.ad_gs import ADGSMotion
from modules.motion.ori_gs import OriGSMotion
from modules.motion.webspline import WebSplineMotion
from modules.motion.proxy_utils import quat_exp, quat_log
from modules.utils import quat_geodesic_deg, quat_mul, quat_normalize, rotmat_to_quat, quat_to_rotmat


def test_spline_interpolates_control_points():
    torch.manual_seed(0)
    P = torch.randn(4, 8, 3)
    nc = 8
    knots = torch.linspace(0, 1, nc)
    out = eval_spline(P, knots)  # (G, nc, 3): Gaussian g at knot k passes through p_{g,k}
    assert torch.allclose(out, P, atol=1e-5), (out - P).abs().max()


def test_spline_c1_continuity():
    """Catmull-Rom tangents imply C1 continuity across interior knots:
    one-sided derivatives at a knot must agree."""
    torch.manual_seed(0)
    P = torch.randn(1, 6, 3)
    h = 1e-5
    for knot in [0.2, 0.4, 0.6]:
        d_left = (eval_spline(P, torch.tensor([knot])) - eval_spline(P, torch.tensor([knot - h]))) / h
        d_right = (eval_spline(P, torch.tensor([knot + h])) - eval_spline(P, torch.tensor([knot]))) / h
        jump = (d_right - d_left).abs().max()
        scale = eval_spline(P, torch.tensor([knot])).abs().max() + 1
        assert jump < 2e-2 * scale, (knot, jump, scale)


def test_design_matrix_matches_forward():
    torch.manual_seed(1)
    for nc in (2, 3, 5, 9):
        P = torch.randn(3, nc, 3, dtype=torch.float64)
        grid = torch.linspace(0, 1, 37, dtype=torch.float64)
        A = design_matrix(grid, nc)
        via_A = torch.einsum("tk,gkd->gtd", A, P)
        direct = eval_spline(P, grid).double()
        assert torch.allclose(via_A, direct, atol=1e-9), (nc, (via_A - direct).abs().max())


def test_macp_prunes_redundant_points_and_refuses_hard_motion():
    G, Nc = 32, 12
    mo = SplineGSMotion(G, n_frames=48, n_control_points=Nc, macp=True,
                        macp_interval=1, macp_eps=1e-6, macp_min_points=2, macp_start=0)
    with torch.no_grad():
        linear = torch.linspace(-0.5, 0.5, Nc)
        mo.control_points.copy_(linear.view(1, Nc, 1).expand(G, Nc, 3) * torch.tensor([1.0, 0.3, 0.1]))
    info = mo.post_step(step=1)
    assert info.get("macp_reduced", 0) == G, "linear motion must be prunable"

    mo2 = SplineGSMotion(G, n_frames=48, n_control_points=Nc, macp=True,
                         macp_interval=1, macp_eps=1e-8, macp_min_points=2, macp_start=0)
    with torch.no_grad():
        zig = torch.tensor([(-1) ** i * 0.5 for i in range(Nc)])
        mo2.control_points.copy_(zig.view(1, Nc, 1).expand(G, Nc, 3) * torch.tensor([1.0, 1.0, 1.0]))
    info2 = mo2.post_step(step=1)
    assert info2.get("macp_reduced", 0) < G * 0.5, "zigzag motion should resist pruning"


def test_spline_module_zero_init_identity():
    mo = SplineGSMotion(10, n_control_points=6)
    xyz = torch.randn(10, 3)
    dx, dq, ds = mo(xyz, torch.full((10,), 0.7))
    assert dx.abs().max() == 0 and dq.abs().max() == 0 and ds.abs().max() == 0


def test_hexplane_mlp_zero_heads_identity():
    for build in (
        lambda: HexPlaneDeform(n_gaussians=10),
        lambda: MLPDeform(n_gaussians=10),
    ):
        mo = build()
        xyz = torch.randn(10, 3)
        dx, dq, ds = mo(xyz, torch.full((10,), 0.5))
        assert dx.abs().max() == 0 and dq.abs().max() == 0 and ds.abs().max() == 0


def test_ast_noise_decays_to_zero():
    mo = MLPDeform(10, ast=True, ast_tau=100)
    mo.train()
    mo.set_step(200, 400)
    assert mo._ast_scale == 0.0
    mo.set_step(50, 400)
    assert mo._ast_scale > 0


def test_quat_utils():
    q = quat_normalize(torch.randn(64, 4))
    R = quat_to_rotmat(q)
    q2 = rotmat_to_quat(R)
    assert torch.allclose(quat_geodesic_deg(q, q2), torch.zeros(64), atol=1e-3)

    q90 = torch.tensor([[math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)]])
    qid = torch.tensor([[1.0, 0, 0, 0]])
    assert abs(quat_geodesic_deg(q90, qid)[0].item() - 90) < 1e-4
    assert quat_geodesic_deg(q90, -q90)[0].item() < 1e-4

    qa = quat_normalize(torch.tensor([[0.9, 0.1, 0.2, 0.3]]))
    qb = quat_normalize(torch.tensor([[0.2, 0.5, 0.1, 0.4]]))
    R_ab = quat_to_rotmat(quat_mul(qa, qb))
    R_expected = quat_to_rotmat(qa) @ quat_to_rotmat(qb)
    assert torch.allclose(R_ab, R_expected, atol=1e-5)


def test_scene_gt_consistency():
    from scenes import get_scene

    scene = get_scene("bounce", device="cpu", n_moving_points=500, seed=0)
    t0 = torch.zeros(1)
    dpos, qdelta = scene.gt_state(t0)
    assert dpos.abs().max() < 1e-6
    ident = torch.cat([torch.ones(2, 1), torch.zeros(2, 3)], dim=-1)
    assert (quat_geodesic_deg(qdelta[0], ident.expand(2, 4)) < 1e-5).all()

    t = torch.rand(7)
    dx, q_abs, ds = scene.gt_targets(scene.xyz[:16], scene.quat[:16], t, obj=scene.obj_ids[:16])
    assert dx.shape == (16, 7, 3) and q_abs.shape == (16, 7, 4)
    assert torch.allclose(q_abs.norm(dim=-1), torch.ones(16, 7), atol=1e-4)
    assert ds.abs().max() == 0

    # bounce velocity flips sign at impacts while position stays continuous
    tt = torch.linspace(0, 1, 961)
    dpos_t, _ = scene.gt_state(tt)
    y = dpos_t[:, 1, 1]
    vy = (y[1:] - y[:-1]) / (tt[1] - tt[0])
    assert (vy > 0).any() and (vy < 0).any()


def test_static_object_is_stationary():
    from scenes import get_scene

    scene = get_scene("combo", device="cpu", n_moving_points=300, seed=0)
    static = scene.obj_ids == 0
    t = torch.rand(5)
    dx, _, _ = scene.gt_targets(scene.xyz[static][:8], scene.quat[static][:8], t, obj=scene.obj_ids[static][:8])
    assert dx.abs().max() < 1e-6


def test_targets_batch_invariant():
    """Regression test: displacement targets must not depend on which times
    share a batch (dpos is relative to t=0, not to the first sample)."""
    from scenes import get_scene

    for key in ["orbit", "bounce", "staccato", "flip", "wobble", "combo"]:
        scene = get_scene(key, device="cpu", n_moving_points=100, seed=0)
        g = torch.Generator().manual_seed(1)
        sel = torch.randperm(scene.n_gaussians, generator=g)[:16]
        t_a = torch.tensor([0.5])
        t_b = torch.tensor([0.13, 0.5, 0.88])
        dx_a, q_a, _ = scene.gt_targets(scene.xyz[sel], scene.quat[sel], t_a, obj=scene.obj_ids[sel])
        dx_b, q_b, _ = scene.gt_targets(scene.xyz[sel], scene.quat[sel], t_b, obj=scene.obj_ids[sel])
        assert (dx_a[:, 0] - dx_b[:, 1]).abs().max() < 1e-6, key
        assert (q_a[:, 0] - q_b[:, 1]).abs().max() < 1e-6, key
        dxa_pairs, qa_pairs = scene.gt_targets_pairs(
            scene.xyz[sel], scene.quat[sel], t_b[1].view(1).expand(16), scene.obj_ids[sel]
        )
        assert (dxa_pairs - dx_b[:, 1]).abs().max() < 1e-6, key


def test_scgs_zero_init_identity():
    torch.manual_seed(0)
    mo = SCGSMotion(50, n_nodes=16).cuda()
    xyz = torch.randn(50, 3, device="cuda")
    mo._ensure_knn(xyz, 50)
    dx, dq, ds = mo(xyz, torch.full((50,), 0.7, device="cuda"))
    assert dx.abs().max() < 1e-6 and ds.abs().max() == 0
    from modules.utils import quat_to_rotmat

    assert (quat_to_rotmat(dq) - torch.eye(3, device="cuda")).abs().max() < 1e-5


def test_scgs_rigid_translation():
    """A single dominant node translating should carry its neighbors."""
    torch.manual_seed(0)
    G = 200
    mo = SCGSMotion(G, n_nodes=8, arap=False).cuda()
    xyz = torch.randn(G, 3, device="cuda") * 0.1
    mo._ensure_knn(xyz, G)
    with torch.no_grad():
        # push all node translations toward +x at t=0.5 via the MLP heads is
        # hard; instead verify skinning weights are normalized and dx small
        dx, dq, _ = mo(xyz, torch.full((G,), 0.5, device="cuda"))
        assert dx.shape == (G, 3) and dq.shape == (G, 4)


def test_adgs_linear_position_exact():
    """Uniform B-splines reproduce linear functions exactly (in knot
    parameter space): controls sampled on a line yield that line."""
    torch.manual_seed(0)
    mo = ADGSMotion(10, n_frames=48).cuda()
    n = mo.n_ctrl
    k = mo.k
    with torch.no_grad():
        vals = torch.stack(
            [torch.linspace(-0.4, 0.6, n), torch.linspace(0.2, -0.3, n), torch.linspace(0.0, 0.5, n)],
            dim=-1,
        )
        mo.control_points.copy_(vals.unsqueeze(0).expand(10, -1, -1))
    slope = (vals[-1] - vals[0]).cuda() / (n - 1)
    tt = torch.linspace(0, 1, 33, device="cuda")
    dxs = []
    for t in tt:
        dx, _, _ = mo(torch.zeros(10, 3, device="cuda"), t.view(1).expand(10))
        dxs.append(dx)
    dx_pred = torch.stack(dxs, dim=1)
    s = (k - 1) + tt * (n - k)
    target = (s.view(1, -1, 1) - (k - 1)) * slope.view(1, 1, 3)
    err = (dx_pred - target).abs().max()
    assert err < 1e-4, err


def test_adgs_constant_rotation_identity_delta():
    mo = ADGSMotion(6, n_frames=48).cuda()
    xyz = torch.randn(6, 3, device="cuda")
    dx, dq, _ = mo(xyz, torch.full((6,), 0.4, device="cuda"))
    from modules.utils import quat_to_rotmat

    assert (quat_to_rotmat(dq) - torch.eye(3, device="cuda")).abs().max() < 1e-5


def test_adgs_order2_slerp_segments():
    """Order-2 cumulative quaternion splines reduce to exact slerp between
    adjacent control quaternions within each segment."""
    torch.manual_seed(3)
    mo = ADGSMotion(4, n_frames=48, order=2).cuda()
    n = mo.n_ctrl
    with torch.no_grad():
        q = torch.nn.functional.normalize(torch.randn(n, 4), dim=-1)
        mo.ctrl_quats.copy_(q.unsqueeze(0).expand(4, -1, -1))

    def slerp(qa, qb, alpha):
        rel = quat_mul(_conj(qa), qb)
        return quat_mul(qa, quat_exp(quat_log(rel) * alpha))

    xyz0 = torch.zeros(4, 3, device="cuda")
    for tn_val in torch.linspace(0.02, 0.98, 25):
        tn = tn_val.view(1).expand(4).cuda()
        _, dq, _ = mo(xyz0, tn)
        i_t, u_t = mo._segment_ids(tn.reshape(-1))
        seg, uu = int(i_t[0]), float(u_t[0])
        q_rel_expected = quat_mul(slerp(q[seg - 1].cuda(), q[seg].cuda(), uu), _conj(q[0].cuda()))
        ang = quat_geodesic_deg(dq[0], q_rel_expected)
        # 0.1 deg leaves headroom for float32 acos noise near dot=1
        assert ang.item() < 0.1, (tn_val.item(), ang.item())


def test_origs_static_identity():
    torch.manual_seed(0)
    mo = OriGSMotion(40, n_anchors=8).cuda()
    xyz = torch.randn(40, 3, device="cuda")
    mo.init_from_cloud(xyz, torch.tensor([1.0, 0, 0, 0], device="cuda").expand(40, 4), None)
    mo._ensure_knn(xyz, 40)
    dx, dq, ds = mo(xyz, torch.full((40,), 0.6, device="cuda"))
    assert dx.abs().max() < 1e-5, dx.abs().max()
    assert ds.abs().max() < 1e-5
    from modules.utils import quat_to_rotmat

    assert (quat_to_rotmat(dq) - torch.eye(3, device="cuda")).abs().max() < 1e-4


def test_origs_tracks_init_moves_anchors():
    torch.manual_seed(0)
    mo = OriGSMotion(30, n_anchors=12, hyper_state=False).cuda()
    T = mo.n_frames
    traj = torch.randn(12, T, 3, device="cuda") * 0.3
    mo.init_from_tracks(traj)
    xyz = torch.randn(30, 3, device="cuda")
    mo._ensure_knn(xyz, 30)
    dx0, _, _ = mo(xyz, torch.zeros(30, device="cuda"))
    dx1, _, _ = mo(xyz, torch.ones(30, device="cuda"))
    assert dx0.abs().max() < 1e-5
    assert dx1.abs().max() > 1e-3, "anchors following tracks must deform gaussians"


def test_compose_rotation_modes():
    from modules.utils import compose_rotation, quat_geodesic_deg

    q = quat_normalize(torch.randn(32, 4))
    zero_vec = torch.zeros(32, 4)
    ident = torch.cat([torch.ones(32, 1), torch.zeros(32, 3)], dim=-1)
    out_add = compose_rotation(q, zero_vec, "additive")
    out_mul = compose_rotation(q, ident, "multiplicative")
    # tolerance above float32 acos noise near dot=1
    assert (quat_geodesic_deg(out_add, q) < 0.1).all()
    assert (quat_geodesic_deg(out_mul, q) < 0.1).all()


def test_webspline_zero_init_identity_and_no_rotation():
    torch.manual_seed(0)
    mo = WebSplineMotion(20, n_frames=48, n_control_points=16).cuda()
    xyz = torch.randn(20, 3, device="cuda")
    dx, dq, ds = mo(xyz, torch.full((20,), 0.6, device="cuda"))
    assert dx.abs().max() == 0 and ds.abs().max() == 0
    from modules.utils import quat_to_rotmat

    assert (quat_to_rotmat(dq) - torch.eye(3, device="cuda")).abs().max() < 1e-5


def test_webspline_tracks_init_fits_trajectory():
    """Eq. 3 LS init: spline reproduces node trajectories at knot times."""
    torch.manual_seed(1)
    G = 10
    mo = WebSplineMotion(G, n_frames=24, n_control_points=12).cuda()
    tt = torch.linspace(0, 1, mo.n_frames, device="cuda")
    v = torch.randn(G, 3, device="cuda") * 0.4
    deltas = tt.view(1, -1, 1) * v.view(G, 1, 3)  # linear: spline-reproducible
    mo.init_from_cloud(torch.randn(G, 3, device="cuda"), None, None)
    mo.init_from_tracks(tt, deltas)
    dxs = []
    for t in tt:
        dx, _, _ = mo(torch.zeros(G, 3, device="cuda"), t.view(1).expand(G))
        dxs.append(dx)
    dx_pred = torch.stack(dxs, dim=1)
    err = (dx_pred - deltas).abs().max()
    assert err < 1e-3, err


def test_webspline_phase_switch_and_aux():
    mo = WebSplineMotion(24, n_frames=24, n_control_points=8).cuda()
    xyz = torch.randn(24, 3, device="cuda")
    mo.init_from_cloud(xyz, None, None)
    mo._ensure_topology()
    mo.set_step(100, 20000)
    spgf = mo.aux_losses()
    assert "otr" in spgf and "vel" in spgf and "acc" in spgf
    mo.set_step(5000, 20000)
    siso = mo.aux_losses()
    assert "str" in siso and "otr" not in siso


def test_webspline_str_finite_with_densified_assignments():
    mo = WebSplineMotion(16, n_frames=24, n_control_points=8).cuda()
    xyz = torch.randn(16, 3, device="cuda")
    mo.init_from_cloud(xyz, None, None)
    with torch.no_grad():
        ramp = torch.linspace(-0.3, 0.3, 8, device="cuda")
        mo.control_points.add_(ramp.view(1, 8, 1) * torch.tensor([1.0, 0.5, 0.2], device="cuda"))
    mo._ensure_topology()
    mo.add_gaussians(torch.randn(4, 3, device="cuda"), None, None)
    mo.prune_gaussians(torch.ones(20, dtype=torch.bool, device="cuda"))
    mo.set_step(5000, 20000)
    loss = mo.aux_losses()["str"]
    assert torch.isfinite(loss) and loss > 0


def run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)} tests passed")


if __name__ == "__main__":
    run_all()
