import json
import math
import os
import time

import torch

from modules.gaussian_cloud import GaussianCloud
from modules.losses import photometric_loss
from modules.utils import compose_rotation, quat_normalize, set_seed


def _exp_lr_lambda(total_steps):
    """Shared schedule: exponential decay to 10% of base lr (mirrors 4DGS
    App. A.1; DeformableGS decays further but destabilizes spline control
    points once converged)."""
    return lambda step: 0.1 ** min(step / max(total_steps, 1), 1.0)


def _make_optimizer(cloud, motion, method, total_steps):
    groups = []
    groups.append({"params": [cloud.xyz], "lr": 1.6e-4, "name": "xyz"})
    groups.append({"params": [cloud.quat], "lr": 1e-3, "name": "quat"})
    groups.append({"params": [cloud.log_s], "lr": 5e-3, "name": "scale"})
    groups.append({"params": [cloud.opacity_logit], "lr": 5e-2, "name": "opacity"})
    groups.append({"params": [cloud.rgb], "lr": 2.5e-3, "name": "rgb"})
    groups.extend(motion.param_groups())
    opt = torch.optim.Adam(groups, eps=1e-15)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, [_exp_lr_lambda(total_steps) for _ in range(len(groups))]
    )
    return opt, sched


def train_trajectory(scene_key, method, steps=20000, batch=8192, device="cpu",
                     seed=0, out_dir="results", overrides=None, macp=True,
                     spline_init="tracks", tag=None):
    """Mode A: direct regression of GT trajectories/orientations.

    Isolates motion-formulation expressiveness from rendering: fit each
    module's residual deltas to ground-truth rigid-motion targets.
    spline_init: 'tracks' reproduces SplineGS's Eq. 6 LS initialization
    from observed tracks (GT tracks emulate CoTracker+UniDepth on synthetic
    data); 'cold' starts from constant curves to measure prior-dependence."""
    set_seed(seed)
    from scenes import get_scene
    from modules.motion import build_motion
    from modules.utils import quat_chordal
    from eval.metrics import trajectory_errors

    scene = get_scene(scene_key, device=device, seed=seed)
    moving = scene.obj_ids == 1
    xyz = scene.xyz[moving].detach().clone().requires_grad_(False)
    quat = scene.quat[moving].detach().clone()
    obj_moving = torch.ones(int(moving.sum()), dtype=torch.long, device=device)

    mo = build_motion(method, n_gaussians=int(moving.sum()), overrides=overrides)
    if not macp and hasattr(mo, "macp_enabled"):
        mo.macp_enabled = False
    mo = mo.to(device)
    if method == "spline":
        if spline_init == "tracks":
            tt = torch.linspace(0, 1, mo.n_frames, device=device)
            dx_tr, _, _ = scene.gt_targets(xyz, quat, tt, obj=obj_moving)
            mo.init_from_tracks(tt, dx_tr)
        else:
            mo.init_from_cloud(xyz, quat, None)
    elif method == "origs" and spline_init == "tracks":
        tt = torch.linspace(0, 1, mo.n_frames, device=device)
        sel = torch.randperm(xyz.shape[0], device=device)[: mo.n_anchors]
        dx_tr, _, _ = scene.gt_targets(xyz[sel], quat[sel], tt, obj=obj_moving[sel])
        mo.init_from_tracks(xyz[sel].unsqueeze(1) + dx_tr)
    elif method == "webspline" and spline_init == "tracks":
        mo.init_from_cloud(xyz, quat, None)
        tt = torch.linspace(0, 1, mo.n_frames, device=device)
        dx_tr, _, _ = scene.gt_targets(xyz, quat, tt, obj=obj_moving)
        mo.init_from_tracks(tt, dx_tr)
    elif hasattr(mo, "init_from_cloud"):
        mo.init_from_cloud(xyz, quat, None)
    mo.post_step(xyz=xyz, step=0)

    opt = torch.optim.Adam(mo.param_groups(), eps=1e-15)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _exp_lr_lambda(steps))

    log = []
    t0 = time.time()
    for step in range(1, steps + 1):
        mo.train()
        mo.set_step(step, steps)
        idx = torch.randint(0, xyz.shape[0], (batch,), device=device)
        t = torch.rand(batch, device=device)
        dx, dq, ds = mo(xyz[idx], t, idx=idx)
        dx_gt, q_gt = scene.gt_targets_pairs(xyz[idx], quat[idx], t, obj_moving[idx])
        q_pred = compose_rotation(quat[idx], dq, getattr(mo, "rot_composition", "additive"))

        loss_pos = ((dx - dx_gt) ** 2).mean()
        loss_rot = quat_chordal(q_pred, q_gt).mean()
        loss_scl = (ds ** 2).mean()
        loss = 100 * loss_pos + 20 * loss_rot + 10 * loss_scl
        for v in mo.aux_losses().values():
            loss = loss + v

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        info = mo.post_step(xyz=xyz, step=step) or {}
        if info.get("macp_reduced"):
            log.append({"step": step, **info})

        if step % max(steps // 10, 100) == 0 or step == 1:
            log.append({
                "step": step,
                "loss": float(loss),
                "pos_rmse_quick": float(((dx - dx_gt).norm(dim=-1) ** 2).mean().sqrt()),
                "rot_deg_quick": float(torch.rad2deg(2 * torch.acos(
                    (q_pred * q_gt).sum(-1).abs().clamp(-1, 1))).mean()),
            })
            print(f"[traj:{scene_key}:{method}] step {step} loss {float(loss):.5f}", flush=True)

    metrics = trajectory_errors(mo, scene, xyz, quat, device=device, obj=obj_moving)
    metrics["wall_clock_s"] = time.time() - t0
    result = {
        "mode": "traj", "scene": scene_key, "method": method, "steps": steps,
        "seed": seed, "overrides": overrides or {}, "spline_init": spline_init,
        "metrics": metrics,
        "macp_log": log[-20:],
    }
    _save(result, out_dir, tag)
    print(json.dumps(metrics, indent=2))
    return result


def _densify(cloud, motion, step, scene_extent, grad_thresh=2e-4,
             interval=100, start=500, stop=15000, opacity_thresh=0.005):
    if step % interval != 0 or not (start <= step <= stop):
        return False
    stats = cloud.xyz_grad_accum / cloud.denom.clamp(min=1)
    big = stats >= grad_thresh
    opa = torch.sigmoid(cloud.opacity_logit.detach()).squeeze(-1)
    scales = torch.exp(cloud.log_s.detach())
    max_scale = scales.max(dim=-1).values
    size_thresh = 0.1 * scene_extent

    clone_mask = big & (max_scale <= size_thresh) & (opa > opacity_thresh)
    split_mask = big & (max_scale > size_thresh) & (opa > opacity_thresh)
    prune_mask = opa < opacity_thresh

    keep = ~(prune_mask | split_mask)
    n_clone = int(clone_mask.sum())
    n_split = int(split_mask.sum())

    new_xyz_parts, new_quat_parts, new_ls_parts, new_opa_parts, new_rgb_parts = [], [], [], [], []
    if n_clone:
        i = clone_mask.nonzero(as_tuple=True)[0]
        new_xyz_parts.append(cloud.xyz.data[i])
        new_quat_parts.append(cloud.quat.data[i])
        new_ls_parts.append(cloud.log_s.data[i])
        new_opa_parts.append(cloud.opacity_logit.data[i])
        new_rgb_parts.append(cloud.rgb.data[i])
    if n_split:
        i = split_mask.nonzero(as_tuple=True)[0]
        std = (torch.exp(cloud.log_s.data[i]) / 1.6).clamp(min=1e-6)
        child_xyz = cloud.xyz.data[i] + torch.randn_like(std) * std
        child_ls = cloud.log_s.data[i] - math.log(1.6)
        for _ in range(2):
            new_xyz_parts.append(child_xyz)
            new_quat_parts.append(cloud.quat.data[i])
            new_ls_parts.append(child_ls)
            new_opa_parts.append(cloud.opacity_logit.data[i])
            new_rgb_parts.append(cloud.rgb.data[i])

    if new_xyz_parts:
        cloud.prune_gaussians(keep, motion=motion)
        cloud.add_gaussians(
            torch.cat(new_xyz_parts), torch.cat(new_quat_parts), torch.cat(new_ls_parts),
            torch.cat(new_opa_parts), torch.cat(new_rgb_parts), motion=motion,
        )
        return True
    if int(prune_mask.sum()):
        cloud.prune_gaussians(keep, motion=motion)
        return True
    return False


def train_photometric(scene_key, method, iters=20000, warmup=3000, device="cuda",
                      seed=0, out_dir="results", overrides=None, macp=True,
                      eval_holdout_cams=(3, 7, 11), tag=None):
    """Mode B: full dynamic-GS pipeline (shared renderer/losses/schedule).

    Only the motion parameterization differs across methods; method-specific
    extras (MACP, AST, TV) stay enabled as published."""
    set_seed(seed)
    from scenes import get_scene
    from modules.motion import build_motion
    from modules.render import render
    from eval.metrics import image_metrics, trajectory_errors

    try:
        import gsplat  # noqa: F401
    except ImportError as e:
        raise RuntimeError("photometric mode requires gsplat (see README setup)") from e

    scene = get_scene(scene_key, device=device, seed=seed)
    W, H = scene.width, scene.height
    n_cams, T = scene.viewmats.shape[0], scene.times.shape[0]
    train_cams = [c for c in range(n_cams) if c not in eval_holdout_cams]

    print("pre-rendering GT frames ...", flush=True)
    gt_images = torch.zeros(n_cams, T, H, W, 3, device=device, dtype=torch.float16)
    for ci in range(n_cams):
        for k in range(T):
            gt_images[ci, k] = _render_gt(scene, ci, k, device).half()

    cloud = GaussianCloud(
        scene.xyz.clone().requires_grad_(True),
        scene.quat.clone(),
        scene.log_s.clone(),
        scene.opacity_logit.clone(),
        scene.rgb.clone(),
    ).to(device)

    mo = build_motion(method, n_gaussians=cloud.n, overrides=overrides)
    if not macp and hasattr(mo, "macp_enabled"):
        mo.macp_enabled = False
    mo = mo.to(device)

    opt, sched = _make_optimizer(cloud, mo, method, iters)

    log, macp_events = [], []
    t0 = time.time()
    cloud.xyz_grad_accum = cloud.xyz_grad_accum.to(device)
    cloud.denom = cloud.denom.to(device)

    for step in range(1, iters + 1):
        mo.set_step(step, iters)
        joint = step > warmup
        ci = train_cams[int(torch.randint(0, len(train_cams), (1,)).item())]
        k = int(torch.randint(0, T, (1,)).item())
        t = scene.times[k]

        xyz, quats, scales, opacities, colors = cloud.state()
        if joint:
            dx, dq, dls = mo(xyz, t.view(1).expand(xyz.shape[0]))
            xyz = xyz + dx
            quats = compose_rotation(quats, dq, getattr(mo, "rot_composition", "additive"))
            scales = torch.exp(torch.clamp(torch.log(scales) + dls, max=5.0))

        img = render(scene.viewmats[ci:ci + 1], scene.Ks[ci:ci + 1], W, H,
                     xyz, quats, scales, opacities, colors)
        loss = photometric_loss(img, gt_images[ci, k:k + 1].float())
        aux = mo.aux_losses() if joint else {}
        for v in aux.values():
            loss = loss + v

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if joint:
            cloud.accum_grads()
        opt.step()
        sched.step()

        if joint:
            changed = _densify(cloud, mo, step, scene.extent)
            if changed:
                opt, sched = _make_optimizer(cloud, mo, method, iters)
                _fast_forward_scheduler(sched, step)
            ev = mo.post_step(xyz=cloud.xyz.data, step=step)
            if ev.get("macp_reduced"):
                macp_events.append({"step": step, **ev})
                opt, sched = _make_optimizer(cloud, mo, method, iters)
                _fast_forward_scheduler(sched, step)

        if step % 1000 == 0 or step == 1:
            entry = {"step": step, "loss": float(loss),
                     "n_gaussians": cloud.n, "wall_clock_s": time.time() - t0}
            log.append(entry)
            print(f"[photo:{scene_key}:{method}] {entry}", flush=True)

    eval_metrics = _eval_photometric(scene, cloud, mo, gt_images, eval_holdout_cams, device)
    moving = scene.obj_ids == 1
    traj_metrics = trajectory_errors(
        mo, scene, scene.xyz[moving].detach(), scene.quat[moving].detach(),
        obj=torch.ones(int(moving.sum()), dtype=torch.long, device=device),
        device=device,
    )
    result = {
        "mode": "photo", "scene": scene_key, "method": method, "iters": iters,
        "warmup": warmup, "seed": seed, "overrides": overrides or {}, "macp": macp,
        "metrics": {**eval_metrics, **{f"traj_{k}": v for k, v in traj_metrics.items()}},
        "train_log": log[-20:], "macp_log": macp_events[-20:],
        "n_gaussians_final": cloud.n,
        "motion_params_mib": sum(p.numel() for p in mo.parameters()) * 4 / 1024 ** 2,
        "wall_clock_s": time.time() - t0,
    }
    _save(result, out_dir, tag)
    print(json.dumps(eval_metrics, indent=2))
    return result


def _render_gt(scene, ci, k, device):
    from modules.render import render

    dpos, qdelta = scene.gt_state(scene.times[k : k + 1])
    xyz_p, quat_p = scene.apply_object_transforms(scene.xyz, scene.quat, dpos[0], qdelta[0])
    return render(
        scene.viewmats[ci : ci + 1], scene.Ks[ci : ci + 1], scene.width, scene.height,
        xyz_p, quat_p, torch.exp(scene.log_s), torch.sigmoid(scene.opacity_logit.reshape(-1)),
        torch.sigmoid(scene.rgb),
    )


@torch.no_grad()
def _eval_photometric(scene, cloud, mo, gt_images, holdout_cams, device, n_times_eval=12):
    mo.eval()
    W, H, T = scene.width, scene.height, scene.times.shape[0]
    ks = torch.linspace(0, T - 1, n_times_eval).long().tolist()
    agg = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0}
    count = 0
    for ci in holdout_cams:
        for k in ks:
            xyz, quats, scales, opacities, colors = cloud.state()
            t = scene.times[k]
            dx, dq, dls = mo(xyz, t.view(1).expand(xyz.shape[0]))
            img = render(
                scene.viewmats[ci : ci + 1], scene.Ks[ci : ci + 1], W, H,
                xyz + dx, compose_rotation(quats, dq, getattr(mo, "rot_composition", "additive")),
                torch.exp(torch.clamp(torch.log(scales) + dls, max=5.0)),
                opacities, colors,
            )
            m = image_metrics(img, gt_images[ci, k : k + 1].float())
            for key in agg:
                if m[key] is not None:
                    agg[key] += m[key]
            count += 1
    return {k: v / count for k, v in agg.items()}


def _fast_forward_scheduler(sched, step):
    for _ in range(step):
        sched.step()


def _save(result, out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)
    name = f"{result['mode']}__{result['scene']}__{result['method']}"
    if tag:
        name += f"__{tag}"
    path = os.path.join(out_dir, name + ".json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print("saved", path)
