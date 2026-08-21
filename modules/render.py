import torch


def render(viewmats, Ks, width, height, xyz, quats, scales, opacities, colors, bg=(0.0, 0.0, 0.0)):
    """Thin wrapper over gsplat.rasterization (world-to-camera viewmats,
    pinhole Ks). Returns (C, H, W, 3) images in [0, 1]."""
    from gsplat import rasterization

    C = viewmats.shape[0]
    background = torch.tensor(bg, device=xyz.device, dtype=xyz.dtype).expand(C, 3)
    renders, alphas, _ = rasterization(
        means=xyz,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        backgrounds=background,
        render_mode="RGB",
    )
    return renders.clamp(0, 1)


def render_gt_scene(scene, cam_idx, t, device=None):
    """Render ground-truth posed Gaussians at continuous time t with the same
    rasterizer used for method evaluation (photometric supervision)."""
    device = device or scene.xyz.device
    dpos, qdelta = scene.gt_state(torch.as_tensor([t], device=device))
    xyz_p, quat_p = scene.apply_object_transforms(scene.xyz, scene.quat, dpos[0], qdelta[0])
    V = scene.viewmats[cam_idx : cam_idx + 1].to(device)
    K = scene.Ks[cam_idx : cam_idx + 1].to(device)
    return render(
        V,
        K,
        scene.width,
        scene.height,
        xyz_p,
        quat_p,
        torch.exp(scene.log_s),
        torch.sigmoid(scene.opacity_logit.reshape(-1)),
        torch.sigmoid(scene.rgb),
    )
