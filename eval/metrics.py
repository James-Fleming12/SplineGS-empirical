import torch

from modules.losses import ssim
from modules.utils import compose_rotation, quat_geodesic_deg, quat_normalize


def psnr(img_pred, img_gt, eps=1e-8):
    mse = ((img_pred - img_gt) ** 2).mean()
    return float(-10.0 * torch.log10(mse + eps))


def try_lpips(img_pred, img_gt, net="vgg"):
    """img (B,H,W,3) in [0,1]; returns scalar float or None if lpips missing."""
    try:
        import lpips
    except ImportError:
        return None
    if not hasattr(try_lpips, "_fn"):
        try_lpips._fn = lpips.LPIPS(net=net, verbose=False)
    fn = try_lpips._fn
    a = img_pred.permute(0, 3, 1, 2) * 2 - 1
    b = img_gt.permute(0, 3, 1, 2) * 2 - 1
    with torch.no_grad():
        return float(fn(a, b).mean())


def image_metrics(img_pred, img_gt):
    return {
        "psnr": psnr(img_pred, img_gt),
        "ssim": float(ssim(img_pred, img_gt)),
        "lpips": try_lpips(img_pred, img_gt),
    }


@torch.no_grad()
def trajectory_errors(module, scene, xyz, quat, obj=None, n_times=97, device="cpu", h=1e-3):
    """Dense-grid motion errors for a set of Gaussians.

    Returns dict with position RMSE / max err (scene units), rotation
    geodesic mean/max (deg), and velocity RMSE via central finite
    differences (captures snappy-motion handling better than position)."""
    module.eval()
    mode = getattr(module, "rot_composition", "additive")
    t_grid = torch.linspace(0, 1, n_times, device=device)
    dx_gt, q_gt, _ = scene.gt_targets(xyz, quat, t_grid, obj=obj)

    dxs, dqs = [], []
    for t in t_grid:
        dx, dq, _ = module(xyz, t.view(1).expand(xyz.shape[0]))
        dxs.append(dx)
        dqs.append(dq)
    dx_pred = torch.stack(dxs, dim=1)
    q_abs = compose_rotation(quat.unsqueeze(1), torch.stack(dqs, dim=1), mode)
    q_pred = quat_normalize(q_abs)

    pos_err = (dx_pred - dx_gt).norm(dim=-1)
    rot_err = quat_geodesic_deg(q_pred, q_gt)

    vel_gt = (dx_gt[:, 2:] - dx_gt[:, :-2]) / (2 * h)
    vel_pred = (dx_pred[:, 2:] - dx_pred[:, :-2]) / (2 * h)
    vel_err = (vel_pred - vel_gt).norm(dim=-1)

    return {
        "pos_rmse": float(pos_err.mean().sqrt()),
        "pos_max": float(pos_err.max()),
        "rot_deg_mean": float(rot_err.mean()),
        "rot_deg_max": float(rot_err.max()),
        "vel_rmse": float(vel_err.mean().sqrt()),
    }
