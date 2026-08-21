import torch
import torch.nn.functional as F


def _gaussian_window(window_size, sigma, channels, device):
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).view(1, 1, -1).repeat(channels, 1, 1)
    return g


def ssim(img_a, img_b, window_size=11, sigma=1.5):
    """Batched SSIM on (B, H, W, 3) images in [0, 1]."""
    a = img_a.permute(0, 3, 1, 2)
    b = img_b.permute(0, 3, 1, 2)
    ch = a.shape[1]
    gx = _gaussian_window(window_size, sigma, ch, a.device).view(ch, 1, 1, window_size, 1)
    gy = _gaussian_window(window_size, sigma, ch, a.device).view(ch, 1, 1, 1, window_size)

    def blur(x):
        x = F.conv3d(x, gx, padding=(0, window_size // 2, 0), groups=ch)
        x = F.conv3d(x, gy, padding=(0, 0, window_size // 2), groups=ch)
        return x

    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a ** 2
    var_b = blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return s.mean()


def photometric_loss(img_pred, img_gt, lambda_dssim=0.2):
    """L = (1 - lambda) L1 + lambda D-SSIM (DeformableGS Eq. 7; shared harness loss)."""
    l1 = (img_pred - img_gt).abs().mean()
    return (1 - lambda_dssim) * l1 + lambda_dssim * (1 - ssim(img_pred, img_gt))
