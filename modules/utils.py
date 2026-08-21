import torch


def quat_normalize(q, eps=1e-8):
    return q / (q.norm(dim=-1, keepdim=True) + eps)


def quat_mul(a, b):
    """Hamilton product, wxyz convention: (a*b)(v) = a(b(v))."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def quat_to_rotmat(q):
    """wxyz quaternion -> (3, 3) rotation matrix."""
    q = quat_normalize(q)
    w, x, y, z = q.unbind(-1)
    B = q.shape[:-1]
    R = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(*B, 3, 3)
    return R


def rotmat_to_quat(R):
    """(…, 3, 3) rotation matrix -> wxyz quaternion (Shepperd's method)."""
    lead = R.shape[:-2]
    m = R.reshape(-1, 3, 3)
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    q = torch.zeros(m.shape[0], 4, device=R.device, dtype=R.dtype)
    s = torch.sqrt(torch.clamp(trace + 1.0, min=1e-10)) * 2
    qw = 0.25 * s
    qx = (m[..., 2, 1] - m[..., 1, 2]) / s
    qy = (m[..., 0, 2] - m[..., 2, 0]) / s
    qz = (m[..., 1, 0] - m[..., 0, 1]) / s
    branch0 = torch.stack([qw, qx, qy, qz], dim=-1)

    i = torch.argmax(torch.stack([m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]], dim=-1), dim=-1)
    branches = []
    for d in range(3):
        j, k = (d + 1) % 3, (d + 2) % 3
        t = torch.sqrt(torch.clamp(1.0 + m[..., d, d] - m[..., j, j] - m[..., k, k], min=1e-10)) * 2
        vals = {
            0: (m[..., k, j] - m[..., j, k]) / t,
            d + 1: 0.25 * t,
            j + 1: (m[..., d, j] + m[..., j, d]) / t,
            k + 1: (m[..., d, k] + m[..., k, d]) / t,
        }
        branches.append(torch.stack([vals[c] for c in range(4)], dim=-1))
    branches = torch.stack(branches, dim=0)
    i = i.clamp(0, 2)
    sel = branches[i, torch.arange(m.shape[0], device=R.device)]
    out = torch.where((trace > 0).unsqueeze(-1), branch0, sel)
    return quat_normalize(out.reshape(*lead, 4))


def quat_geodesic_deg(qa, qb, eps=1e-8):
    """Geodesic angle in degrees between two batches of wxyz quaternions."""
    dot = (quat_normalize(qa) * quat_normalize(qb)).sum(-1).abs()
    ang = 2.0 * torch.acos(torch.clamp(dot, -1.0 + eps, 1.0 - eps))
    return torch.rad2deg(ang)


def quat_chordal(qa, qb):
    """Sign-invariant chordal loss: 1 - |<qa, qb>| in [0, 1]."""
    dot = (quat_normalize(qa) * quat_normalize(qb)).sum(-1).abs()
    return 1.0 - dot


def look_at_viewmat(eye, target, up, device="cpu"):
    """World-to-camera view matrix (4, 4), OpenGL-style camera looks down -Z."""
    eye = torch.as_tensor(eye, dtype=torch.float32, device=device)
    target = torch.as_tensor(target, dtype=torch.float32, device=device)
    up = torch.as_tensor(up, dtype=torch.float32, device=device)
    fwd = target - eye
    fwd = fwd / fwd.norm()
    right = torch.linalg.cross(fwd, up)
    right = right / right.norm()
    up2 = torch.linalg.cross(right, fwd)
    R = torch.stack([right, up2, -fwd], dim=0)
    T = -R @ eye
    V = torch.eye(4, device=device)
    V[:3, :3] = R
    V[:3, 3] = T
    return V


def perspective_intrinsics(fov_deg, width, height, device="cpu"):
    f = 0.5 * height / torch.tan(torch.deg2rad(torch.tensor(fov_deg * 0.5)))
    K = torch.zeros(3, 3, device=device)
    K[0, 0] = f
    K[1, 1] = f
    K[0, 2] = width / 2.0
    K[1, 2] = height / 2.0
    K[2, 2] = 1.0
    return K


def fibonacci_sphere(n, device="cpu"):
    i = torch.arange(n, dtype=torch.float32, device=device) + 0.5
    phi = torch.arccos(1 - 2 * i / n)
    golden = torch.pi * (1 + 5 ** 0.5)
    theta = golden * i
    return torch.stack([torch.cos(theta) * torch.sin(phi), torch.cos(phi), torch.sin(theta) * torch.sin(phi)], dim=-1)


def compose_rotation(q, dq, mode="additive"):
    """Apply a rotation update dq to canonical quaternions q (wxyz).

    additive: normalize(q + dq) — coefficient addition (4DGS / DeformableGS
    / SplineGS).  multiplicative: normalize(dq (*) q) — proper SE(3)
    composition (SC-GS LBS / AD-GS quaternion splines / OriGS DQB).
    """
    if mode == "multiplicative":
        return quat_normalize(quat_mul(dq, q))
    return quat_normalize(q + dq)


def set_seed(seed):
    import random

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
