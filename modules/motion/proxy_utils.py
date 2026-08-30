import numpy as np
import torch

from ..utils import quat_mul, quat_normalize


def cox_de_boor_uniform(j, order, t):
    """Cox-de Boor recursion on integer uniform knots, scalar t."""
    if order == 1:
        return 1.0 if j <= t < j + 1 else 0.0
    denom = order - 1
    left = (t - j) / denom * cox_de_boor_uniform(j, order - 1, t)
    right = (j + order - t) / denom * cox_de_boor_uniform(j + 1, order - 1, t)
    return left + right


def uniform_bspline_matrix(k):
    """Exact matrix form of the uniform B-spline basis (AD-GS Eq. 5).

    On segment [t_i, t_i+1) with local coordinate u in [0, 1), the k active
    basis functions are polynomials of degree < k:
        [B_{i-k+1,k}(u), ..., B_{i,k}(u)] = [1, u, ..., u^{k-1}] @ M
    Built by evaluating Cox-de Boor at k exact interpolation points in
    float64 (basis functions ARE polynomials, so k points determine them).
    Returns M as float64 tensor of shape (k, k) with ascending powers down
    rows: B_c(u) = sum_m M[m, c] u^m.
    """
    us = np.linspace(0.0, 1.0 - 1e-9, k)
    V = np.vander(us, k, increasing=True)  # (k, k) ascending powers rows
    B = np.zeros((k, k))  # (samples, basis c)
    for si, u in enumerate(us):
        for c in range(k):
            j = -(k - 1) + c  # segment index i=0 convention: j = i-k+1+c
            B[si, c] = cox_de_boor_uniform(j, k, u)
    M = np.linalg.solve(V, B)
    return torch.tensor(M, dtype=torch.float64)


def quat_log(q, eps=1e-12):
    """Unit quaternion -> rotation vector (wxyz). Computed in float64."""
    q = quat_normalize(q.double())
    w = q[..., :1]
    v = q[..., 1:]
    nv = v.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(nv, w.clamp(min=-1.0 + 1e-12, max=1.0 - 1e-12))
    axis = v / nv.clamp(min=eps)
    rv = axis * angle
    small = nv.squeeze(-1) < eps
    rv = torch.where(small.unsqueeze(-1), torch.zeros_like(rv), rv)
    return rv.to(torch.float32)


def quat_exp(r, eps=1e-12):
    """Rotation vector -> unit quaternion (wxyz). Computed in float64."""
    r64 = r.double()
    angle = r64.norm(dim=-1, keepdim=True)
    axis = r64 / angle.clamp(min=eps)
    half = angle * 0.5
    w = torch.cos(half)
    v = axis * torch.sin(half)
    out = torch.cat([w, v], dim=-1)
    out = torch.where(angle < eps, quat_identity_like(r64), quat_normalize(out))
    return out.to(r.dtype)


def quat_identity_like(ref):
    shape = ref.shape[:-1]
    q = torch.zeros(*shape, 4, device=ref.device, dtype=ref.dtype)
    q[..., 0] = 1.0
    return q


def procrustes_rotation(src, dst):
    """Batched Kabsch: rotation R minimizing ||src @ R^T - dst||^2.

    src, dst: (B, K, 3), assumed centered. Returns (B, 3, 3)."""
    H = src.transpose(-1, -2) @ dst
    Uf, Sf, Vtf = torch.linalg.svd(H)
    d = torch.det(Vtf @ Uf.transpose(-1, -2))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], dim=-1))
    return Vtf @ D @ Uf.transpose(-1, -2)


def dual_quat_from_rigid(qr, t_vec):
    """Rigid transform (unit quat qr wxyz, translation t_vec) -> dual
    quaternion (qr, qd)."""
    pure = torch.nn.functional.pad(t_vec, (1, 0))
    qd = 0.5 * quat_mul(pure, qr)
    return qr, qd


def dual_quat_blend(w, qr, qd, eps=1e-10):
    """Dual quaternion linear blending (Shoemake/Kavan).

    w: (B, K); qr, qd: (B, K, 4). Returns blended (qr, qd, t_vec)."""
    wn = w / w.sum(dim=-1, keepdim=True).clamp(min=eps)
    br = (wn.unsqueeze(-1) * qr).sum(dim=1)
    bd = (wn.unsqueeze(-1) * qd).sum(dim=1)
    br = quat_normalize(br)
    bd = bd - (br * bd).sum(dim=-1, keepdim=True) * br
    conj = torch.cat([br[..., :1], -br[..., 1:]], dim=-1)
    t = 2.0 * quat_mul(bd, conj)[..., 1:]
    return br, bd, t


def chunked_knn(points_a, points_b, k, chunk=8192):
    """Indices of the k nearest points_b for each points_a (chunked cdist)."""
    dev = points_a.device
    n = points_a.shape[0]
    k = min(k, points_b.shape[0])
    idx = torch.empty(n, k, dtype=torch.long, device=dev)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d = torch.cdist(points_a[s:e], points_b)
        idx[s:e] = d.topk(k, largest=False).indices
    return idx
