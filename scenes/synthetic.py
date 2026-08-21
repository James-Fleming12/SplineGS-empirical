import math

import torch

from modules.utils import (
    fibonacci_sphere,
    look_at_viewmat,
    perspective_intrinsics,
    quat_mul,
    quat_to_rotmat,
    rotmat_to_quat,
)


def _smoothstep(u):
    return u * u * (3 - 2 * u)


def _axis_angle_quat(axis, angle):
    """axis (3,), angle (T,) -> (T, 4) wxyz."""
    axis = axis.to(angle.device)
    half = angle.reshape(-1, 1) * 0.5
    w = torch.cos(half)
    xyz = axis.view(1, 3).expand(half.shape[0], 3) * torch.sin(half)
    return torch.cat([w, xyz], dim=-1)


def _identity_quat(t):
    return torch.cat(
        [torch.ones(t.shape[0], 1, device=t.device), torch.zeros(t.shape[0], 3, device=t.device)], dim=-1
    )


class SceneData:
    """Synthetic dynamic scene with exact ground-truth rigid motion.

    Trajectory convention: traj(t) -> (dpos (T,O,3), qdelta (T,O,4)) where
    dpos = c(t) - c(0) and qdelta is the rotation from t=0 to t. This mirrors
    the residual-update formulation shared by all three methods."""

    def __init__(self, name, xyz, quat, log_s, opacity_logit, rgb, obj_ids,
                 c0, traj, viewmats, Ks, width, height, times, extent=1.6):
        self.name = name
        self.xyz, self.quat, self.log_s = xyz, quat, log_s
        self.opacity_logit, self.rgb = opacity_logit, rgb
        self.obj_ids = obj_ids
        self.n_objects = int(obj_ids.max().item()) + 1
        self.c0 = c0
        self.traj = traj
        self.viewmats, self.Ks = viewmats, Ks
        self.width, self.height = width, height
        self.times = times
        self.extent = extent

    def to(self, device):
        for k in ("xyz", "quat", "log_s", "opacity_logit", "rgb", "obj_ids", "c0", "viewmats", "Ks", "times"):
            setattr(self, k, getattr(self, k).to(device))
        return self

    @property
    def n_gaussians(self):
        return self.xyz.shape[0]

    def gt_state(self, t):
        """t (T,) -> (dpos (T,O,3), qdelta (T,O,4))."""
        return self.traj(t)

    def apply_object_transforms(self, xyz, quat, dpos, qdelta, obj=None):
        """xyz (N,3), quat (N,4), dpos (O,3), qdelta (O,4), obj (N,) ids
        (defaults to the full cloud) -> posed state."""
        obj = self.obj_ids if obj is None else obj
        rel = xyz - self.c0[obj]
        R = quat_to_rotmat(qdelta)[obj]
        rotated = torch.bmm(R, rel.unsqueeze(-1)).squeeze(-1)
        new_xyz = xyz + dpos[obj] + (rotated - rel)
        new_quat = quat_mul(qdelta[obj], quat)
        return new_xyz, new_quat

    def gt_targets(self, xyz, quat, t, obj=None):
        """Supervision for arbitrary canonical Gaussians at times t (B,).
        Returns dx (N,B,3), q_abs (N,B,4) absolute target rotations, ds (N,B,3)=0."""
        obj = self.obj_ids if obj is None else obj
        dpos, qdelta = self.gt_state(t.reshape(-1))
        rel = xyz - self.c0[obj]
        R = quat_to_rotmat(qdelta)[:, obj]
        rotated = torch.einsum("bnij,bnj->bni", R, rel.unsqueeze(0))
        target_xyz = xyz.unsqueeze(0) + dpos[:, obj] + (rotated - rel.unsqueeze(0))
        q_abs = quat_mul(qdelta[:, obj], quat.unsqueeze(0))
        dx = (target_xyz - xyz.unsqueeze(0)).permute(1, 0, 2)
        q_abs = q_abs.permute(1, 0, 2)
        return dx, q_abs, torch.zeros(xyz.shape[0], t.shape[0], 3, device=xyz.device)

    def gt_targets_pairs(self, xyz, quat, t, obj):
        """Pairwise targets: one time per Gaussian row.
        xyz (M,3), quat (M,4), t (M,), obj (M,) -> dx (M,3), q_abs (M,4)."""
        M = xyz.shape[0]
        rows = torch.arange(M, device=xyz.device)
        dpos, qdelta = self.gt_state(t.reshape(-1))
        rel = xyz - self.c0[obj]
        R = quat_to_rotmat(qdelta)[rows, obj]
        rotated = torch.einsum("mij,mj->mi", R, rel)
        dx = dpos[rows, obj] + (rotated - rel)
        q_abs = quat_mul(qdelta[rows, obj], quat)
        return dx, q_abs


def _make_craft(n_points, color_body, color_nose, gen):
    dirs = fibonacci_sphere(n_points)
    axes = torch.tensor([0.22, 0.13, 0.13])
    r = 1.0 / torch.sqrt(((dirs / axes) ** 2).sum(-1))
    body = dirs * r.unsqueeze(-1)

    n_nose = max(n_points // 5, 1)
    u = torch.rand(n_nose, generator=gen)
    phi = torch.rand(n_nose, generator=gen) * 2 * math.pi
    rad = 0.055 * (1 - u) + 0.004
    nose = torch.stack([0.20 + 0.14 * u, rad * torch.cos(phi), rad * torch.sin(phi)], dim=-1)

    xyz = torch.cat([body, nose], dim=0)
    n = xyz.shape[0]
    rgb = torch.cat(
        [
            torch.tensor(color_body).view(1, 3).expand(n_points, 3),
            torch.tensor(color_nose).view(1, 3).expand(n - n_points, 3),
        ],
        dim=0,
    )
    rgb = (rgb + torch.randn(n, 3, generator=gen) * 0.03).clamp(0, 1)
    quat = torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 4).expand(n, 4).clone()
    log_s = torch.full((n, 3), math.log(0.011))
    opa = torch.full((n, 1), 2.6)
    return xyz, quat, log_s, opa, rgb


def _make_box(center, size, n_points, color, gen):
    faces = []
    per_face = n_points // 6
    for axis in range(3):
        for sign in (-1.0, 1.0):
            uv = torch.rand(per_face, 2, generator=gen) * 2 - 1
            pts = torch.zeros(per_face, 3)
            others = [i for i in range(3) if i != axis]
            pts[:, axis] = sign * size[axis] / 2
            pts[:, others[0]] = uv[:, 0] * size[others[0]] / 2
            pts[:, others[1]] = uv[:, 1] * size[others[1]] / 2
            faces.append(pts)
    xyz = torch.cat(faces, dim=0) + center.view(1, 3)
    n = xyz.shape[0]
    rgb = (torch.tensor(color).view(1, 3).expand(n, 3) + torch.randn(n, 3, generator=gen) * 0.02).clamp(0, 1)
    quat = torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 4).expand(n, 4).clone()
    log_s = torch.full((n, 3), math.log(0.010))
    opa = torch.full((n, 1), 2.6)
    return xyz, quat, log_s, opa, rgb


def _cameras(n_cams, width, height, fov, radius):
    views, Ks = [], []
    up = torch.tensor([0.0, 1.0, 0.0])
    for i in range(n_cams):
        az = 2 * math.pi * i / n_cams
        elev = math.radians(12 + 26 * (i % 3) / 2)
        eye = torch.tensor(
            [
                radius * math.cos(elev) * math.cos(az),
                radius * math.sin(elev),
                radius * math.cos(elev) * math.sin(az),
            ]
        )
        views.append(look_at_viewmat(eye, torch.zeros(3), up))
        Ks.append(perspective_intrinsics(fov, width, height))
    return torch.stack(views), torch.stack(Ks)


def _assemble(name, traj, moving_obj_fn, device, n_cams=12, width=400, height=400, fov=50.0, seed=0):
    gen = torch.Generator().manual_seed(seed)
    static = _make_box(torch.tensor([-0.95, -0.6, 0.0]), (0.28, 0.28, 0.28), 1200, (0.65, 0.65, 0.68), gen)
    moving = moving_obj_fn(gen)

    xyz = torch.cat([static[0], moving[0]]).to(device)
    quat = torch.cat([static[1], moving[1]]).to(device)
    log_s = torch.cat([static[2], moving[2]]).to(device)
    opa = torch.cat([static[3], moving[3]]).to(device)
    rgb = torch.cat([static[4], moving[4]]).to(device)
    n_static = static[0].shape[0]
    obj_ids = torch.cat(
        [torch.zeros(n_static, dtype=torch.long), torch.ones(moving[0].shape[0], dtype=torch.long)]
    ).to(device)
    c0 = torch.stack([xyz[obj_ids == o].mean(dim=0) for o in range(2)]).to(device)
    viewmats, Ks = _cameras(n_cams, width, height, fov, 3.2)
    viewmats, Ks = viewmats.to(device), Ks.to(device)
    times = torch.linspace(0, 1, 48, device=device)
    return SceneData(name, xyz, quat, log_s, opa, rgb, obj_ids, c0, traj, viewmats, Ks, width, height, times)


# ----------------------------- trajectories --------------------------------
# each returns traj(t (T,)) -> (dpos (T,2,3), qdelta (T,2,4)); object 0 static.


def traj_orbit():
    def traj(t):
        def _raw(tv):
            ang = 2 * math.pi * tv
            return torch.stack([0.8 * torch.cos(ang), 0.15 * torch.sin(4 * ang), 0.8 * torch.sin(ang)], dim=-1)

        dpos = _raw(t) - _raw(torch.zeros_like(t))
        q = _axis_angle_quat(torch.tensor([0.0, 1.0, 0.0]), math.pi * t)
        return torch.stack([torch.zeros_like(dpos), dpos], dim=1), torch.stack([_identity_quat(t), q], dim=1)

    return traj


def traj_bounce(amplitude=0.75, n_bounces=3, drift=0.9):
    ax_x = torch.tensor([1.0, 0.0, 0.0])

    def traj(t):
        def _raw(tv):
            y = amplitude * torch.abs(torch.cos(math.pi * n_bounces * tv)) - 0.35
            return torch.stack([drift * (tv - 0.5), y, 0.2 * torch.sin(2 * math.pi * tv)], dim=-1)

        dpos = _raw(t) - _raw(torch.zeros_like(t))
        dy = (
            -amplitude
            * math.pi
            * n_bounces
            * torch.sin(math.pi * n_bounces * t)
            * torch.sign(torch.cos(math.pi * n_bounces * t))
        )
        pitch = 0.10 * torch.clamp(dy, -6.0, 6.0)
        q = _axis_angle_quat(ax_x, pitch)
        return torch.stack([torch.zeros_like(dpos), dpos], dim=1), torch.stack([_identity_quat(t), q], dim=1)

    return traj


def traj_staccato():
    ax_y = torch.tensor([0.0, 1.0, 0.0])

    def seg(tv, t0, t1):
        return _smoothstep(((tv - t0) / (t1 - t0)).clamp(0, 1))

    def traj(t):
        def _raw(tv):
            s1 = seg(tv, 0.25, 0.35)
            s2 = seg(tv, 0.60, 0.70)
            return torch.stack([0.85 * (s1 - s2), 0.1 * torch.sin(math.pi * tv), torch.zeros_like(tv)], dim=-1)

        dpos = _raw(t) - _raw(torch.zeros_like(t))
        yaw = math.pi * seg(t, 0.25, 0.35) - math.pi * seg(t, 0.60, 0.70)
        q = _axis_angle_quat(ax_y, yaw)
        return torch.stack([torch.zeros_like(dpos), dpos], dim=1), torch.stack([_identity_quat(t), q], dim=1)

    return traj


def traj_orientation_flip():
    def traj(t):
        def _raw(tv):
            return torch.stack(
                [torch.zeros_like(tv), 0.15 * torch.sin(2 * math.pi * tv), torch.zeros_like(tv)], dim=-1
            )

        dpos = _raw(t) - _raw(torch.zeros_like(t))
        axis = torch.stack(
            [torch.cos(2 * math.pi * t), torch.sin(2 * math.pi * t), 0.5 * torch.ones_like(t)], dim=-1
        )
        axis = axis / axis.norm(dim=-1, keepdim=True)
        theta = 2 * math.pi * (0.5 - 0.5 * torch.cos(4 * math.pi * t))
        half = (theta * 0.5).unsqueeze(-1)
        q = torch.cat([torch.cos(half), axis * torch.sin(half)], dim=-1)
        return torch.stack([torch.zeros_like(dpos), dpos], dim=1), torch.stack([_identity_quat(t), q], dim=1)

    return traj


def traj_wobble(freq=18.0):
    ax_z = torch.tensor([0.0, 0.0, 1.0])

    def traj(t):
        def _raw(tv):
            w = 2 * math.pi * freq * tv
            return torch.stack([0.5 * torch.sin(w), 0.5 * torch.sin(w + 0.7), 0.3 * torch.sin(w / 2)], dim=-1)

        dpos = _raw(t) - _raw(torch.zeros_like(t))
        q = _axis_angle_quat(ax_z, 0.8 * torch.sin(2 * math.pi * freq * t))
        return torch.stack([torch.zeros_like(dpos), dpos], dim=1), torch.stack([_identity_quat(t), q], dim=1)

    return traj


def traj_combo():
    axis = torch.tensor([1.0, 1.0, 1.0]) / math.sqrt(3)

    def traj(t):
        def _raw(tv):
            return torch.stack(
                [
                    0.7 * torch.sin(6 * math.pi * tv + 0.7854),
                    0.5 * torch.sin(4 * math.pi * tv),
                    0.4 * torch.sin(10 * math.pi * tv),
                ],
                dim=-1,
            )

        c = _raw(t)
        dpos = c - _raw(torch.zeros_like(t))
        q = _axis_angle_quat(axis, 8 * math.pi * t)
        return torch.stack([torch.zeros_like(dpos), dpos], dim=1), torch.stack([_identity_quat(t), q], dim=1)

    return traj


SCENES = {
    "orbit": ("orbit_smooth", traj_orbit),
    "bounce": ("bounce_snappy", traj_bounce),
    "staccato": ("staccato_snap", traj_staccato),
    "flip": ("orientation_flip", traj_orientation_flip),
    "wobble": ("highfreq_wobble", traj_wobble),
    "combo": ("chaos_combo", traj_combo),
}


def _euler_quat(yaw_deg, pitch_deg, roll_deg):
    cy, sy = math.cos(math.radians(yaw_deg) / 2), math.sin(math.radians(yaw_deg) / 2)
    cp, sp = math.cos(math.radians(pitch_deg) / 2), math.sin(math.radians(pitch_deg) / 2)
    cr, sr = math.cos(math.radians(roll_deg) / 2), math.sin(math.radians(roll_deg) / 2)
    return torch.tensor(
        [
            cr * cp * cy + sr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            sr * cp * cy - cr * sp * sy,
        ]
    )


def make_scene(key, device="cpu", n_moving_points=3000, seed=0):
    label, factory = SCENES[key]

    def moving(gen):
        xyz, _, log_s, opa, rgb = _make_craft(n_moving_points, (0.16, 0.62, 0.58), (0.88, 0.21, 0.19), gen)
        init_R = quat_to_rotmat(_euler_quat(30.0, 0.0, 15.0))
        xyz = xyz @ init_R.T
        quat = rotmat_to_quat(init_R).view(1, 4).expand(xyz.shape[0], 4).clone()
        return xyz, quat, log_s, opa, rgb

    return _assemble(label, factory(), moving, device=device, seed=seed)
