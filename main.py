import argparse

import torch

from eval.bench import bench_all
from train import train_photometric, train_trajectory


def main():
    p = argparse.ArgumentParser(description="SplineGS vs 4DGS vs DeformableGS motion-formulation study")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("--scene", default="bounce", choices=["orbit", "bounce", "staccato", "flip", "wobble", "combo"])
        sp.add_argument("--method", default="spline",
                        choices=["spline", "hexplane", "mlp", "scgs", "adgs", "origs", "webspline"])
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--device", default=None)
        sp.add_argument("--out-dir", default="results")
        sp.add_argument("--tag", default=None)

    pt = sub.add_parser("traj", help="trajectory-regression mode (no renderer needed)")
    add_common(pt)
    pt.add_argument("--steps", type=int, default=20000)
    pt.add_argument("--batch", type=int, default=8192)
    pt.add_argument("--no-macp", action="store_true")
    pt.add_argument("--spline-init", default="tracks", choices=["tracks", "cold"])
    pt.add_argument("--override", nargs="*", default=[], help="key=value motion-module overrides")

    pp = sub.add_parser("photo", help="photometric mode (requires gsplat + CUDA)")
    add_common(pp)
    pp.add_argument("--iters", type=int, default=20000)
    pp.add_argument("--warmup", type=int, default=3000)
    pp.add_argument("--no-macp", action="store_true")
    pp.add_argument("--override", nargs="*", default=[])

    pb = sub.add_parser("bench", help="deformation latency / memory benchmark")
    pb.add_argument("--methods", nargs="+", default=["spline", "hexplane", "mlp"])
    pb.add_argument("--gaussians", type=int, default=100_000)
    pb.add_argument("--times", type=int, default=48)
    pb.add_argument("--out-dir", default="results")

    args = p.parse_args()
    overrides = dict(kv.split("=", 1) for kv in getattr(args, "override", []))
    overrides = {k: _coerce(v) for k, v in overrides.items()}
    device = getattr(args, "device", None) or ("cuda" if torch.cuda.is_available() else "cpu")

    if args.cmd == "traj":
        train_trajectory(
            args.scene, args.method, steps=args.steps, batch=args.batch,
            device=device, seed=args.seed, out_dir=args.out_dir,
            overrides=overrides, macp=not args.no_macp,
            spline_init=args.spline_init, tag=args.tag,
        )
    elif args.cmd == "photo":
        train_photometric(
            args.scene, args.method, iters=args.iters, warmup=args.warmup,
            device=device, seed=args.seed, out_dir=args.out_dir,
            overrides=overrides, macp=not args.no_macp, tag=args.tag,
        )
    elif args.cmd == "bench":
        import json

        res = bench_all(args.methods, n_gaussians=args.gaussians, n_times=args.times)
        import os

        os.makedirs(args.out_dir, exist_ok=True)
        with open(f"{args.out_dir}/bench__motion.json", "w") as f:
            json.dump(res, f, indent=2)
        print(json.dumps(res, indent=2))


def _coerce(v):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


if __name__ == "__main__":
    import torch

    main()
