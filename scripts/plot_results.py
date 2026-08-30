import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHOD_LABELS = {
    "spline": "SplineGS",
    "hexplane": "4DGS",
    "mlp": "DeformableGS",
    "scgs": "SC-GS",
    "adgs": "AD-GS",
    "origs": "OriGS",
    "webspline": "WebSpline",
}
COLORS = {
    "spline": "#d62728",
    "hexplane": "#1f77b4",
    "mlp": "#2ca02c",
    "scgs": "#9467bd",
    "adgs": "#ff7f0e",
    "origs": "#8c564b",
    "webspline": "#17becf",
}
SCENE_ORDER = ["orbit", "bounce", "staccato", "flip", "wobble", "combo"]
SCENE_LABELS = {
    "orbit": "Orbit\n(smooth)",
    "bounce": "Bounce\n(C0 kinks)",
    "staccato": "Staccato\n(snap-rest)",
    "flip": "Flip\n(orientation)",
    "wobble": "Wobble\n(high-freq)",
    "combo": "Combo\n(fast+rot)",
}
METRICS = [
    ("pos_rmse", "Position RMSE (scene units)"),
    ("rot_deg_mean", "Rotation geodesic error (deg)"),
    ("vel_rmse", "Velocity RMSE (scene units/s)"),
]


def load_traj(results_dir):
    rows = {}
    for f in glob.glob(os.path.join(results_dir, "traj__*.json")):
        r = json.load(open(f))
        if r.get("tag") or "__lr" in f or "nomacp" in f or "eps" in os.path.basename(f):
            continue
        rows[(r["scene"], r["method"])] = r["metrics"]
    return rows


def bar_axis(ax, values_by_method, title, ylabel):
    methods = [m for m in ("spline", "webspline", "scgs", "adgs", "origs", "hexplane", "mlp") if m in values_by_method]
    x = range(len(SCENE_ORDER))
    width = 0.8 / max(len(methods), 1)
    for j, m in enumerate(methods):
        vals = [values_by_method[m].get(s, float("nan")) for s in SCENE_ORDER]
        ax.bar([xi + j * width for xi in x], vals, width, label=METHOD_LABELS[m], color=COLORS[m])
    ax.set_xticks([xi + 0.4 * width for xi in x])
    ax.set_xticklabels(SCENE_LABELS, fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(axis="y", alpha=0.3)


def main(results_dir="results"):
    rows = load_traj(results_dir)
    if not rows:
        print("no trajectory results found")
        return
    by_metric = {key: {} for key, _ in METRICS}
    for (scene, method), metrics in rows.items():
        for key, _ in METRICS:
            by_metric[key].setdefault(method, {})[scene] = metrics[key]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, (key, label) in zip(axes, METRICS):
        bar_axis(ax, by_metric[key], label.split("(")[0].strip(), label)
    axes[0].legend(fontsize=9)
    fig.suptitle("Motion-formulation errors vs ground truth (trajectory-regression mode)", fontsize=12)
    fig.tight_layout()
    out = os.path.join(results_dir, "plots", "traj_errors.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print("saved", out)

    bench_path = os.path.join(results_dir, "bench__motion.json")
    if os.path.exists(bench_path):
        bench = json.load(open(bench_path))
        fig2, axes2 = plt.subplots(1, 2, figsize=(10, 4))
        methods = [m for m in ("spline", "webspline", "scgs", "origs", "adgs", "hexplane", "mlp") if m in bench]
        vals = [bench[m]["ns_per_gaussian_frame"] for m in methods]
        axes2[0].bar([METHOD_LABELS[m] for m in methods], vals, color=[COLORS[m] for m in methods])
        axes2[0].set_ylabel("deformation latency (ns / Gaussian / frame)")
        axes2[0].grid(axis="y", alpha=0.3)
        vals = [bench[m]["params_mib"] for m in methods]
        axes2[1].bar([METHOD_LABELS[m] for m in methods], vals, color=[COLORS[m] for m in methods])
        axes2[1].set_ylabel("motion-module parameters (MiB @ 100k Gaussians)")
        axes2[1].grid(axis="y", alpha=0.3)
        fig2.tight_layout()
        out2 = os.path.join(results_dir, "plots", "bench_motion.png")
        fig2.savefig(out2, dpi=150)
        print("saved", out2)


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "results")
