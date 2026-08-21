# SplineGS-empirical

A controlled empirical study of the three dynamic-Gaussian motion
parameterizations:

| Method | Motion model | Paper |
|---|---|---|
| **SplineGS** | per-Gaussian cubic Hermite spline (position), degree-1 quaternion polynomial (rotation), DCT basis (scale), MACP control-point pruning | Park et al., arXiv:2412.09982 |
| **4DGS** | multi-resolution HexPlane feature grid + tiny MLP decoder with position/rotation/scale heads | Wu et al., CVPR 2024 |
| **DeformableGS** | frequency-encoded MLP (8x256, skip at layer 4) with position/rotation/scale heads + annealed time noise | Yang et al., CVPR 2024 |

All three are implemented behind one shared interface (`modules/motion/`)
and evaluated inside one harness with a shared Gaussian cloud, renderer,
losses, densification and schedule — so the **only** variable is how
motion is parameterized.

## Research questions

- **H1 Orientation** — SplineGS models rotation as `q(t) = q0 + dq*t`
  (degree-1 polynomial on quaternion coefficients, Suppl. Eq. 21). How
  does that compare to learned rotation fields on scenes with fast or
  complex orientation changes?
- **H2 Fast / snappy / complex motion** — Hermite splines with
  central-difference tangents are C1-smooth by construction, and MACP can
  only *remove* control points. How do splines handle velocity
  discontinuities (bounces), snap-rest-snap motion, and near-Nyquist
  oscillations?
- **H3 Efficiency** — deformation latency, parameter/storage footprint,
  wall-clock cost.

## Headline results (trajectory mode, 20k steps, RTX 5080)

Position/rotation errors against **exact ground-truth rigid motion** —
a metric none of the three papers reports:

| scene | metric | SplineGS | 4DGS | DeformableGS |
|---|---|---:|---:|---:|
| orbit (smooth) | pos RMSE | 0.026 | **0.016** | 0.043 |
| bounce (C0 kinks) | pos RMSE | 0.072 | **0.051** | 0.055 |
| staccato (snap-rest) | pos RMSE | 0.039 | 0.036 | **0.025** |
| flip (orientation) | rot err | 65.2° | **0.65°** | 2.40° |
| wobble (high-freq) | pos RMSE | 0.381 | **0.032** | 0.035 |
| combo (fast+rot) | rot err | 87.0° | **0.50°** | 2.67° |

Efficiency (100k Gaussians, 48 frames; deformation query only):

| | SplineGS | 4DGS | DeformableGS |
|---|---:|---:|---:|
| latency (ns / Gaussian / frame) | **12.9** | 21.4 | 70.8 |
| motion-module storage (MiB) | 67.9 | 15.2 | **1.9** |

Interpretation:

1. **Rotation is SplineGS's structural weakness (H1).** The degree-1
   quaternion polynomial cannot represent even moderate orientation
   dynamics (65–87° error vs ~1–3° for field-based rotation heads).
2. **Snappy/high-frequency translation is hard for uniform-knot C1
   splines (H2)** — see `wobble` (near-Nyquist) and elevated velocity
   error on `bounce`; smooth scenes (`orbit`, `flip` position) are fine.
3. **Efficiency is real but two-sided (H3).** Spline deformation is the
   fastest to *evaluate* (matches SplineGS Table 3a ordering), but its
   storage scales O(G x Nc) per Gaussian, versus O(1)-size shared fields.

Plots in `results/plots/` after running `scripts/plot_results.py`.

## Setup (server)

Requires an NVIDIA GPU + CUDA toolkit (`nvcc`) for gsplat's JIT build,
Python >= 3.10.

```bash
# torch first, matching your CUDA driver, e.g.:
pip install torch --index-url https://download.pytorch.org/whl/cu128

pip install gsplat numpy tqdm imageio matplotlib
pip install lpips          # optional: LPIPS in photometric eval
pip install scipy          # optional: only used by plotting utilities

# gsplat compiles its CUDA backend on first use (~5-15 min) or installs a
# prebuilt wheel when your torch/CUDA combination matches, e.g.:
# pip install gsplat --index-url https://docs.gsplat.studio/whl/pt128cu126
```

Verify: `python -c "from gsplat import rasterization; print('ok')"`.

No dataset download is needed for the core study: scenes are procedurally
generated with exact ground-truth motion (`scenes/synthetic.py`).

### Optional real datasets (photometric mode)

```bash
mkdir -p data && pushd data
# D-NeRF synthetic video scenes (used by DeformableGS / 4DGS)
gdown --folder https://drive.google.com/drive/folders/1MUEg9TrwPeR2MmYIRWbmYBhUb8po0Ksv   # d-nerf.zip
unzip d-nerf.zip
popd
```

The NVIDIA dynamic dataset used by SplineGS is available from the authors'
project page; place it under `data/nvidia_dynamics/`. Real-data loaders are
not wired into the trainer yet (see Roadmap); the synthetic harness is the
primary instrument because ground-truth motion is required for H1/H2.

## Usage

Trajectory-regression mode (no renderer needed; fits each module directly
to GT trajectories/orientations and measures motion-recovery error):

```bash
python main.py traj --scene bounce --method spline    # also: hexplane mlp
# scenes: orbit bounce staccato flip wobble combo
# SplineGS-specific:
#   --spline-init tracks|cold   'tracks' = paper Eq. 6 LS init from observed
#                                tracks (GT tracks emulate CoTracker+UniDepth);
#                                'cold' = constant curves (measures how much
#                                the method depends on its motion priors)
#   --no-macp                   disable control-point pruning
#   --override key=value ...    any module kwarg, e.g. n_control_points=24
```

Photometric mode (full dynamic-GS pipeline; requires gsplat + CUDA):

```bash
python main.py photo --scene bounce --method hexplane --iters 20000
# shared pipeline: L1 + 0.2 D-SSIM, 3000-iter static warm-up, 3DGS-style
# densification, held-out cameras for eval; method-specific extras (MACP,
# AST, TV loss) stay enabled as published
```

Efficiency benchmark:

```bash
python main.py bench --methods spline hexplane mlp --gaussians 100000 --times 48
```

Full matrix + plots:

```bash
for s in orbit bounce staccato flip wobble combo; do
  for m in spline hexplane mlp; do
    python main.py traj --scene $s --method $m --steps 20000
  done
done
python scripts/plot_results.py
```

Tests (no GPU/renderer required):

```bash
PYTHONPATH=. python tests/test_all.py
```

## Design notes & faithfulness

Shared across methods (the controlled variables):

- Canonical Gaussian cloud + residual updates `x+dx, normalize(q+dq),
  log_s+dlog_s` (the convention all three papers share).
- Loss `(1-0.2)*L1 + 0.2*D-SSIM`, 3000-iter static warm-up then joint
  optimization, 3DGS-style clone/split/prune densification.
- One LR schedule (exp decay to 10%, mirroring 4DGS App. A.1) with
  per-method base LRs where the papers state them (4DGS planes
  1.6e-3 / decoder 1.6e-4; DeformableGS MLP 8e-4; SplineGS lr unstated in
  paper -> 1.6e-3).

Method-faithful details:

- SplineGS: cubic Hermite with central-difference tangents (Eq. 4),
  endpoint tangents one-sided (unstated in paper; keeps curve linear in
  control points so MACP refits are exact LS); rotation q(t)=q0+dq*t
  (Suppl. Eq. 21, n_q=1); scale via K=10 DCT-II coefficients (Suppl.
  Eq. 22) applied in log-scale space; MACP = exact ridge-LS refit with
  Nc-1 points every 100 iters after iter 4000, accept iff error < eps
  (Eqs. 7-8). eps default 1e-6 in scene units^2 (paper uses 1 px^2 in
  projected space; their Fig. 9 shows strong sensitivity).
- 4DGS: 6 plane pairs x {1,2} resolution (base 64), bilinear features
  concatenated -> tiny MLP -> three heads (Sec. 4.2, App. A.1); TV loss
  on grids.
- DeformableGS: PE(x, L=10) with stop-gradient + PE(t, L=6), 8x256 ReLU
  MLP with input re-concatenation at layer 5, three linear heads;
  annealing smooth training noise on encoded time (beta=0.1, tau=20000).

Known deviations (documented deliberately):

- Colors are per-Gaussian RGB, not SH (matte synthetic scenes; SH is
  orthogonal to the motion question).
- SplineGS's CoTracker/UniDepth prior is emulated by LS-fitting control
  points to ground-truth tracks (`--spline-init tracks`, paper Eq. 6 with
  oracle tracks). `--spline-init cold` quantifies prior-dependence.
- Densification split samples isotropically rather than along the full
  covariance; screen-size pruning omitted.
- All modules zero-init their final outputs so deltas start at exactly
  zero after warm-up.

## Repo layout

```
modules/motion/{spline_gs,hexplane_4dgs,mlp_deformable}.py   the three methods
modules/{gaussian_cloud,render,losses,utils}.py              shared harness
scenes/synthetic.py            six GT-trajectory scenes targeting H1/H2/H3
train.py                       trajectory + photometric trainers
eval/{metrics,bench}.py        PSNR/SSIM/LPIPS, traj RMSE, geodesic deg, latency
main.py                        CLI (traj / photo / bench)
tests/test_all.py              unit tests (spline math, MACP, quats, scenes)
scripts/plot_results.py        figures from results/*.json
thirdparty/                    the three papers (PDF)
```

## Roadmap

- Wire D-NeRF / NVIDIA-dynamic loaders into photometric mode
- Per-pixel projected-space MACP criterion (paper Eq. 8) using cameras
- SH colors + view-dependent effects for real scenes
- Multi-seed aggregation and confidence intervals in plots
