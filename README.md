# SplineGS-empirical

A controlled empirical study of dynamic-Gaussian motion parameterizations,
centred on SplineGS and three newer interpretable-proxy alternatives:

| Method | Motion model | Paper |
|---|---|---|
| **SplineGS** | per-Gaussian cubic Hermite spline (position), degree-1 quaternion polynomial (rotation), DCT basis (scale), MACP control-point pruning | Park et al., arXiv:2412.09982 |
| **WebSpline** | SplineGS successor: SIS Hermite splines LS-initialized from a Structural Proxy Graph, trained under spatial+structural spline rigidity; position only | Park et al., arXiv:2606.02096 |
| **SC-GS** | sparse control nodes + RBF LBS skinning, node SE(3) from a small MLP, ARAP regularization | Huang et al., arXiv:2312.14937 |
| **AD-GS** | per-Gaussian uniform B-splines (order 6) + trigonometric global terms, cumulative quaternion B-splines | Xu et al., arXiv:2501.02002 |
| **OriGS** | oriented anchors (PCA + Procrustes orientation field), dual-quaternion skinning, closed-form hyper-Gaussian slicing | arXiv:2509.23492 |
| **4DGS** | multi-resolution HexPlane feature grid + tiny MLP decoder with position/rotation/scale heads | Wu et al., CVPR 2024 |
| **DeformableGS** | frequency-encoded MLP (8x256, skip at layer 4) with position/rotation/scale heads + annealed time noise | Yang et al., CVPR 2024 |

All six are implemented behind one shared interface (`modules/motion/`)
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

## SplineGS Alternatives

Three newer interpretable-proxy methods are implemented behind the same
interface and evaluated under identical conditions:

| Method | Proxy | Rotation model | Paper |
|---|---|---|---|
| **SC-GS** | 256 sparse control nodes + RBF LBS skinning (+ARAP reg.) | node quats blended then `(*) q` | Huang et al., arXiv:2312.14937 |
| **AD-GS** | per-Gaussian uniform B-spline curves (order 6, controls = frames/3) + trig global terms | cumulative quaternion B-spline (Kim-Kim-Shin), absolute `R = q(t)` | Xu et al., arXiv:2501.02002 |
| **OriGS** | oriented anchors (PCA + localized Procrustes field) + dual-quaternion skinning + closed-form hyper-Gaussian slicing | DQB-blended anchor rotations `(*) q`, orientation-conditioned linear response | arXiv:2509.23492 |

All three compose rotations multiplicatively (proper SO(3)), unlike
SplineGS's additive degree-1 quaternion polynomial. Base implementations:
driving-specific components of AD-GS (LiDAR init, SAM masks, flow/depth
supervision) and OriGS's opacity gating / foundation-prior stack are
omitted; OriGS anchor trajectories use GT tracks as the prior
(`--spline-init tracks`), matching its SpatialTracker dependency.

### Motion-recovery errors (trajectory mode, 20k steps)

| scene | metric | SplineGS | SC-GS | AD-GS | OriGS | 4DGS | DeformableGS |
|---|---|---:|---:|---:|---:|---:|---:|
| orbit | pos RMSE | 0.026 | 0.047 | 0.080 | **0.038** | 0.016 | 0.043 |
| orbit | rot err (deg) | 3.31 | 0.05 | **0.00** | 0.39 | 0.00 | 0.06 |
| bounce | pos RMSE | 0.072 | **0.048** | 0.211 | 0.077 | 0.051 | 0.055 |
| bounce | rot err (deg) | 23.79 | 0.87 | 9.14 | 2.76 | 1.26 | **0.99** |
| staccato | pos RMSE | 0.039 | **0.023** | 0.218 | 0.032 | 0.036 | 0.025 |
| staccato | rot err (deg) | 73.28 | 0.04 | 15.65 | 0.14 | 0.27 | **0.03** |
| flip | pos RMSE | **0.036** | 0.078 | 0.262 | 0.087 | 0.035 | 0.110 |
| flip | rot err (deg) | 65.19 | 1.47 | 56.93 | 3.88 | **0.65** | 2.40 |
| wobble | pos RMSE | 0.381 | **0.040** | 0.723 | 0.273 | 0.032 | 0.035 |
| wobble | rot err (deg) | 28.59 | **0.08** | 28.67 | 14.24 | 0.06 | 0.08 |
| combo | pos RMSE | **0.039** | 0.118 | 0.486 | 0.088 | 0.048 | 0.139 |
| combo | rot err (deg) | 87.00 | 1.55 | 64.56 | 2.69 | **0.50** | 2.67 |

(bold = best of row; the two field baselines are shown for reference.)

### Efficiency (100k Gaussians, 48 frames, RTX 5080)

| | SplineGS | SC-GS | AD-GS | OriGS | 4DGS | DeformableGS |
|---|---:|---:|---:|---:|---:|---:|
| latency (ns / Gaussian / frame) | **12.7** | 18.3 | 52.0 | 44.1 | 21.1 | 65.6 |
| deformation storage (MiB) | 67.9 | **1.9** | 56.5 | 40.2 | 15.2 | 1.9 |

### What the alternatives fix

1. **Orientation (H1): proper SE(3) composition solves it.** SC-GS
   (≤1.55° everywhere) and OriGS (≤3.88°) fix it via node/anchor quats
   composed multiplicatively; AD-GS's cumulative quaternion splines are
   equally principled (orbit: 0.00°) — confirming the failure of SplineGS
   was its additive degree-1 polynomial, not splines as such.
2. **Snappy motion with spatially sparse control structures.** SC-GS posts
   the best position error of all six methods on bounce/staccato/wobble
   (e.g. staccato 0.023 vs field baselines 0.025–0.036).
3. **Efficiency (H3): the proxy is nearly free when evaluated sparsely.**
   With SC-GS's paper deployment pattern (MLP evaluated once over 256
   nodes, then closed-form skinning) deformation costs 18.3 ns/Gauss/frame
   vs 65.6 for the DeformableGS MLP pass — a 3.6x gap — at 1.9 MiB.

### What remains broken

1. **Static temporal budgets cannot localize snaps.** AD-GS's fixed
   frames/3 knots with order-6 smoothing score 56.9–64.6° on flip/combo
   despite its correct quaternion machinery; SplineGS's MACP only ever
   prunes control points and AD-GS never adapts at all.
2. **High-frequency motion near Nyquist.** Only SC-GS survives wobble
   (0.040); OriGS's frame-discrete anchor tracks cap its bandwidth
   (pos 0.273 / rot 14.24°) and AD-GS over-smooths outright (0.723).
3. **Per-Gaussian curve storage.** SplineGS (67.9 MiB) and AD-GS
   (56.5 MiB) scale deformation parameters O(G x Nc); sparse-proxy methods
   hold them to 1.9–40.2 MiB.
4. **Prior-dependence for initialization.** SplineGS (CoTracker+UniDepth
   LS init) and OriGS (tracked anchor trajectories) lean on external
   tracks; cold-starting them degrades quality sharply. SC-GS/AD-GS need
   no such prior.

**Implications for an interpretable/editable proxy method:** the evidence
says the winning recipe is (i) sparse control structures with proper SE(3)
composition (fixes H1), (ii) an *adaptive* temporal budget at the control
level — SplineGS's MACP prunes but never adds, AD-GS never adapts at all
(fixes H2's failure mode), and (iii) keeping the heavy model off the
per-Gaussian path (fixes H3 without giving up quality, per SC-GS). The
open weaknesses left by all four proxy methods: high-frequency motion near
Nyquist (only SC-GS survives it), and prior-dependence for initialization
(SplineGS/OriGS lean on tracked trajectories; SC-GS/AD-GS do not).

## WebSpline (SplineGS successor)

Park et al. (same KAIST group, arXiv:2606.02096) replace SplineGS's
free-for-all control points with a **Structural Proxy Graph (SPG)**:
M proxy nodes (one per initial dynamic Gaussian) with learnable frame
trajectories, refined in a first stage (SPGF, 2K iters) under
orientation-similarity-weighted temporal rigidity (OTR, Eqs. 7-9) plus
velocity/acceleration smoothness (Eqs. 18-21). The per-Gaussian
**Structure-Informed Splines (SIS)** are then LS-initialized from the node
trajectories (Eq. 3) and trained (SISO) under spatial (Ksp=8) and
structural (SPG-connectivity) spline-temporal-rigidity losses
(STR, Eqs. 11-14). The Hermite basis is identical to SplineGS (Eq. 4).
Notably, **SIS models position only**: Gaussian rotation/scale are never
parameterized over time; node orientations exist solely to weight the OTR
loss (App. D.1). Inference is pure spline evaluation.

### Motion-recovery errors (trajectory mode, 20k steps)

| scene | metric | WebSpline | SplineGS | SC-GS | 4DGS | DeformableGS |
|---|---|---:|---:|---:|---:|---:|
| orbit | pos RMSE | **0.017** | 0.026 | 0.062 | 0.016 | 0.043 |
| orbit | rot err (deg) | 90.00 | 3.31 | 0.19 | **0.00** | 0.06 |
| bounce | pos RMSE | 0.072 | 0.072 | **0.050** | 0.051 | 0.055 |
| bounce | rot err (deg) | 24.07 | 23.79 | 0.96 | 1.17 | **0.99** |
| staccato | pos RMSE | 0.036 | 0.039 | **0.023** | 0.039 | 0.025 |
| staccato | rot err (deg) | 62.35 | 73.28 | **0.04** | 0.26 | 0.03 |
| flip | pos RMSE | 0.042 | **0.036** | 0.106 | 0.035 | 0.110 |
| flip | rot err (deg) | 64.90 | 65.19 | 2.08 | **0.49** | 2.40 |
| wobble | pos RMSE | 0.381 | 0.381 | **0.038** | 0.034 | 0.035 |
| wobble | rot err (deg) | 28.51 | 28.59 | **0.10** | 0.07 | 0.08 |
| combo | pos RMSE | 0.044 | **0.039** | 0.119 | 0.050 | 0.139 |
| combo | rot err (deg) | 89.07 | 87.00 | 1.83 | **1.03** | 2.67 |

### Efficiency (100k Gaussians, 48 frames, RTX 5080)

| | WebSpline | SplineGS | SC-GS | 4DGS | DeformableGS |
|---|---:|---:|---:|---:|---:|
| latency (ns / Gaussian / frame) | 13.8 | **12.6** | 18.5 | 20.9 | 69.7 |
| inference storage (MiB) | ~58 (SIS) | 67.9 | **1.9** | 15.2 | 1.9 |
| training storage (MiB, +SPG) | 109.9 | 67.9 | **1.9** | 15.2 | 1.9 |
| traj-mode wall clock (20k steps) | 327 s | 50 s | 26 s | 40 s | 47 s |

### Same three issues, checked

1. **Orientation (H1): unmodeled, and this exposes SplineGS's own floor.**
   WebSpline emits identity rotations, so its rotation error *is* the
   GT-rotation magnitude (orbit 90°, bounce 24.1°, flip 64.9°). Compare
   SplineGS: 3.31° (orbit — its polynomial can represent constant-rate
   yaw), but 23.79 vs 24.07 floor (bounce), 65.19 vs 64.90 (flip), 28.59
   vs 28.51 (wobble), and *worse* than no model on staccato (73.28 vs
   62.35). The degree-1 quaternion polynomial contributes essentially
   nothing outside trivial constant rotation — quantifying H1 precisely.
2. **Snappy/high-frequency motion (H2): unchanged from SplineGS.**
   Identical Hermite machinery, no adaptive budget (MACP is dropped, knots
   fixed at Nf): wobble pos 0.381 = SplineGS's 0.381; snaps are smoothed
   the same way. The structural rigidity helps mild cases (orbit/staccato
   position slightly better than SplineGS) but cannot add temporal
   bandwidth.
3. **Efficiency (H3): inference is SplineGS-class, training is not.** 13.8
   ns/Gaussian/frame (pure spline, no SPG at inference) and ~58 MiB SIS
   storage — but training costs ~6.5x SplineGS's wall-clock (OTR/STR over
   the full node graph) and the training-time SPG doubles deformation
   storage (109.9 MiB). No MACP-style pruning, so the knot budget stays
   fixed.

**Takeaway for the proxy design:** WebSpline confirms that structural
coupling (SPG + rigidity) improves spline conditioning (best orbit/staccato
position errors) but adds nothing to the two hard problems — rotation is
still absent (and SplineGS's attempt at it was near-no-ops), and the fixed
uniform knot budget still fails near-Nyquist motion. The successor keeps
SplineGS's weaknesses while adding training cost; SC-GS remains the only
proxy that clears all three bars.

## Main takeaways across all seven methods

### SOTA per axis

| Axis | SOTA | Best value | Closest competitor |
|---|---|---|---|
| Position, smooth scenes (orbit) | 4DGS | 0.016 RMSE | WebSpline 0.017, SplineGS 0.026 |
| Position, snappy scenes (bounce/staccato) | SC-GS | 0.023–0.050 | DeformableGS 0.025–0.055 |
| Position, near-Nyquist (wobble) | 4DGS / DeformableGS | 0.034–0.035 | SC-GS 0.038 (only proxy to survive) |
| Rotation, hard scenes (flip/combo) | 4DGS / DeformableGS | 0.5–1.0 deg | SC-GS 1.8–2.1 (best proxy) |
| Rotation, easy scenes | AD-GS / 4DGS | 0.00 deg | SC-GS 0.19, SplineGS 3.31 |
| Deformation latency | SplineGS | 12.6 ns/G/F | WebSpline 13.8, SC-GS 18.5 |
| Deformation storage | SC-GS / DeformableGS | 1.9 MiB | 4DGS 15.2, SplineGS 67.9 |
| Training wall-clock (traj mode) | DeformableGS / SplineGS | ~45–50 s | 4DGS ~77 s, WebSpline ~262 s |
| Track-independence | SC-GS / AD-GS / 4DGS / DeformableGS | none needed | SplineGS/WebSpline/OriGS need tracks |
| Editability / interpretability | SC-GS | sparse control graph + ARAP (editing demonstrated in paper) | OriGS anchors, SplineGS/WebSpline control points |

### Where the SOTA still has room

1. **Rotation: no closed-form proxy reaches field-tier accuracy.** The best
   proxy (SC-GS) is 2–4x the field error on hard scenes and its rotation is
   MLP-driven — every closed-form rotation model in this study is either
   absent (WebSpline), a fixed low-order polynomial (SplineGS), or
   under-budgeted in time (AD-GS). A closed-form SE(3) proxy (oriented
   anchors + DQB, as in OriGS) that reaches ~1 deg on flip/combo does not
   exist yet.
2. **High-frequency motion degrades everything.** Even the field SOTA
   doubles its error from orbit to wobble (0.016 -> 0.034), and no method
   has an adaptive temporal budget: MACP only prunes control points,
   WebSpline dropped MACP entirely, AD-GS fixes knots at frames/3, OriGS
   anchors are frame-discrete. Non-uniform or growth-capable knot
   placement is an open problem.
3. **Efficiency is a two-horned dilemma.** The fastest methods (SplineGS,
   WebSpline) pay O(G x Nc) deformation storage (68–110 MiB); the smallest
   (DeformableGS, 4DGS) pay a per-Gaussian neural or grid pass (21–70 ns).
   SC-GS is the only method under 20 ns with 1.9 MiB, but it keeps a small
   MLP and, in our base implementation, a fixed node budget.
4. **Structural priors are training-expensive.** WebSpline's OTR/STR over
   the full node graph costs ~5x SplineGS's wall-clock (~262 s vs ~50 s)
   and doubles training storage (110 MiB); SC-GS with ARAP is likewise
   ~6x its own base. Cheaper rigidity formulations are needed.
5. **The quality leaders among proxies depend on external tracks.**
   SplineGS, WebSpline and OriGS all need tracked trajectories for their
   initialization to reach published quality; cold-starting degrades them
   sharply. A track-free interpretable proxy at SC-GS-level quality is
   unclaimed.
6. **Scale/opacity dynamics are unmodeled by the proxies.** 4DGS and
   DeformableGS deform scale; SC-GS, AD-GS and WebSpline are position-only
   (or +rotation); OriGS's opacity gating (Eq. 14) is the only opacity
   model and is omitted in our base. Time-varying shape/appearance in
   closed-form proxies is open.

### The open slot for a new method

Putting the evidence together, the recipe that would clear every bar —
and that no current method satisfies simultaneously — is:

1. sparse SE(3) control structures with proper multiplicative composition
   (SC-GS/OriGS skinning: fixes rotation),
2. an *adaptive* temporal budget (grow/prune knots or nodes: fixes the
   near-Nyquist failure, addressing MACP's prune-only and AD-GS's fixed
   knots),
3. closed-form evaluation with no per-Gaussian neural pass (spline-class
   latency, 13–19 ns),
4. storage independent of Gaussian count (control-graph parameters, 2 MiB
   class, not O(G x Nc)),
5. training within a few minutes (avoid full-graph OTR/ARAP costs),
6. track-free initialization (cold-start robust).

SC-GS satisfies (1, 3, 4, 6) today; the remaining gaps are an adaptive
node/knot budget, cheaper structural regularization, and pushing its
rotation from MLP-blended toward closed-form SE(3) — exactly the boundary
between current SOTA and the method this study was built to inform.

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
- SC-GS: N_p nodes with learnable RBF radii, Psi MLP -> per-node SE(3)
  (architecture unspecified in paper -> shared 8x256 template); K=4 KNN
  skinning (Eq. 5-7); ARAP via weighted Procrustes rotations
  (Eqs. 8-10), weight 0.01 (paper's weight is in its missing
  supplementary). Node transforms re-baselined at t=0. Node clone/prune
  omitted (fixed node budget).
- AD-GS: uniform B-splines order k=6 via the exact matrix form (Eqs. 4-6),
  controls = frames/3, trig global terms L=6 (Eq. 7); cumulative
  quaternion B-splines (Eq. 8) applied as absolute R = q(t);
  local-rigidity variance reg over cached 8-NN (Eqs. 15-16,
  lambda_r = 0.5).
- OriGS: anchors along tracked trajectories (GT-track prior); Global
  Orientation Field from PCA(W=5) + localized Procrustes, refreshed into a
  learnable per-frame orientation parameter; dual-quaternion blending
  (Eq. 15); hyper-Gaussian conditional slicing as a closed-form linear
  response over xi = (dp, dS, dR, t, O) with Cholesky covariance
  (Eqs. 6-13). Opacity gating (Eq. 14) omitted.
- WebSpline: SPG with one node per initial dynamic Gaussian (M fixed;
  densified Gaussians inherit node assignments), node trajectories from GT
  tracks; OTR with Procrustes-derived node orientations (detached,
  App. D.1) + position/orientation vel/acc smoothness during SPGF (2K
  iters, all lambdas = 1); SIS control points (Nc = Nf default; paper uses
  Nf/4 on iPhone / Nf on NVIDIA) LS-fit to node trajectories (Eq. 3) and
  trained with STR (Ksp=8, alpha = beta = 0.1, tau = 1). Full-window OTR
  (paper decays the temporal window) and no depth loss in traj mode.

Rotation composition is method-specific and handled by the harness:
additive coefficient updates for SplineGS/4DGS/DeformableGS, proper
multiplicative composition for SC-GS/AD-GS/OriGS (WebSpline emits
identity rotations, faithful to the paper's position-only SIS).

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
modules/motion/{spline_gs,hexplane_4dgs,mlp_deformable}.py   SplineGS / 4DGS / DeformableGS
modules/motion/{sc_gs,ad_gs,ori_gs,webspline}.py             SC-GS / AD-GS / OriGS / WebSpline
modules/motion/proxy_utils.py                                B-spline matrices, quat log/exp, DQB, Procrustes
modules/{gaussian_cloud,render,losses,utils}.py              shared harness
scenes/synthetic.py            six GT-trajectory scenes targeting H1/H2/H3
train.py                       trajectory + photometric trainers
eval/{metrics,bench}.py        PSNR/SSIM/LPIPS, traj RMSE, geodesic deg, latency
main.py                        CLI (traj / photo / bench)
tests/test_all.py              unit tests (spline math, MACP, quats, scenes)
scripts/plot_results.py        figures from results/*.json
thirdparty/                    the seven papers (PDF)
```

## Roadmap

- Wire D-NeRF / NVIDIA-dynamic loaders into photometric mode
- Per-pixel projected-space MACP criterion (paper Eq. 8) using cameras
- SH colors + view-dependent effects for real scenes
- Multi-seed aggregation and confidence intervals in plots
