import time

import torch


def param_count_mib(module):
    return sum(p.numel() for p in module.parameters()) * 4 / 1024 ** 2


@torch.no_grad()
def bench_motion_forward(module, xyz, times, warmup=10, iters=50):
    """Average deformation latency over a video of T frames.

    Mirrors SplineGS Table 3a methodology: each iteration renders the full
    deformation for every frame (all G Gaussians at each of T timestamps),
    the realistic per-video cost; reports per-frame and per-Gaussian-frame
    cost."""
    device = xyz.device
    G = xyz.shape[0]
    expanded = [t.view(1).expand(G) for t in times]

    def full_pass():
        for te in expanded:
            module(xyz, te)

    for _ in range(warmup):
        full_pass()
    if device.type == "cuda":
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
    else:
        start = time.perf_counter()
    for _ in range(iters):
        full_pass()
    if device.type == "cuda":
        end.record()
        torch.cuda.synchronize()
        elapsed_ms = start.elapsed_time(end) / iters
    else:
        elapsed_ms = (time.perf_counter() - start) * 1000 / iters
    n_queries = G * times.shape[0]
    return {
        "ms_per_video": elapsed_ms,
        "ms_per_frame": elapsed_ms / times.shape[0],
        "ns_per_gaussian_frame": elapsed_ms * 1e6 / n_queries,
        "n_queries": n_queries,
    }


def peak_mem_mib(fn):
    if not torch.cuda.is_available():
        fn()
        return None
    torch.cuda.reset_peak_memory_stats()
    fn()
    return torch.cuda.max_memory_allocated() / 1024 ** 2


def bench_all(methods, n_gaussians=100_000, n_times=48, device=None, seed=0):
    """Compare deformation latency + parameter footprint across methods."""
    from modules.motion import build_motion

    device = torch.device(device) if device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    torch.manual_seed(seed)
    results = {}
    for name in methods:
        module = build_motion(name, n_gaussians=n_gaussians).to(device).eval()
        xyz = torch.randn(n_gaussians, 3, device=device) * 0.5
        times = torch.linspace(0, 1, n_times, device=device)
        timing = bench_motion_forward(module, xyz, times)
        results[name] = {
            "params_mib": param_count_mib(module),
            **timing,
        }
        del module, xyz
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results
