"""Latency & throughput profiler for PyTorch detectors (warmup + N-iteration percentiles)."""

from __future__ import annotations

import time
from typing import Dict, List

import torch

from .metrics import compute_latency_percentiles


@torch.inference_mode()
def profile_model_latency(
    model: torch.nn.Module,
    image_size: tuple[int, int] = (384, 640),
    device: str = "cpu",
    warmup_iters: int = 3,
    measure_iters: int = 15,
) -> Dict[str, float]:
    """Run warmup + timed forward passes returning p50/p95/p99 latency and FPS."""
    dev = torch.device(device)
    model = model.to(dev).eval()
    h, w = image_size
    dummy = [torch.rand(3, h, w, device=dev)]

    for _ in range(warmup_iters):
        _ = model(dummy)
        if dev.type == "cuda":
            torch.cuda.synchronize()

    latencies: List[float] = []
    for _ in range(measure_iters):
        t0 = time.perf_counter()
        _ = model(dummy)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

    stats = compute_latency_percentiles(latencies)
    import numpy as np

    p99 = round(float(np.percentile(np.asarray(latencies), 99)), 2) if latencies else 0.0
    fps = round(1000.0 / max(1e-6, stats["mean_ms"]), 2)
    return {**stats, "p99_ms": p99, "fps": fps, "iters": measure_iters}
