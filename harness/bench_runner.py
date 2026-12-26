"""Reusable Ascend 950 microbenchmark runner (L2 Cache Flush + P50 + ACLGraph).

Matches SGLang's official KDA benchmark protocol:
  - 256 MB L2 cache flush before each timed kernel in Eager mode
  - 21 independent trials -> P50 (median) + IQR (P75 - P25) in microseconds
  - ACLGraph (``torch.npu.NPUGraph``) steady-state replay P50 timing
"""

from __future__ import annotations

import statistics
from typing import Callable

import torch


def _summarize(samples_us: list[float]) -> dict[str, float]:
    ordered = sorted(samples_us)
    p50 = statistics.median(ordered)
    q25 = ordered[len(ordered) // 4]
    q75 = ordered[(3 * len(ordered)) // 4]
    return {
        "p50_us": round(p50, 2),
        "iqr_us": round(q75 - q25, 2),
        "min_us": round(ordered[0], 2),
        "max_us": round(ordered[-1], 2),
    }


def bench_eager_l2_flush(
    fn: Callable[[], object],
    *,
    l2_flush_mb: int = 256,
    warmup: int = 10,
    trials: int = 21,
    iters: int = 5,
    device: str = "npu",
) -> dict[str, float]:
    flush_buf = torch.empty((l2_flush_mb * 1024 * 1024 // 4,), dtype=torch.int32, device=device)
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()

    samples: list[float] = []
    for _ in range(trials):
        total_us = 0.0
        for _ in range(iters):
            flush_buf.zero_()
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.npu.synchronize()
            total_us += start.elapsed_time(end) * 1000.0
        samples.append(total_us / iters)
    return _summarize(samples)


def bench_aclgraph_replay(
    fn: Callable[[], object],
    *,
    warmup: int = 10,
    trials: int = 21,
    iters: int = 30,
) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fn()
    for _ in range(warmup):
        graph.replay()
    torch.npu.synchronize()

    samples: list[float] = []
    for _ in range(trials):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        torch.npu.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / iters)
    return _summarize(samples)
