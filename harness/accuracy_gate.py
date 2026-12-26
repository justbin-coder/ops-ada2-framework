"""Standardized dual-oracle accuracy gate for Ascend 950 operator replacement.

Computes max_abs, mean_abs, relative L2 norm, cosine similarity, and
``torch.testing.assert_close`` against community-grounded tolerance profiles
defined in ``configs/tolerances.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class AccuracyMetrics:
    max_abs: float
    mean_abs: float
    rel_l2: float
    cos_sim: float
    finite: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_abs": float(f"{self.max_abs:.3e}"),
            "mean_abs": float(f"{self.mean_abs:.3e}"),
            "rel_l2": float(f"{self.rel_l2:.3e}"),
            "cos_sim": round(self.cos_sim, 6),
            "finite": self.finite,
        }


def measure_accuracy(actual: torch.Tensor, expected: torch.Tensor) -> AccuracyMetrics:
    a = actual.detach().float().reshape(-1)
    e = expected.detach().float().reshape(-1)
    finite = bool(torch.isfinite(a).all().item() and torch.isfinite(e).all().item())
    diff = (a - e).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() else 0.0
    rel_l2 = float(
        (torch.linalg.vector_norm(a - e) / (torch.linalg.vector_norm(e) + 1e-12)).item()
    )
    cos_sim = float(
        torch.nn.functional.cosine_similarity(a.unsqueeze(0), e.unsqueeze(0)).item()
    )
    return AccuracyMetrics(
        max_abs=max_abs,
        mean_abs=mean_abs,
        rel_l2=rel_l2,
        cos_sim=cos_sim,
        finite=finite,
    )


def assert_accuracy_gate(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float = 3e-2,
    rtol: float = 3e-2,
    max_abs: float | None = None,
    mean_abs: float | None = None,
    rel_l2: float = 5e-2,
    min_cos_sim: float = 0.999,
    label: str = "tensor",
) -> AccuracyMetrics:
    metrics = measure_accuracy(actual, expected)
    if not metrics.finite:
        raise AssertionError(f"[{label}] Non-finite values detected: {metrics}")
    if max_abs is not None and metrics.max_abs >= max_abs:
        raise AssertionError(
            f"[{label}] max_abs={metrics.max_abs:.3e} >= limit {max_abs:.3e}"
        )
    if mean_abs is not None and metrics.mean_abs >= mean_abs:
        raise AssertionError(
            f"[{label}] mean_abs={metrics.mean_abs:.3e} >= limit {mean_abs:.3e}"
        )
    if metrics.rel_l2 >= rel_l2:
        raise AssertionError(
            f"[{label}] rel_l2={metrics.rel_l2:.3e} >= limit {rel_l2:.3e}"
        )
    if metrics.cos_sim < min_cos_sim:
        raise AssertionError(
            f"[{label}] cos_sim={metrics.cos_sim:.6f} < limit {min_cos_sim:.6f}"
        )
    torch.testing.assert_close(
        actual.detach().float(), expected.detach().float(), atol=atol, rtol=rtol
    )
    return metrics
