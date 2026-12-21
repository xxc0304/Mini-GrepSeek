"""SHA-256 blind-evaluation unsealing and paired bootstrap significance testing.

Used in Mini-GrepSeek to verify anonymized LLM-as-a-Judge / human blind packets
against locked SHA-256 hashes before unsealing model identities, and to compute
10,000-resample paired bootstrap confidence intervals and two-sided p-values by qid.
"""

from __future__ import annotations

import collections
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable


@dataclass
class BlindLockRecord:
    """Integrity metadata recorded before unsealing a blind evaluation packet."""

    packet_sha256: str
    labels_sha256: str
    n_items: int


def compute_file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def paired_bootstrap_diff(
    values_a: Iterable[float],
    values_b: Iterable[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute paired mean difference (A - B), percentile CI, and two-sided bootstrap p-value.

    Args:
        values_a: Per-question metric values for system A (ordered by qid).
        values_b: Per-question metric values for system B (same qid order).
        n_resamples: Number of bootstrap resamples (default: 10,000).
        seed: PRNG seed for reproducibility.
        alpha: Significance level for the (1 - alpha) confidence interval.
    """
    a = list(values_a)
    b = list(values_b)
    if len(a) != len(b):
        raise ValueError(f"Length mismatch: len(a)={len(a)} != len(b)={len(b)}")
    if not a:
        raise ValueError("Input sequences must be non-empty")

    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    observed = sum(diffs) / n
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        boots.append(total / n)
    boots.sort()

    lo_idx = int((alpha / 2.0) * n_resamples)
    hi_idx = min(n_resamples - 1, int((1.0 - alpha / 2.0) * n_resamples))
    p_le = sum(1 for x in boots if x <= 0.0) / n_resamples
    p_ge = sum(1 for x in boots if x >= 0.0) / n_resamples
    p_two_sided = min(1.0, 2.0 * min(p_le, p_ge))

    return {
        "n": float(n),
        "mean_a": sum(a) / n,
        "mean_b": sum(b) / n,
        "diff": observed,
        "ci_low": boots[lo_idx],
        "ci_high": boots[hi_idx],
        "p_value": p_two_sided,
    }


def unseal_blind_evaluation(
    blind_labels: Iterable[dict[str, Any]],
    blind_key: dict[str, Any],
    *,
    metric_fns: dict[str, Callable[[dict[str, Any]], bool]] | None = None,
) -> dict[str, dict[str, float]]:
    """Aggregate locked blind judgments by model after mapping ``blind_id -> model``.

    Args:
        blind_labels: Sequence of dicts containing ``blind_id``, ``qid``,
            ``natural_final``, ``human_correct``, ``sufficient_evidence``, ``primary_hit``.
        blind_key: Mapping from ``blind_id`` to model name (str) or dict with ``"model"``.
        metric_fns: Optional custom boolean metric extractors.
    """
    if metric_fns is None:
        metric_fns = {
            "natural_final": lambda r: bool(r.get("natural_final")),
            "human_correct": lambda r: bool(r.get("human_correct")),
            "sufficient_evidence": lambda r: bool(r.get("sufficient_evidence")),
            "evidence_and_correct": lambda r: bool(r.get("human_correct") and r.get("sufficient_evidence")),
            "primary_hit": lambda r: bool(r.get("primary_hit")),
        }

    grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in blind_labels:
        bid = str(row["blind_id"])
        info = blind_key[bid]
        model = str(info["model"] if isinstance(info, dict) else info)
        grouped[model].append(row)

    summary: dict[str, dict[str, float]] = {}
    for model, rows in sorted(grouped.items()):
        n = len(rows)
        metrics: dict[str, float] = {"n": float(n)}
        for name, fn in metric_fns.items():
            metrics[name] = sum(1 for r in rows if fn(r)) / n if n else 0.0
        summary[model] = metrics
    return summary
