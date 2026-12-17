"""Paired statistical inference, multiplicity control, and MDE for LLM evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class PairedComparison:
    candidate: str
    baseline: str
    n_tasks: int
    candidate_acc: float
    baseline_acc: float
    diff_pp: float
    ci_lo_pp: float
    ci_hi_pp: float
    discordant_cand_wins: int
    discordant_base_wins: int
    p_value: float
    p_holm: float
    significant_holm: bool


def wilson_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (guaranteed within [0, 1])."""
    if n <= 0:
        raise ValueError("n must be positive")
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    lo = 0.0 if k == 0 else max(0.0, float(center - half))
    hi = 1.0 if k == n else min(1.0, float(center + half))
    return lo, hi


def mcnemar_test(cand_ok: np.ndarray, base_ok: np.ndarray) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on paired binary outcomes."""
    c = np.asarray(cand_ok, dtype=int)
    b = np.asarray(base_ok, dtype=int)
    if c.shape != b.shape:
        raise ValueError("Paired outcome arrays must have the same shape")
    b10 = int(np.sum((c == 1) & (b == 0)))
    b01 = int(np.sum((c == 0) & (b == 1)))
    discordant = b10 + b01
    if discordant == 0:
        return b10, b01, 1.0
    res = stats.binomtest(min(b10, b01), n=discordant, p=0.5, alternative="two-sided")
    return b10, b01, float(res.pvalue)


def paired_bootstrap_diff(
    cand_ok: np.ndarray,
    base_ok: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Paired percentile bootstrap CI for accuracy difference (candidate - baseline)."""
    diffs = np.asarray(cand_ok, dtype=float) - np.asarray(base_ok, dtype=float)
    n = len(diffs)
    if n == 0:
        raise ValueError("Empty outcome arrays")
    point = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return point, lo, hi


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return [float(x) for x in adjusted]


def paired_mde_pp(
    n_tasks: int,
    discordant_rate: float = 0.20,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """Minimum detectable paired accuracy lift (percentage points) for N evaluation tasks.

    Under paired evaluation, Var(diff_i) <= discordant_rate (since diff_i in {-1, 0, +1}),
    so the paired MDE is tighter than an unpaired two-sample calculation.
    """
    if n_tasks <= 0:
        raise ValueError("n_tasks must be positive")
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))
    se = np.sqrt(max(discordant_rate, 1e-6) / n_tasks)
    return float((z_alpha + z_beta) * se * 100.0)


def compare_systems_to_baseline(
    traces: pd.DataFrame,
    baseline_id: str,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> list[PairedComparison]:
    """Compare every candidate system against the baseline on matched task_ids."""
    pivot = traces.pivot(index="task_id", columns="system_id", values="is_correct")
    if baseline_id not in pivot.columns:
        raise ValueError(f"Baseline system '{baseline_id}' not found in traces")

    candidates = [col for col in pivot.columns if col != baseline_id]
    raw_rows: list[dict] = []
    p_values: list[float] = []

    base_vec = pivot[baseline_id].to_numpy(dtype=int)
    for i, cand in enumerate(candidates):
        cand_vec = pivot[cand].to_numpy(dtype=int)
        b10, b01, p_val = mcnemar_test(cand_vec, base_vec)
        diff, lo, hi = paired_bootstrap_diff(
            cand_vec, base_vec, n_boot=n_boot, alpha=alpha, seed=seed + i
        )
        raw_rows.append(
            {
                "candidate": cand,
                "baseline": baseline_id,
                "n_tasks": len(base_vec),
                "candidate_acc": float(cand_vec.mean()),
                "baseline_acc": float(base_vec.mean()),
                "diff_pp": diff * 100.0,
                "ci_lo_pp": lo * 100.0,
                "ci_hi_pp": hi * 100.0,
                "discordant_cand_wins": b10,
                "discordant_base_wins": b01,
                "p_value": p_val,
            }
        )
        p_values.append(p_val)

    adjusted = holm_bonferroni(p_values)
    results: list[PairedComparison] = []
    for row, p_adj in zip(raw_rows, adjusted):
        results.append(
            PairedComparison(
                **row,
                p_holm=p_adj,
                significant_holm=p_adj < alpha,
            )
        )
    results.sort(key=lambda r: r.diff_pp, reverse=True)
    return results
