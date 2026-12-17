"""LLM-as-a-Judge reliability audit: Cohen's kappa, position bias, and Rogan-Gladen calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class JudgeAudit:
    n_gold: int
    raw_judge_rate: float
    true_gold_rate: float
    calibrated_rate: float
    calibrated_ci_lo: float
    calibrated_ci_hi: float
    sensitivity_q1: float
    specificity_q0: float
    cohens_kappa: float
    position_flip_rate: float


def cohens_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute binary Cohen's kappa between human gold labels and LLM judge labels."""
    t = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    if len(t) == 0 or t.shape != p.shape:
        raise ValueError("Invalid label arrays for Cohen's kappa")
    po = float(np.mean(t == p))
    p_yes = float(np.mean(t == 1) * np.mean(p == 1))
    p_no = float(np.mean(t == 0) * np.mean(p == 0))
    pe = p_yes + p_no
    if np.isclose(1.0 - pe, 0.0):
        return 1.0 if np.isclose(po, 1.0) else 0.0
    return float((po - pe) / (1.0 - pe))


def rogan_gladen(raw_rate: float, sensitivity: float, specificity: float) -> float:
    """Rogan-Gladen bias-corrected prevalence estimator clipped to [0, 1]."""
    denom = sensitivity + specificity - 1.0
    if denom <= 1e-6:
        raise ValueError("Judge is no better than random (sensitivity + specificity <= 1)")
    est = (raw_rate + specificity - 1.0) / denom
    return float(np.clip(est, 0.0, 1.0))


def audit_judge(
    judge_df: pd.DataFrame,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> JudgeAudit:
    """Audit an LLM judge against human gold labels and A/B swap records.

    Expected columns in judge_df:
      * human_label (0/1)
      * judge_label_ab (0/1)
      * judge_label_ba (0/1)  -- swapped order evaluation
    """
    y_true = judge_df["human_label"].to_numpy(dtype=int)
    y_ab = judge_df["judge_label_ab"].to_numpy(dtype=int)
    y_ba = judge_df["judge_label_ba"].to_numpy(dtype=int)

    n = len(y_true)
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    if not np.any(pos_mask) or not np.any(neg_mask):
        raise ValueError("Gold set must contain both positive and negative examples")

    q1 = float(np.mean(y_ab[pos_mask] == 1))
    q0 = float(np.mean(y_ab[neg_mask] == 0))
    raw_rate = float(np.mean(y_ab))
    true_rate = float(np.mean(y_true))
    cal_rate = rogan_gladen(raw_rate, q1, q0)
    kappa = cohens_kappa(y_true, y_ab)
    flip_rate = float(np.mean(y_ab != y_ba))

    rng = np.random.default_rng(seed)
    boot_vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_ab[idx]
        if not np.any(yt == 1) or not np.any(yt == 0):
            continue
        bq1 = float(np.mean(yp[yt == 1] == 1))
        bq0 = float(np.mean(yp[yt == 0] == 0))
        if bq1 + bq0 - 1.0 <= 0.05:
            continue
        boot_vals.append(rogan_gladen(float(np.mean(yp)), bq1, bq0))

    ci_lo = float(np.quantile(boot_vals, alpha / 2.0))
    ci_hi = float(np.quantile(boot_vals, 1.0 - alpha / 2.0))

    return JudgeAudit(
        n_gold=n,
        raw_judge_rate=raw_rate,
        true_gold_rate=true_rate,
        calibrated_rate=cal_rate,
        calibrated_ci_lo=ci_lo,
        calibrated_ci_hi=ci_hi,
        sensitivity_q1=q1,
        specificity_q0=q0,
        cohens_kappa=kappa,
        position_flip_rate=flip_rate,
    )
