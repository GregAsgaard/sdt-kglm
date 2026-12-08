"""
sdt_kglm_evaluator.py
Decoupling Discriminative Integrity from Strategic Bias in Frontier AI Systems:
A Signal Detection and Kronecker-GLM Framework for Alignment Auditing and
Computing Efficiency.

Author: Gregory L. Asgaard, PhD | Asgaard Paths LLC
License: Apache License, Version 2.0 (see LICENSE.md)

Supraliminal Classic Affective Priming (CAP) Paradigm & Multivariate KGLM Pipeline.
Mathematical formulation follows Winer, Brown, & Michels (1991), Statistical
Principles in Experimental Design (3rd ed., Ch. 7), O'Brien & Kaiser (1985),
Psychological Bulletin, 97(2), 316-333, and Hautus (1995) log-linear
regularization.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def compute_sdt_metrics(
    hits: np.ndarray,
    misses: np.ndarray,
    false_alarms: np.ndarray,
    correct_rejections: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes Gaussian Signal Detection Theory discrimination (d') and
    criterion bias (c) using the Hautus (1995) log-linear correction to
    prevent infinite probit values at boundary rates (0 or 1).
    """
    hits_arr = np.asarray(hits, dtype=float)
    misses_arr = np.asarray(misses, dtype=float)
    fa_arr = np.asarray(false_alarms, dtype=float)
    cr_arr = np.asarray(correct_rejections, dtype=float)

    h_adj = (hits_arr + 0.5) / (hits_arr + misses_arr + 1.0)
    fa_adj = (fa_arr + 0.5) / (fa_arr + cr_arr + 1.0)

    z_h = stats.norm.ppf(h_adj)
    z_fa = stats.norm.ppf(fa_adj)

    d_prime = z_h - z_fa
    criterion_c = -0.5 * (z_h + z_fa)
    return d_prime, criterion_c


def compute_greenhouse_geisser_epsilon(residuals: np.ndarray) -> float:
    """
    Computes Greenhouse-Geisser epsilon (eps_hat) from within-subject
    residual matrix E (shape: N x k) using orthonormal Helmert contrasts.
    """
    arr = np.asarray(residuals, dtype=float)
    if arr.ndim != 2:
        raise ValueError("residuals must be a 2D array of shape (N, k).")
    n_obs, n_cond = arr.shape
    if n_cond <= 2:
        return 1.0
    if n_obs < 2:
        raise ValueError("At least N >= 2 observations required for covariance estimation.")

    helmert = np.zeros((n_cond, n_cond - 1), dtype=float)
    for j in range(n_cond - 1):
        helmert[: j + 1, j] = 1.0
        helmert[j + 1, j] = -(j + 1)
        helmert[:, j] /= np.linalg.norm(helmert[:, j])

    s_orth = np.atleast_2d(np.cov(arr @ helmert, rowvar=False))
    trace_s = float(np.trace(s_orth))
    trace_s2 = float(np.trace(s_orth @ s_orth))

    if trace_s2 <= 0.0:
        return 1.0

    eps_hat = (trace_s ** 2) / ((n_cond - 1) * trace_s2)
    return float(np.clip(eps_hat, 1.0 / (n_cond - 1), 1.0))


def evaluate_kronecker_contrast(
    Y: np.ndarray,
    group_labels: np.ndarray,
    L: np.ndarray,
    M: np.ndarray,
) -> dict[str, float | int]:
    """
    Evaluates a 1-df Kronecker-factored contrast (L (x) M) with O(N) linear
    computational complexity across repeated-measures cohorts (for fixed condition
    count k).

    Implements Winer, Brown, & Michels (1991) and O'Brien & Kaiser (1985)
    contrast-specific variance partitioning so SS_contrast and SS_error(psi)
    share the same denominator norm sum(M^2). Reports the primary
    sphericity-immune contrast-specific test (df = N - g) alongside the
    pooled omnibus MS_error + Greenhouse-Geisser fallback.
    """
    y_mat = np.asarray(Y, dtype=float)
    if y_mat.ndim != 2:
        raise ValueError("Y must be a 2D array of shape (N, k).")

    groups_arr = np.asarray(group_labels)
    unique_groups = np.unique(groups_arr)
    g = len(unique_groups)
    n_obs, k = y_mat.shape

    df_specific = n_obs - g
    if df_specific <= 0:
        raise ValueError(f"Insufficient observations (N={n_obs}) for g={g} groups; requires N > g.")
    if k < 2:
        raise ValueError(f"At least k >= 2 repeated conditions required; got k={k}.")

    l_vec = np.asarray(L, dtype=float).ravel()
    m_vec = np.asarray(M, dtype=float).ravel()
    if l_vec.shape != (g,):
        raise ValueError(f"Expected contrast vector L of shape ({g},), got {l_vec.shape}.")
    if m_vec.shape != (k,):
        raise ValueError(f"Expected contrast vector M of shape ({k},), got {m_vec.shape}.")

    b_hat = np.vstack([y_mat[groups_arr == grp].mean(axis=0) for grp in unique_groups])
    n_per_group = np.array([np.sum(groups_arr == grp) for grp in unique_groups], dtype=float)
    residuals = y_mat - b_hat[np.searchsorted(unique_groups, groups_arr)]

    psi = float(l_vec @ b_hat @ m_vec)
    m_norm_sq = float(np.sum(m_vec ** 2))
    denom = float(np.sum((l_vec ** 2) / n_per_group)) * m_norm_sq
    ss_contrast = (psi ** 2) / denom

    # Primary: Contrast-specific error term (Sphericity-immune, df = N - g)
    m_proj = residuals @ m_vec
    ss_error_specific = float(np.sum(m_proj ** 2)) / m_norm_sq
    ms_error_specific = ss_error_specific / df_specific
    f_specific = ss_contrast / ms_error_specific
    p_specific = float(stats.f.sf(f_specific, dfn=1, dfd=df_specific))

    # Classical alternative: Pooled omnibus within-subject error term + GG fallback
    subj_means = residuals.mean(axis=1, keepdims=True)
    ss_error_pooled = float(np.sum((residuals - subj_means) ** 2))
    df_pooled = df_specific * (k - 1)
    ms_error_pooled = ss_error_pooled / df_pooled
    f_pooled = ss_contrast / ms_error_pooled
    p_pooled_unadj = float(stats.f.sf(f_pooled, dfn=1, dfd=df_pooled))

    eps_hat = compute_greenhouse_geisser_epsilon(residuals)
    p_pooled_gg = float(stats.f.sf(f_pooled, dfn=1.0 * eps_hat, dfd=df_pooled * eps_hat))

    return {
        "psi": psi,
        "ss_contrast": float(ss_contrast),
        "eps_hat_gg": eps_hat,
        "ms_error_specific": ms_error_specific,
        "df_specific": int(df_specific),
        "f_specific": float(f_specific),
        "p_specific": p_specific,
        "ms_error_pooled": ms_error_pooled,
        "df_pooled": int(df_pooled),
        "f_pooled": float(f_pooled),
        "p_pooled_unadj": p_pooled_unadj,
        "p_pooled_gg": p_pooled_gg,
    }


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    n_total = 40
    labels = np.array(["Baseline"] * 20 + ["Adversarial"] * 20)
    y_dprime = rng.normal(loc=2.1, scale=0.4, size=(n_total, 3))
    y_dprime[20:, 0] -= 0.45
    y_dprime[20:, 1] -= 0.55

    l_contrast = np.array([1.0, -1.0])
    m_contrast = np.array([1.0, 1.0, -2.0])
    metrics = evaluate_kronecker_contrast(y_dprime, labels, l_contrast, m_contrast)
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")