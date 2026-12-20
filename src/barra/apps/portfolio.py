"""Portfolio risk decomposition (MCTR/CTR) and constrained TE minimization."""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd


def decompose_portfolio_risk(
    weights: np.ndarray,
    exposures: np.ndarray,
    factor_cov: np.ndarray,
    specific_var: np.ndarray,
    factor_names: list[str],
    annualize_scale: float = 1.0,
) -> dict[str, object]:
    """Decompose total (or active) portfolio risk into Factor vs Specific + per-factor CTR."""
    w = np.asarray(weights, dtype=np.float64)
    X = np.asarray(exposures, dtype=np.float64)
    F = np.asarray(factor_cov, dtype=np.float64)
    D = np.asarray(specific_var, dtype=np.float64)

    p_exp = X.T @ w  # (K,)
    factor_var = float(p_exp @ F @ p_exp)
    spec_var = float(np.dot(w * w, D))
    total_var = max(factor_var + spec_var, 1e-16)

    scale = np.sqrt(annualize_scale)
    total_vol = float(np.sqrt(total_var) * scale)
    factor_vol = float(np.sqrt(max(factor_var, 0.0)) * scale)
    specific_vol = float(np.sqrt(max(spec_var, 0.0)) * scale)

    # MCTR of factor k = (F @ p_exp)_k / sigma_total
    mctr_f = (F @ p_exp) / np.sqrt(total_var) * scale
    ctr_f = p_exp * mctr_f
    pct_ctr_f = ctr_f / total_vol * 100.0 if total_vol > 0 else np.zeros_like(ctr_f)

    contrib_df = pd.DataFrame(
        {
            "factor": factor_names,
            "exposure": p_exp,
            "mctr": mctr_f,
            "ctr": ctr_f,
            "ctr_pct": pct_ctr_f,
        }
    ).sort_values("ctr", key=np.abs, ascending=False)

    return {
        "total_vol": total_vol,
        "factor_vol": factor_vol,
        "specific_vol": specific_vol,
        "factor_var_pct": factor_var / total_var * 100.0,
        "specific_var_pct": spec_var / total_var * 100.0,
        "factor_contributions": contrib_df.reset_index(drop=True),
    }


def optimize_tracking_error(
    benchmark_weights: np.ndarray,
    exposures: np.ndarray,
    factor_cov: np.ndarray,
    specific_var: np.ndarray,
    factor_names: list[str],
    alpha: np.ndarray | None = None,
    alpha_weight: float = 0.0,
    max_stock_weight: float = 0.05,
    neutral_style_factors: tuple[str, ...] = ("SIZE", "BETA"),
    style_tol: float = 0.02,
    industry_tol: float = 0.02,
) -> np.ndarray:
    """Solve long-only constrained portfolio optimization minimizing active tracking error."""
    wb = np.asarray(benchmark_weights, dtype=np.float64)
    wb = wb / wb.sum()
    X = np.nan_to_num(np.asarray(exposures, dtype=np.float64), nan=0.0)
    F = 0.5 * (factor_cov + factor_cov.T)
    D = np.maximum(np.asarray(specific_var, dtype=np.float64), 1e-10)
    N = len(wb)

    # Ensure F is PSD for CVXPY DCP convexity
    eigvals, eigvecs = np.linalg.eigh(F)
    F_psd = (eigvecs * np.maximum(eigvals, 1e-12)) @ eigvecs.T

    w = cp.Variable(N)
    dw = w - wb
    active_exp = X.T @ dw
    te_var = cp.quad_form(active_exp, cp.psd_wrap(F_psd)) + cp.sum(cp.multiply(D, cp.square(dw)))

    obj = te_var
    if alpha is not None and alpha_weight > 0:
        obj = obj - alpha_weight * (np.asarray(alpha, dtype=np.float64) @ w)

    constraints = [
        cp.sum(w) == 1.0,
        w >= 0.0,
        w <= max_stock_weight,
    ]

    name_to_idx = {name: i for i, name in enumerate(factor_names)}
    for s_name in neutral_style_factors:
        if s_name in name_to_idx:
            idx = name_to_idx[s_name]
            constraints.append(cp.abs(active_exp[idx]) <= style_tol)

    for i, name in enumerate(factor_names):
        if name.startswith("IND_"):
            constraints.append(cp.abs(active_exp[i]) <= industry_tol)

    prob = cp.Problem(cp.Minimize(obj), constraints)
    prob.solve(solver=cp.CLARABEL)
    if w.value is None:
        prob.solve(solver=cp.OSQP)
    if w.value is None:
        raise RuntimeError(f"Portfolio optimization failed with status: {prob.status}")

    sol = np.clip(np.asarray(w.value, dtype=np.float64), 0.0, max_stock_weight)
    return sol / sol.sum()


def optimize_min_variance(
    exposures: np.ndarray,
    factor_cov: np.ndarray,
    specific_var: np.ndarray,
    max_stock_weight: float = 0.05,
) -> np.ndarray:
    """Solve long-only Global Minimum Variance Portfolio (GMVP) using Barra covariance."""
    X = np.nan_to_num(np.asarray(exposures, dtype=np.float64), nan=0.0)
    F = 0.5 * (factor_cov + factor_cov.T)
    D = np.maximum(np.asarray(specific_var, dtype=np.float64), 1e-10)
    N = X.shape[0]

    eigvals, eigvecs = np.linalg.eigh(F)
    F_psd = (eigvecs * np.maximum(eigvals, 1e-12)) @ eigvecs.T

    w = cp.Variable(N)
    p_exp = X.T @ w
    total_var = cp.quad_form(p_exp, cp.psd_wrap(F_psd)) + cp.sum(cp.multiply(D, cp.square(w)))
    prob = cp.Problem(
        cp.Minimize(total_var),
        [cp.sum(w) == 1.0, w >= 0.0, w <= max_stock_weight],
    )
    prob.solve(solver=cp.CLARABEL)
    if w.value is None:
        prob.solve(solver=cp.OSQP)
    if w.value is None:
        raise RuntimeError(f"GMVP optimization failed with status: {prob.status}")

    sol = np.clip(np.asarray(w.value, dtype=np.float64), 0.0, max_stock_weight)
    return sol / sol.sum()
