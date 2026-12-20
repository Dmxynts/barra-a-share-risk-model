"""Explanatory power (R2, t-stats) and risk forecast accuracy (Bias Statistic, QLIKE)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from barra.factors.cne5 import CNE5_STYLE_FACTORS


def summarize_explanatory_power(
    diagnostics_df: pl.DataFrame, style_factors: tuple[str, ...] = CNE5_STYLE_FACTORS
) -> dict[str, object]:
    """Summarize daily cross-sectional R2, adj R2, and factor |t| significance."""
    df = diagnostics_df.to_pandas()
    factor_rows: list[dict] = []
    for fac in ("COUNTRY", *style_factors):
        col = f"{fac}_t"
        if col not in df.columns:
            continue
        t_abs = df[col].dropna().abs()
        factor_rows.append(
            {
                "factor": fac,
                "mean_abs_t": float(t_abs.mean()) if len(t_abs) else np.nan,
                "pct_sig_2": float((t_abs > 2.0).mean() * 100.0) if len(t_abs) else np.nan,
            }
        )
    return {
        "n_days": int(len(df)),
        "mean_n_est": float(df["n_est"].mean()) if len(df) else 0.0,
        "mean_r2": float(df["r2"].mean()) if len(df) else np.nan,
        "median_r2": float(df["r2"].median()) if len(df) else np.nan,
        "mean_adj_r2": float(df["adj_r2"].mean()) if len(df) else np.nan,
        "factor_t_stats": pd.DataFrame(factor_rows),
    }


def compute_bias_statistic(
    realized_returns: np.ndarray, predicted_vols: np.ndarray
) -> dict[str, float]:
    """Compute Bias Statistic B = sqrt(mean((r / sigma_hat)^2)) and 95% CI."""
    ok = np.isfinite(realized_returns) & np.isfinite(predicted_vols) & (predicted_vols > 1e-12)
    r = realized_returns[ok]
    s = predicted_vols[ok]
    T = len(r)
    if T < 5:
        return {"n_obs": float(T), "bias": np.nan, "ci_low": np.nan, "ci_high": np.nan, "qlike": np.nan}

    z = r / s
    bias = float(np.sqrt(np.mean(z**2)))
    se = float(np.sqrt(2.0 / T))
    # QLIKE loss (Patton 2011): r^2 / sigma^2 - log(r^2 / sigma^2) - 1 (with floor for r=0)
    r2 = np.maximum(r**2, 1e-12)
    s2 = s**2
    ratio = r2 / s2
    qlike = float(np.mean(ratio - np.log(ratio) - 1.0))

    return {
        "n_obs": float(T),
        "bias": bias,
        "ci_low": 1.0 - se,
        "ci_high": 1.0 + se,
        "in_ci": float((1.0 - se) <= bias <= (1.0 + se)),
        "qlike": qlike,
        "mean_pred_vol": float(np.mean(s)),
        "realized_vol": float(np.std(r, ddof=1)),
    }
