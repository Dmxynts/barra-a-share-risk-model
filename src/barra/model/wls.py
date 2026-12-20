"""Constrained WLS cross-sectional regression for Barra pure factor returns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import polars as pl

from barra.factors.cne5 import CNE5_STYLE_FACTORS


@dataclass(slots=True)
class WLSResult:
    """Outputs from daily constrained WLS cross-sectional regressions."""

    factor_returns: pl.DataFrame  # wide: trade_date, COUNTRY, IND_*, style factors
    residuals: pl.DataFrame  # long: trade_date, ths_code, specific_ret
    diagnostics: pl.DataFrame  # daily R2, adj_R2, n_est, n_cov, t-stats


def run_wls_cross_section(
    clean_panel: pl.DataFrame,
    exposures_df: pl.DataFrame,
    style_factors: tuple[str, ...] = CNE5_STYLE_FACTORS,
    min_est_stocks: int = 80,
) -> WLSResult:
    """Estimate daily pure factor returns using WLS with cap-weighted industry sum-to-zero constraint.

    Strict zero-lookahead alignment:
    - Predicts `ret[t]` using `exposures[t-1]`, `industry[t-1]`, `total_mv[t-1]`, `wls_mv[t-1]`,
      and `in_estimation_universe[t]` (or active tradable status on `t` known from `t-1` / execution).
    Note: using `in_estimation_universe[t]` filters suspended/limit-locked stocks on day `t` during
    ex-post factor return estimation, which is standard Barra estimation practice.
    """
    panel_pd = clean_panel.select(
        [
            "trade_date",
            "ths_code",
            "ret",
            "industry",
            "total_mv",
            "wls_mv",
            "in_universe",
            "in_estimation_universe",
        ]
    ).to_pandas()
    panel_pd["trade_date"] = pd.to_datetime(panel_pd["trade_date"])

    exp_pd = exposures_df.to_pandas()
    exp_pd["trade_date"] = pd.to_datetime(exp_pd["trade_date"])

    # Shift exposures & characteristics from t-1 forward to t (so row at t holds t-1 exposures)
    trade_dates = sorted(panel_pd["trade_date"].unique())
    prev_date_map = {trade_dates[i]: trade_dates[i - 1] for i in range(1, len(trade_dates))}

    exp_lagged = exp_pd.copy()
    next_date_map = {v: k for k, v in prev_date_map.items()}
    exp_lagged["target_date"] = exp_lagged["trade_date"].map(next_date_map)
    exp_lagged = exp_lagged.dropna(subset=["target_date"]).drop(columns=["trade_date"]).rename(
        columns={"target_date": "trade_date"}
    )

    # Also lag industry, total_mv, wls_mv from t-1
    lag_chars = panel_pd[["trade_date", "ths_code", "industry", "total_mv", "wls_mv"]].copy()
    lag_chars["target_date"] = lag_chars["trade_date"].map(next_date_map)
    lag_chars = (
        lag_chars.dropna(subset=["target_date"])
        .drop(columns=["trade_date"])
        .rename(
            columns={
                "target_date": "trade_date",
                "industry": "industry_lag",
                "total_mv": "total_mv_lag",
                "wls_mv": "wls_mv_lag",
            }
        )
    )

    merged = panel_pd[
        ["trade_date", "ths_code", "ret", "in_universe", "in_estimation_universe"]
    ].merge(exp_lagged, on=["trade_date", "ths_code"], how="inner")
    merged = merged.merge(lag_chars, on=["trade_date", "ths_code"], how="inner")

    all_industries = sorted(merged["industry_lag"].dropna().unique().tolist())
    ind_cols = [f"IND_{ind}" for ind in all_industries]
    factor_cols = ["COUNTRY", *ind_cols, *style_factors]

    f_records: list[dict] = []
    diag_records: list[dict] = []
    resid_chunks: list[pd.DataFrame] = []

    for dt, day_df in merged.groupby("trade_date", sort=True):
        # Require all style factors to be populated cleanly on estimation universe
        est = day_df[day_df["in_estimation_universe"]].copy()
        est = est.dropna(subset=["ret", "wls_mv_lag", "total_mv_lag", *style_factors])
        if len(est) < min_est_stocks:
            continue

        # Ensure non-degenerate style matrix (e.g. skip early warmup if any style has zero std)
        style_vals = est[list(style_factors)].to_numpy(dtype=np.float64)
        if np.any(np.std(style_vals, axis=0) < 1e-8):
            continue

        active_inds = sorted(est["industry_lag"].unique().tolist())
        if len(active_inds) < 2:
            continue

        # Build design matrix X_est: [COUNTRY (1), active industry dummies, style factors]
        n_est = len(est)
        n_ind = len(active_inds)
        n_style = len(style_factors)

        ind_to_idx = {ind: idx for idx, ind in enumerate(active_inds)}
        X_ind = np.zeros((n_est, n_ind), dtype=np.float64)
        for row_i, ind_val in enumerate(est["industry_lag"]):
            X_ind[row_i, ind_to_idx[ind_val]] = 1.0

        X_est = np.column_stack([np.ones((n_est, 1), dtype=np.float64), X_ind, style_vals])
        y_est = est["ret"].to_numpy(dtype=np.float64)

        # WLS weights: sqrt(free_float_mv) normalized
        raw_w = np.sqrt(np.maximum(est["wls_mv_lag"].to_numpy(dtype=np.float64), 1.0))
        w = raw_w / raw_w.sum()

        # Industry cap weights S_p for constraint sum(S_p * f_p) = 0
        ind_caps = (X_ind.T @ est["total_mv_lag"].to_numpy(dtype=np.float64)).astype(np.float64)
        pivot = int(np.argmax(ind_caps))  # largest active industry as linear combination target

        # Construct full-rank projection matrix R mapping reduced K-1 params -> K constrained factors
        k_full = 1 + n_ind + n_style
        k_red = k_full - 1
        R = np.zeros((k_full, k_red), dtype=np.float64)
        R[0, 0] = 1.0  # COUNTRY

        # Map reduced industry cols (all except `pivot`) -> full industry cols
        red_col = 1
        for j in range(n_ind):
            if j == pivot:
                continue
            R[1 + j, red_col] = 1.0
            R[1 + pivot, red_col] = -ind_caps[j] / ind_caps[pivot]
            red_col += 1

        # Map style cols
        for s in range(n_style):
            R[1 + n_ind + s, red_col + s] = 1.0

        # Solve WLS in reduced space: min || sqrt(w) * (y - X R b) ||^2
        sw = np.sqrt(w)
        Xr = (X_est @ R) * sw[:, None]
        yr = y_est * sw
        xtx_inv = np.linalg.pinv(Xr.T @ Xr)
        b_hat = xtx_inv @ (Xr.T @ yr)
        f_hat_active = R @ b_hat

        # Residuals & weighted R^2 on estimation universe
        y_pred_est = X_est @ f_hat_active
        u_est = y_est - y_pred_est
        y_bar_w = float(np.dot(w, y_est))
        tss_w = float(np.dot(w, (y_est - y_bar_w) ** 2))
        rss_w = float(np.dot(w, u_est**2))
        r2_w = 1.0 - rss_w / tss_w if tss_w > 1e-16 else np.nan
        adj_r2_w = (
            1.0 - (1.0 - r2_w) * (n_est - 1) / max(n_est - k_red, 1)
            if np.isfinite(r2_w)
            else np.nan
        )

        # Factor standard errors & t-stats (WLS residual variance estimate)
        sigma2_w = rss_w / max(n_est - k_red, 1)
        # Note: since weights sum to 1, WLS covariance of b_hat is (Xr^T Xr)^{-1} * (w^2 weighted resid)
        # Using sandwich HC0 covariance for robustness against cross-sectional heteroskedasticity
        scores = Xr * (u_est * sw)[:, None]
        cov_b = xtx_inv @ (scores.T @ scores) @ xtx_inv
        cov_f = R @ cov_b @ R.T
        se_f = np.sqrt(np.maximum(np.diag(cov_f), 1e-18))
        t_stats = f_hat_active / se_f

        # Map active industries back to global industry list
        f_row: dict[str, object] = {"trade_date": dt.date(), "COUNTRY": float(f_hat_active[0])}
        diag_row: dict[str, object] = {
            "trade_date": dt.date(),
            "n_est": n_est,
            "r2": r2_w,
            "adj_r2": adj_r2_w,
            "COUNTRY_t": float(t_stats[0]),
        }
        for ind in all_industries:
            col = f"IND_{ind}"
            if ind in ind_to_idx:
                f_row[col] = float(f_hat_active[1 + ind_to_idx[ind]])
            else:
                f_row[col] = 0.0
        for s_idx, s_name in enumerate(style_factors):
            f_row[s_name] = float(f_hat_active[1 + n_ind + s_idx])
            diag_row[f"{s_name}_t"] = float(t_stats[1 + n_ind + s_idx])

        # Compute specific returns across full coverage universe for that day
        cov_df = day_df[day_df["in_universe"]].dropna(subset=["ret", *style_factors]).copy()
        if not cov_df.empty:
            ind_vec = np.array(
                [f_row.get(f"IND_{ind}", 0.0) for ind in cov_df["industry_lag"]],
                dtype=np.float64,
            )
            style_f_vec = np.array([f_row[s] for s in style_factors], dtype=np.float64)
            pred_cov = (
                float(f_row["COUNTRY"])
                + ind_vec
                + cov_df[list(style_factors)].to_numpy(dtype=np.float64) @ style_f_vec
            )
            cov_df["specific_ret"] = cov_df["ret"].to_numpy(dtype=np.float64) - pred_cov
            resid_chunks.append(
                pd.DataFrame(
                    {
                        "trade_date": dt.date(),
                        "ths_code": cov_df["ths_code"].to_numpy(),
                        "specific_ret": cov_df["specific_ret"].to_numpy(dtype=np.float64),
                    }
                )
            )
            diag_row["n_cov"] = len(cov_df)
        else:
            diag_row["n_cov"] = 0

        f_records.append(f_row)
        diag_records.append(diag_row)

    factor_returns_df = pl.DataFrame(f_records).sort("trade_date")
    diagnostics_df = pl.DataFrame(diag_records).sort("trade_date")
    residuals_df = (
        pl.from_pandas(pd.concat(resid_chunks, ignore_index=True)).sort(["trade_date", "ths_code"])
        if resid_chunks
        else pl.DataFrame(
            schema={"trade_date": pl.Date, "ths_code": pl.Utf8, "specific_ret": pl.Float64}
        )
    )
    return WLSResult(
        factor_returns=factor_returns_df,
        residuals=residuals_df,
        diagnostics=diagnostics_df,
    )
