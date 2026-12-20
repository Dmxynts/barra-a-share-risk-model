"""Factor covariance matrix (F), specific risk matrix (Delta), and VRA estimators."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _ewma_weights(n: int, halflife: float) -> np.ndarray:
    lags = np.arange(n - 1, -1, -1, dtype=np.float64)
    w = 0.5 ** (lags / halflife)
    return w / w.sum()


def _nearest_psd(mat: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals_clipped = np.maximum(eigvals, floor)
    return (eigvecs * eigvals_clipped) @ eigvecs.T


def _newey_west_cov(X: np.ndarray, weights: np.ndarray, lags: int) -> np.ndarray:
    """Compute weighted covariance with Bartlett-kernel Newey-West lag adjustment."""
    mu = np.average(X, axis=0, weights=weights)
    Xc = X - mu[None, :]
    gamma0 = (Xc * weights[:, None]).T @ Xc
    if lags <= 0:
        return gamma0

    cov = gamma0.copy()
    T = Xc.shape[0]
    for l in range(1, min(lags, T - 1) + 1):
        w_bartlett = 1.0 - l / (lags + 1.0)
        wl = weights[l:] / weights[l:].sum()
        gamma_l = (Xc[l:] * wl[:, None]).T @ Xc[:-l]
        cov += w_bartlett * (gamma_l + gamma_l.T)
    return cov


def _eigenfactor_risk_adjustment(
    F: np.ndarray, n_obs: int, n_sim: int = 500, seed: int = 42
) -> np.ndarray:
    """Menchero (2011) Monte Carlo eigenfactor risk adjustment to reduce small-eigenvalue bias."""
    F_psd = _nearest_psd(F, floor=1e-12)
    eigvals, eigvecs = np.linalg.eigh(F_psd)
    k = len(eigvals)
    if n_obs <= k + 2 or n_sim <= 0:
        return F_psd

    rng = np.random.default_rng(seed)
    sqrt_eig = np.sqrt(np.maximum(eigvals, 1e-12))
    bias_ratio = np.zeros(k, dtype=np.float64)

    for _ in range(n_sim):
        z = rng.standard_normal((n_obs, k)) * sqrt_eig[None, :]
        F_mc = (z.T @ z) / n_obs
        d_mc, U_mc = np.linalg.eigh(F_mc)
        true_var_mc = np.sum((U_mc.T ** 2) * eigvals[None, :], axis=1)
        ratio = true_var_mc / np.maximum(d_mc, 1e-12)
        bias_ratio += ratio

    gamma = np.sqrt(bias_ratio / n_sim)
    adj_eigvals = eigvals * (gamma**2)
    return (eigvecs * adj_eigvals) @ eigvecs.T


def _ledoit_wolf_shrink_corr(
    X: np.ndarray, weights: np.ndarray, corr: np.ndarray
) -> tuple[np.ndarray, float]:
    """Shrink weighted correlation matrix toward identity using analytical Ledoit-Wolf intensity."""
    K = corr.shape[0]
    mu = np.average(X, axis=0, weights=weights)
    Xc = X - mu[None, :]
    s = np.sqrt(np.maximum(np.sum(weights[:, None] * (Xc**2), axis=0), 1e-12))
    Z = Xc / s[None, :]

    t_eff = 1.0 / max(float(np.sum(weights**2)), 1e-12)
    S_raw = (Z * weights[:, None]).T @ Z
    z_norm2 = np.sum(Z**2, axis=1)
    pi_hat = max(0.0, float((np.dot(weights, z_norm2**2) - np.sum(S_raw**2)) / max(t_eff, 1.0)))
    gamma_hat = float(np.sum((corr - np.eye(K)) ** 2))
    delta = float(np.clip(pi_hat / max(gamma_hat, 1e-12), 0.0, 1.0))

    shrunk = (1.0 - delta) * corr + delta * np.eye(K)
    np.fill_diagonal(shrunk, 1.0)
    return shrunk, delta


def compute_causal_factor_vra(
    factor_history: np.ndarray,
    var_halflife: float = 63.0,
    vra_halflife: float = 21.0,
    warmup: int = 60,
    clip_bounds: tuple[float, float] = (0.5, 2.5),
) -> float:
    """Compute causal Volatility Regime Adjustment (lambda_F) for factor covariance.

    At each historical step s, compares realized squared factor returns f_s^2 against
    prior EWMA factor variance sigma^2_{s-1}, then takes short-halflife EWMA of the
    cross-sectional standardized variance ratio up to T-1.
    """
    X = np.nan_to_num(factor_history.astype(np.float64), nan=0.0)
    T, K = X.shape
    if T <= warmup + 10:
        return 1.0

    alpha_var = 1.0 - 0.5 ** (1.0 / var_halflife)
    ewma_var = np.var(X[:warmup], axis=0) + 1e-10

    b2_series: list[float] = []
    for t in range(warmup, T):
        # Cross-sectional standardized squared factor return using prior (t-1) variance
        valid_k = ewma_var > 1e-10
        if np.any(valid_k):
            z2 = (X[t, valid_k] ** 2) / ewma_var[valid_k]
            # Clip extreme single-factor spikes (e.g. tiny industry) before averaging
            b2 = float(np.mean(np.clip(z2, 0.0, 25.0)))
            b2_series.append(b2)
        # Update EWMA variance causally after observing day t
        ewma_var = (1.0 - alpha_var) * ewma_var + alpha_var * (X[t] ** 2)

    if len(b2_series) < 5:
        return 1.0

    w_vra = _ewma_weights(len(b2_series), vra_halflife)
    lam_sq = float(np.dot(w_vra, np.asarray(b2_series, dtype=np.float64)))
    lam = float(np.clip(np.sqrt(max(lam_sq, 1e-6)), clip_bounds[0], clip_bounds[1]))
    return lam


def compute_causal_specific_vra(
    resid_history: np.ndarray,
    var_halflife: float = 63.0,
    vra_halflife: float = 21.0,
    warmup: int = 60,
    clip_bounds: tuple[float, float] = (0.5, 2.5),
) -> float:
    """Compute causal Volatility Regime Adjustment (lambda_Delta) for specific risk."""
    T, N = resid_history.shape
    if T <= warmup + 10 or N == 0:
        return 1.0

    alpha_var = 1.0 - 0.5 ** (1.0 / var_halflife)
    init_slice = resid_history[:warmup]
    ok_init = np.isfinite(init_slice).sum(axis=0) >= 2
    init_var = np.full(N, np.nan, dtype=np.float64)
    if np.any(ok_init):
        init_var[ok_init] = np.nanvar(init_slice[:, ok_init], axis=0)
    med_init = float(np.nanmedian(init_var)) if np.any(np.isfinite(init_var)) else 1e-4
    ewma_var = np.where(np.isfinite(init_var) & (init_var > 1e-10), init_var, med_init)

    b2_series: list[float] = []
    for t in range(warmup, T):
        u_t = resid_history[t]
        ok = np.isfinite(u_t) & (ewma_var > 1e-10)
        if ok.sum() >= 20:
            z2 = (u_t[ok] ** 2) / ewma_var[ok]
            b2 = float(np.mean(np.clip(z2, 0.0, 25.0)))
            b2_series.append(b2)
        ewma_var = np.where(
            np.isfinite(u_t),
            (1.0 - alpha_var) * ewma_var + alpha_var * np.nan_to_num(u_t, nan=0.0) ** 2,
            ewma_var,
        )

    if len(b2_series) < 5:
        return 1.0

    w_vra = _ewma_weights(len(b2_series), vra_halflife)
    lam_sq = float(np.dot(w_vra, np.asarray(b2_series, dtype=np.float64)))
    return float(np.clip(np.sqrt(max(lam_sq, 1e-6)), clip_bounds[0], clip_bounds[1]))


def estimate_factor_covariance(
    factor_history: np.ndarray,
    var_halflife: float = 63.0,
    corr_halflife: float = 180.0,
    nw_lags: int = 2,
    horizon: int = 21,
    eigen_mc: int = 500,
    use_adjustments: bool = True,
    use_vra: bool = False,
    vra_halflife: float = 21.0,
    block_days: int = 1,
    use_lw_shrinkage: bool = False,
    corr_block_days: int | None = None,
) -> np.ndarray:
    """Estimate H-day factor covariance matrix F_t from historical daily factor returns (T, K).

    When `block_days > 1` (e.g., 5 for weekly blocks when forecasting monthly 21-day risk),
    aggregates non-overlapping `block_days` factor returns before EWMA + Newey-West estimation
    to directly capture multi-day factor autocorrelation, then scales by `horizon / block_days`.
    Optionally set `corr_block_days=1` to estimate the correlation matrix on daily samples
    (more degrees of freedom + gentler Ledoit-Wolf shrinkage) while keeping `block_days` variances.
    """
    X_raw = np.nan_to_num(factor_history.astype(np.float64), nan=0.0)
    if block_days > 1 and X_raw.shape[0] >= block_days * 20:
        n_blocks = X_raw.shape[0] // block_days
        X_var = X_raw[-n_blocks * block_days :].reshape(n_blocks, block_days, X_raw.shape[1]).sum(axis=1)
        var_hl_eff = max(var_halflife / block_days, 4.0)
        scale_factor = float(horizon) / float(block_days)
    else:
        X_var = X_raw
        var_hl_eff = var_halflife
        scale_factor = float(horizon)

    c_blk = block_days if corr_block_days is None else corr_block_days
    if c_blk > 1 and X_raw.shape[0] >= c_blk * 20:
        n_c_blocks = X_raw.shape[0] // c_blk
        X_corr = X_raw[-n_c_blocks * c_blk :].reshape(n_c_blocks, c_blk, X_raw.shape[1]).sum(axis=1)
        corr_hl_eff = max(corr_halflife / c_blk, 12.0)
    else:
        X_corr = X_raw
        corr_hl_eff = corr_halflife

    T_var, K = X_var.shape
    T_corr = X_corr.shape[0]
    if T_var < max(20, K + 5) or T_corr < max(20, K + 5):
        daily_var = np.var(X_var, axis=0) + 1e-8
        return np.diag(daily_var) * scale_factor

    if not use_adjustments:
        F_naive = np.cov(X_var, rowvar=False, ddof=1)
        return _nearest_psd(F_naive) * scale_factor

    # 1. Separate EWMA half-lives (and optionally horizons) for variances and correlations
    w_var = _ewma_weights(T_var, var_hl_eff)
    w_corr = _ewma_weights(T_corr, corr_hl_eff)

    cov_var_nw = _nearest_psd(_newey_west_cov(X_var, w_var, lags=nw_lags))
    cov_corr_nw = _nearest_psd(_newey_west_cov(X_corr, w_corr, lags=nw_lags))

    stds = np.sqrt(np.maximum(np.diag(cov_var_nw), 1e-12))
    corr_stds = np.sqrt(np.maximum(np.diag(cov_corr_nw), 1e-12))
    corr = cov_corr_nw / np.outer(corr_stds, corr_stds)
    np.fill_diagonal(corr, 1.0)
    if use_lw_shrinkage:
        corr, _ = _ledoit_wolf_shrink_corr(X_corr, w_corr, corr)

    F_unit = _nearest_psd(np.outer(stds, stds) * corr)

    # 2. Eigenfactor risk adjustment
    eff_obs = int(round(min(T_corr, 2.0 * corr_hl_eff)))
    F_adj = _eigenfactor_risk_adjustment(F_unit, n_obs=eff_obs, n_sim=eigen_mc)

    # 3. Optional causal Volatility Regime Adjustment (VRA)
    if use_vra:
        lam_f = compute_causal_factor_vra(
            X_var, var_halflife=var_hl_eff, vra_halflife=max(vra_halflife / max(block_days, 1), 4.0)
        )
        F_adj = F_adj * (lam_f**2)

    return _nearest_psd(F_adj) * scale_factor


def estimate_specific_risk(
    resid_history: np.ndarray,
    exposures: np.ndarray,
    market_caps: np.ndarray,
    var_halflife: float = 63.0,
    nw_lags: int = 4,
    horizon: int = 21,
    use_adjustments: bool = True,
    use_vra: bool = False,
    vra_halflife: float = 21.0,
) -> np.ndarray:
    """Estimate H-day specific variance vector diag(Delta_t) for N stocks."""
    T, N = resid_history.shape
    w_full = _ewma_weights(T, var_halflife)

    if not use_adjustments:
        counts = np.isfinite(resid_history).sum(axis=0)
        raw_var = np.full(N, np.nan, dtype=np.float64)
        ok_cnt = counts >= 2
        if np.any(ok_cnt):
            raw_var[ok_cnt] = np.nanvar(resid_history[:, ok_cnt], axis=0, ddof=1)
        med_var = float(np.nanmedian(raw_var)) if np.any(np.isfinite(raw_var)) else 1e-4
        return np.where(np.isfinite(raw_var) & (raw_var > 1e-10), raw_var, med_var) * horizon

    # 1. Time-series EWMA + Newey-West specific variance per stock
    ts_var = np.full(N, np.nan, dtype=np.float64)
    eff_counts = np.zeros(N, dtype=np.float64)

    for i in range(N):
        col = resid_history[:, i]
        ok = np.isfinite(col)
        cnt = int(ok.sum())
        eff_counts[i] = cnt
        if cnt < 20:
            continue
        u = col[ok]
        wi = w_full[ok]
        wi /= wi.sum()
        uc = u - np.dot(wi, u)
        v0 = float(np.dot(wi, uc * uc))
        v_nw = v0
        for l in range(1, min(nw_lags, cnt - 1) + 1):
            wb = 1.0 - l / (nw_lags + 1.0)
            wl = wi[l:] / wi[l:].sum()
            cov_l = float(np.dot(wl, uc[l:] * uc[:-l]))
            v_nw += 2.0 * wb * cov_l
        ts_var[i] = max(v_nw, 0.2 * v0, 1e-10)

    ts_vol = np.sqrt(ts_var)

    # 2. Structural model: log(sigma_ts) ~ exposures
    valid_str = np.isfinite(ts_vol) & (eff_counts >= 60) & np.all(np.isfinite(exposures), axis=1)
    str_vol = np.full(N, np.nan, dtype=np.float64)
    if valid_str.sum() > exposures.shape[1] + 5:
        X_str = np.column_stack([np.ones(valid_str.sum()), exposures[valid_str]])
        y_str = np.log(ts_vol[valid_str])
        coef, *_ = np.linalg.lstsq(X_str, y_str, rcond=None)
        X_all = np.column_stack([np.ones(N), np.nan_to_num(exposures, nan=0.0)])
        pred_log = X_all @ coef
        bias_corr = float(np.mean(np.exp(y_str - X_str @ coef)))
        str_vol = np.clip(bias_corr * np.exp(pred_log), 1e-5, 0.5)
    else:
        med_vol = float(np.nanmedian(ts_vol)) if np.any(np.isfinite(ts_vol)) else 0.015
        str_vol = np.full(N, med_vol, dtype=np.float64)

    gam = np.clip((eff_counts - 20.0) / 160.0, 0.0, 1.0)
    blended_vol = np.where(
        np.isfinite(ts_vol),
        gam * ts_vol + (1.0 - gam) * str_vol,
        str_vol,
    )

    # 3. Bayesian shrinkage within 10 size deciles
    shrunk_vol = blended_vol.copy()
    valid_mv = np.isfinite(market_caps) & (market_caps > 0) & np.isfinite(blended_vol)
    if valid_mv.sum() >= 30:
        mv_vals = market_caps[valid_mv]
        deciles = pd.qcut(
            mv_vals, q=min(10, max(2, valid_mv.sum() // 10)), labels=False, duplicates="drop"
        )
        vol_sub = blended_vol[valid_mv].copy()
        out_sub = vol_sub.copy()
        q_shrink = 1.0
        for g in np.unique(deciles):
            g_mask = deciles == g
            if g_mask.sum() < 2:
                continue
            g_vols = vol_sub[g_mask]
            v_bar = float(np.mean(g_vols))
            delta_within = float(np.std(g_vols, ddof=1))
            if delta_within <= 1e-12:
                continue
            diff = np.abs(g_vols - v_bar)
            v_i = (q_shrink * diff) / (delta_within + q_shrink * diff)
            out_sub[g_mask] = v_i * v_bar + (1.0 - v_i) * g_vols
        shrunk_vol[valid_mv] = out_sub

    spec_var_daily = shrunk_vol**2
    if use_vra:
        lam_d = compute_causal_specific_vra(
            resid_history, var_halflife=var_halflife, vra_halflife=vra_halflife
        )
        spec_var_daily = spec_var_daily * (lam_d**2)

    return spec_var_daily * horizon
