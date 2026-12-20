"""Vectorized computation of the 10 Barra CNE5 style factors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from .preprocessing import clean_descriptor, combine_descriptors, orthogonalize_to_factors

CNE5_STYLE_FACTORS: tuple[str, ...] = (
    "SIZE",
    "BETA",
    "MOMENTUM",
    "RESVOL",
    "NLSIZE",
    "BTOP",
    "LIQUIDITY",
    "EARNYILD",
    "GROWTH",
    "LEVERAGE",
)


def _exp_weights(window: int, halflife: float) -> np.ndarray:
    """Exponentially decaying weights ending at the most recent observation (index -1)."""
    lags = np.arange(window - 1, -1, -1, dtype=np.float64)
    w = 0.5 ** (lags / halflife)
    return w / w.sum()


def _pivot_panel(panel_pd: pd.DataFrame, col: str, dates: pd.Index, codes: pd.Index) -> np.ndarray:
    piv = panel_pd.pivot(index="trade_date", columns="ths_code", values=col)
    piv = piv.reindex(index=dates, columns=codes)
    return piv.to_numpy(dtype=np.float64)


def _compute_rolling_time_series_descriptors(
    ret_mat: np.ndarray,
    turn_mat: np.ndarray,
    susp_mat: np.ndarray,
    mkt_ret: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute raw time-series descriptors (BETA, HSIGMA, RSTR, DASTD, CMRA, STOM/Q/A)."""
    T, N = ret_mat.shape
    valid_ret = np.isfinite(ret_mat) & (~susp_mat) & np.isfinite(mkt_ret)[:, None]
    r_clean = np.where(valid_ret, ret_mat, 0.0)
    log_r = np.where(valid_ret, np.log1p(np.clip(ret_mat, -0.95, 2.0)), 0.0)

    valid_turn = np.isfinite(turn_mat) & (~susp_mat) & (turn_mat >= 0)
    t_clean = np.where(valid_turn, turn_mat, 0.0)

    beta = np.full((T, N), np.nan, dtype=np.float64)
    hsigma = np.full((T, N), np.nan, dtype=np.float64)
    rstr = np.full((T, N), np.nan, dtype=np.float64)
    dastd = np.full((T, N), np.nan, dtype=np.float64)
    cmra = np.full((T, N), np.nan, dtype=np.float64)
    stom = np.full((T, N), np.nan, dtype=np.float64)
    stoq = np.full((T, N), np.nan, dtype=np.float64)
    stoa = np.full((T, N), np.nan, dtype=np.float64)

    w_beta = _exp_weights(252, 63.0)[:, None]
    w_dastd = _exp_weights(252, 42.0)[:, None]
    w_mom = _exp_weights(484, 126.0)[:, None]

    for t in range(T):
        # 1. BETA, HSIGMA, DASTD (lookback up to 252 days ending at t)
        s252 = max(0, t - 251)
        win_len = t - s252 + 1
        if win_len >= 63:
            vr = valid_ret[s252 : t + 1]
            cnt = vr.sum(axis=0)
            ok = cnt >= 63
            if np.any(ok):
                y = r_clean[s252 : t + 1, ok]
                x = mkt_ret[s252 : t + 1, None]
                wb = w_beta[-win_len:] * vr[:, ok]
                wb_sum = wb.sum(axis=0)
                wb_norm = wb / np.where(wb_sum > 0, wb_sum, 1.0)
                mx = (wb_norm * x).sum(axis=0)
                my = (wb_norm * y).sum(axis=0)
                dx = x - mx[None, :]
                dy = y - my[None, :]
                var_x = (wb_norm * dx * dx).sum(axis=0)
                cov_xy = (wb_norm * dx * dy).sum(axis=0)
                b_val = np.where(var_x > 1e-12, cov_xy / var_x, np.nan)
                a_val = my - b_val * mx
                resid = y - (a_val[None, :] + b_val[None, :] * x)
                hs_val = np.sqrt((wb_norm * resid * resid).sum(axis=0))

                wd = w_dastd[-win_len:] * vr[:, ok]
                wd_sum = wd.sum(axis=0)
                wd_norm = wd / np.where(wd_sum > 0, wd_sum, 1.0)
                my_d = (wd_norm * y).sum(axis=0)
                da_val = np.sqrt((wd_norm * (y - my_d[None, :]) ** 2).sum(axis=0))

                beta[t, ok] = b_val
                hsigma[t, ok] = hs_val
                dastd[t, ok] = da_val

        # 2. CMRA (12 monthly blocks of 21 trading days)
        if t >= 251:
            blocks = log_r[t - 251 : t + 1].reshape(12, 21, N).sum(axis=1)  # (12, N)
            # Cumulative return from most recent backward (or chronological 1..12)
            cum_m = np.cumsum(blocks[::-1], axis=0)
            ok_cmra = valid_ret[t - 251 : t + 1].sum(axis=0) >= 126
            cmra[t, ok_cmra] = np.max(cum_m[:, ok_cmra], axis=0) - np.min(
                cum_m[:, ok_cmra], axis=0
            )

        # 3. MOMENTUM (RSTR: t-504 .. t-21)
        if t >= 147:
            end_m = t - 21
            start_m = max(0, t - 504)
            mlen = end_m - start_m + 1
            if mlen >= 126:
                vrm = valid_ret[start_m : end_m + 1]
                ok_m = vrm.sum(axis=0) >= 126
                if np.any(ok_m):
                    wm = w_mom[-mlen:] * vrm[:, ok_m]
                    wm_norm = wm / np.where(wm.sum(axis=0) > 0, wm.sum(axis=0), 1.0)
                    rstr[t, ok_m] = (wm_norm * log_r[start_m : end_m + 1, ok_m]).sum(axis=0)

        # 4. LIQUIDITY (STOM 21d, STOQ 63d, STOA 252d)
        if t >= 20:
            s21 = t - 20
            vt21 = valid_turn[s21 : t + 1]
            sum21 = t_clean[s21 : t + 1].sum(axis=0)
            ok21 = (vt21.sum(axis=0) >= 15) & (sum21 > 0)
            stom[t, ok21] = np.log(sum21[ok21])
        if t >= 62:
            s63 = t - 62
            vt63 = valid_turn[s63 : t + 1]
            sum63 = t_clean[s63 : t + 1].sum(axis=0)
            ok63 = (vt63.sum(axis=0) >= 40) & (sum63 > 0)
            stoq[t, ok63] = np.log(sum63[ok63] / 3.0)
        if t >= 251:
            s252 = t - 251
            vt252 = valid_turn[s252 : t + 1]
            sum252 = t_clean[s252 : t + 1].sum(axis=0)
            ok252 = (vt252.sum(axis=0) >= 120) & (sum252 > 0)
            stoa[t, ok252] = np.log(sum252[ok252] / 12.0)

    return {
        "BETA": beta,
        "HSIGMA": hsigma,
        "RSTR": rstr,
        "DASTD": dastd,
        "CMRA": cmra,
        "STOM": stom,
        "STOQ": stoq,
        "STOA": stoa,
    }


def compute_cne5_exposures(
    clean_panel: pl.DataFrame,
    benchmark_df: pl.DataFrame,
    mad_scale: float = 5.2,
    min_active_stocks: int = 50,
) -> pl.DataFrame:
    """Compute cross-sectionally standardized & orthogonalized CNE5 style exposures.

    Output row (trade_date, ths_code) contains end-of-day exposures at `trade_date`.
    Consumers predicting `ret[t]` MUST lag exposures by 1 trading day (use `trade_date = t-1`).
    """
    panel_pd = clean_panel.to_pandas()
    panel_pd["trade_date"] = pd.to_datetime(panel_pd["trade_date"])

    dates = pd.Index(sorted(panel_pd["trade_date"].unique()), name="trade_date")
    codes = pd.Index(sorted(panel_pd["ths_code"].unique()), name="ths_code")

    bm_pd = benchmark_df.to_pandas()
    bm_pd["date"] = pd.to_datetime(bm_pd["date"])
    bm_series = bm_pd.set_index("date")["ret"].reindex(dates).to_numpy(dtype=np.float64)

    ret_mat = _pivot_panel(panel_pd, "ret", dates, codes)
    turn_mat = _pivot_panel(panel_pd, "turn", dates, codes)
    susp_mat = _pivot_panel(panel_pd, "is_suspended", dates, codes) > 0.5
    mv_mat = _pivot_panel(panel_pd, "total_mv", dates, codes)
    close_mat = _pivot_panel(panel_pd, "close", dates, codes)
    pb_mat = _pivot_panel(panel_pd, "pb_mrq", dates, codes)
    pe_mat = _pivot_panel(panel_pd, "pe_ttm", dates, codes)
    pcf_mat = _pivot_panel(panel_pd, "pcf_ncf_ttm", dates, codes)
    eps_fwd_mat = _pivot_panel(panel_pd, "fore_eps_fy1", dates, codes)
    yoy_pni_mat = _pivot_panel(panel_pd, "yoy_pni", dates, codes)
    yoy_ni_mat = _pivot_panel(panel_pd, "yoy_ni", dates, codes)
    yoy_eq_mat = _pivot_panel(panel_pd, "yoy_equity", dates, codes)
    dtoa_mat = _pivot_panel(panel_pd, "liability_to_asset", dates, codes)
    a2e_mat = _pivot_panel(panel_pd, "asset_to_equity", dates, codes)

    ind_piv = (
        panel_pd.pivot(index="trade_date", columns="ths_code", values="industry")
        .reindex(index=dates, columns=codes)
        .fillna("其他")
        .to_numpy(dtype=object)
    )
    in_univ_mat = (
        panel_pd.pivot(index="trade_date", columns="ths_code", values="in_universe")
        .reindex(index=dates, columns=codes)
        .fillna(False)
        .to_numpy(dtype=bool)
    )

    ts_desc = _compute_rolling_time_series_descriptors(ret_mat, turn_mat, susp_mat, bm_series)

    T, N = ret_mat.shape
    factor_mats = {name: np.full((T, N), np.nan, dtype=np.float64) for name in CNE5_STYLE_FACTORS}

    # Pre-compute fundamental raw matrices
    lncap_raw = np.where(mv_mat > 0, np.log(np.where(mv_mat > 0, mv_mat, 1.0)), np.nan)
    btop_raw = np.where(pb_mat > 0, 1.0 / np.where(pb_mat > 0, pb_mat, 1.0), np.nan)
    etop_raw = np.where(
        np.isfinite(pe_mat) & (np.abs(pe_mat) > 1e-6),
        1.0 / np.where(np.abs(pe_mat) > 1e-6, pe_mat, 1.0),
        np.nan,
    )
    cetop_raw = np.where(
        np.isfinite(pcf_mat) & (np.abs(pcf_mat) > 1e-6),
        1.0 / np.where(np.abs(pcf_mat) > 1e-6, pcf_mat, 1.0),
        np.nan,
    )
    epfwd_raw = np.where(
        np.isfinite(eps_fwd_mat) & (close_mat > 0),
        eps_fwd_mat / np.where(close_mat > 0, close_mat, 1.0),
        np.nan,
    )

    for t in range(T):
        mask = in_univ_mat[t] & np.isfinite(mv_mat[t]) & (mv_mat[t] > 0)
        if mask.sum() < min_active_stocks:
            continue

        mv_t = mv_mat[t, mask]
        ind_t = ind_piv[t, mask]

        size_t = combine_descriptors([(lncap_raw[t, mask], 1.0)], mv_t, ind_t, mad_scale)
        beta_t = combine_descriptors([(ts_desc["BETA"][t, mask], 1.0)], mv_t, ind_t, mad_scale)
        mom_t = combine_descriptors([(ts_desc["RSTR"][t, mask], 1.0)], mv_t, ind_t, mad_scale)
        btop_t = combine_descriptors([(btop_raw[t, mask], 1.0)], mv_t, ind_t, mad_scale)

        # Residual Volatility: 0.74 DASTD + 0.16 CMRA + 0.10 HSIGMA, orthogonalized to BETA & SIZE
        resvol_blend = combine_descriptors(
            [
                (ts_desc["DASTD"][t, mask], 0.74),
                (ts_desc["CMRA"][t, mask], 0.16),
                (ts_desc["HSIGMA"][t, mask], 0.10),
            ],
            mv_t,
            ind_t,
            mad_scale,
        )
        resvol_t = orthogonalize_to_factors(
            resvol_blend, np.column_stack([beta_t, size_t]), mv_t, mad_scale
        )

        # Non-Linear Size: SIZE^3 orthogonalized to SIZE
        nlsize_t = orthogonalize_to_factors(size_t**3, size_t, mv_t, mad_scale)

        # Liquidity: 0.35 STOM + 0.35 STOQ + 0.30 STOA, orthogonalized to SIZE
        liq_blend = combine_descriptors(
            [
                (ts_desc["STOM"][t, mask], 0.35),
                (ts_desc["STOQ"][t, mask], 0.35),
                (ts_desc["STOA"][t, mask], 0.30),
            ],
            mv_t,
            ind_t,
            mad_scale,
        )
        liq_t = orthogonalize_to_factors(liq_blend, size_t, mv_t, mad_scale)

        # Earnings Yield: 0.68 EPFWD + 0.21 CETOP + 0.11 ETOP
        ey_t = combine_descriptors(
            [
                (epfwd_raw[t, mask], 0.68),
                (cetop_raw[t, mask], 0.21),
                (etop_raw[t, mask], 0.11),
            ],
            mv_t,
            ind_t,
            mad_scale,
        )

        # Growth: PIT YoY PNI / NI / Equity
        growth_t = combine_descriptors(
            [
                (yoy_pni_mat[t, mask], 0.50),
                (yoy_ni_mat[t, mask], 0.30),
                (yoy_eq_mat[t, mask], 0.20),
            ],
            mv_t,
            ind_t,
            mad_scale,
        )

        # Leverage: PIT Debt/Asset + Asset/Equity
        lev_t = combine_descriptors(
            [
                (dtoa_mat[t, mask], 0.60),
                (a2e_mat[t, mask], 0.40),
            ],
            mv_t,
            ind_t,
            mad_scale,
        )

        for name, vals in (
            ("SIZE", size_t),
            ("BETA", beta_t),
            ("MOMENTUM", mom_t),
            ("RESVOL", resvol_t),
            ("NLSIZE", nlsize_t),
            ("BTOP", btop_t),
            ("LIQUIDITY", liq_t),
            ("EARNYILD", ey_t),
            ("GROWTH", growth_t),
            ("LEVERAGE", lev_t),
        ):
            factor_mats[name][t, mask] = vals

    # Flatten back to Polars DataFrame aligned to (trade_date, ths_code)
    valid_cells = np.isfinite(factor_mats["SIZE"])
    rows_t, cols_n = np.where(valid_cells)
    out_dict: dict[str, object] = {
        "trade_date": dates[rows_t].to_numpy(),
        "ths_code": codes[cols_n].to_numpy(dtype=str),
    }
    for name in CNE5_STYLE_FACTORS:
        out_dict[name] = factor_mats[name][rows_t, cols_n]

    return (
        pl.DataFrame(out_dict)
        .with_columns(pl.col("trade_date").cast(pl.Date))
        .sort(["trade_date", "ths_code"])
    )
