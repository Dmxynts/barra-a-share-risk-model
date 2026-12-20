"""Core unit tests for PIT alignment, factor preprocessing, WLS constraints, and risk math."""

from __future__ import annotations

import numpy as np
import polars as pl

from barra.apps.portfolio import (
    decompose_portfolio_risk,
    optimize_min_variance,
    optimize_tracking_error,
)
from barra.data.cleaning import build_clean_panel
from barra.evaluation.metrics import compute_bias_statistic
from barra.factors.preprocessing import cap_weighted_standardize, mad_winsorize, orthogonalize_to_factors
from barra.model.risk import (
    compute_causal_factor_vra,
    compute_causal_specific_vra,
    estimate_factor_covariance,
    estimate_specific_risk,
)
from barra.model.wls import run_wls_cross_section


def test_pit_zero_lookahead_and_regime_flags():
    daily = pl.DataFrame(
        {
            "date": ["2025-04-28", "2025-04-29", "2025-04-30"],
            "bs_code": ["sh.600000"] * 3,
            "ths_code": ["600000.SH"] * 3,
            "open": [10.0, 10.0, 11.0],
            "high": [10.2, 10.1, 11.0],
            "low": [9.8, 9.9, 11.0],
            "close": [10.0, 10.0, 11.0],
            "preclose": [10.0, 10.0, 10.0],
            "volume": [1000.0, 1000.0, 1000.0],
            "amount": [10000.0, 10000.0, 11000.0],
            "turn": [1.0, 1.0, 1.0],
            "tradestatus": [1, 1, 1],
            "ret": [0.0, 0.0, 0.10],
            "pe_ttm": [10.0, 10.0, 11.0],
            "pb_mrq": [1.0, 1.0, 1.1],
            "ps_ttm": [2.0, 2.0, 2.2],
            "pcf_ncf_ttm": [8.0, 8.0, 8.8],
            "is_st": [0, 0, 0],
        }
    )
    fundamentals = pl.DataFrame(
        {
            "bs_code": ["sh.600000", "sh.600000"],
            "ths_code": ["600000.SH", "600000.SH"],
            "pub_date": ["2025-03-31", "2025-04-29"],
            "stat_date": ["2024-12-31", "2025-03-31"],
            "roe_avg": [0.10, 0.15],
            "np_margin": [0.2, 0.2],
            "gp_margin": [0.3, 0.3],
            "net_profit": [100.0, 120.0],
            "eps_ttm": [1.0, 1.2],
            "total_share": [100.0, 100.0],
            "liqa_share": [80.0, 80.0],
            "current_ratio": [1.5, 1.6],
            "liability_to_asset": [0.4, 0.45],
            "asset_to_equity": [1.6, 1.8],
            "yoy_equity": [0.05, 0.08],
            "yoy_asset": [0.05, 0.08],
            "yoy_ni": [0.10, 0.20],
            "yoy_pni": [0.10, 0.20],
        }
    )
    basic = pl.DataFrame(
        {
            "bs_code": ["sh.600000"],
            "ths_code": ["600000.SH"],
            "code_name": ["浦发银行"],
            "ipo_date": ["1999-11-10"],
            "out_date": [""],
            "stock_type": ["1"],
            "status": ["1"],
        }
    )
    cons = pl.DataFrame(
        {
            "snapshot_date": ["2025-01-01"],
            "update_date": ["2025-01-01"],
            "bs_code": ["sh.600000"],
            "ths_code": ["600000.SH"],
            "code_name": ["浦发银行"],
            "index_name": ["hs300"],
        }
    )

    panel = build_clean_panel(daily, fundamentals, basic, cons, min_listing_days=180).sort(
        "trade_date"
    )
    # On 2025-04-29 (same day as pub_date!), new report must NOT be visible yet -> roe_avg=0.10
    assert abs(panel["roe_avg"][1] - 0.10) < 1e-12
    # On 2025-04-30 (pub_date < trade_date), new report IS visible -> roe_avg=0.15
    assert abs(panel["roe_avg"][2] - 0.15) < 1e-12
    # On 2025-04-30, high == low == 11.0 (+10% limit-up) -> flagged as one-word limit & excluded from est universe
    assert bool(panel["is_one_word_limit"][2]) is True
    assert bool(panel["in_estimation_universe"][2]) is False
    assert bool(panel["in_estimation_universe"][1]) is True


def test_standardization_and_orthogonalization():
    rng = np.random.default_rng(7)
    mv = rng.uniform(1e9, 1e11, size=100)
    x = rng.normal(0.0, 1.0, size=100)
    x[0] = 50.0  # outlier
    xw = mad_winsorize(x, scale=5.2)
    assert xw[0] < 10.0

    z = cap_weighted_standardize(xw, mv)
    # Cap-weighted mean must be 0
    assert abs(np.average(z, weights=mv)) < 1e-10
    assert abs(np.std(z, ddof=1) - 1.0) < 1e-10

    y = 2.0 * z + rng.normal(0.0, 0.5, size=100)
    y_orth = orthogonalize_to_factors(y, z, mv)
    # Normalized weighted correlation with z must be ~0
    w_norm = mv / mv.sum()
    assert abs(np.sum(w_norm * y_orth * z)) < 1e-10


def test_wls_industry_constraint_and_covariance_psd():
    rng = np.random.default_rng(123)
    n_stocks = 120
    n_days = 10
    industries = ["银行", "电子", "医药", "食品"]

    dates = [f"2025-05-{d:02d}" for d in range(1, n_days + 1)]
    rows_panel = []
    rows_exp = []
    from datetime import date

    from barra.factors.cne5 import CNE5_STYLE_FACTORS

    stock_inds = [industries[i % len(industries)] for i in range(n_stocks)]
    stock_mvs = rng.uniform(1e10, 5e10, size=n_stocks)

    for d_str in dates:
        dt_obj = date.fromisoformat(d_str)
        for i in range(n_stocks):
            code = f"{600000 + i:06d}.SH"
            rows_panel.append(
                {
                    "trade_date": dt_obj,
                    "ths_code": code,
                    "ret": float(rng.normal(0.0, 0.02)),
                    "industry": stock_inds[i],
                    "total_mv": float(stock_mvs[i]),
                    "wls_mv": float(stock_mvs[i] * 0.7),
                    "in_universe": True,
                    "in_estimation_universe": True,
                }
            )
            exp_row = {"trade_date": dt_obj, "ths_code": code}
            for s in CNE5_STYLE_FACTORS:
                exp_row[s] = float(rng.normal(0.0, 1.0))
            rows_exp.append(exp_row)

    wls_res = run_wls_cross_section(
        pl.DataFrame(rows_panel), pl.DataFrame(rows_exp), min_est_stocks=50
    )
    assert len(wls_res.factor_returns) == n_days - 1

    # Check exact cap-weighted industry factor returns sum to 0 on every day
    ind_caps = np.array(
        [sum(stock_mvs[i] for i in range(n_stocks) if stock_inds[i] == ind) for ind in industries]
    )
    ind_weights = ind_caps / ind_caps.sum()
    f_pd = wls_res.factor_returns.to_pandas()
    for _, r in f_pd.iterrows():
        f_ind = np.array([r[f"IND_{ind}"] for ind in industries])
        assert abs(np.dot(ind_weights, f_ind)) < 1e-12

    # Check PSD factor covariance & specific risk
    factor_cols = [c for c in f_pd.columns if c != "trade_date"]
    F = estimate_factor_covariance(
        rng.normal(0.0, 0.01, size=(120, len(factor_cols))), eigen_mc=50
    )
    eigvals = np.linalg.eigvalsh(F)
    assert np.all(eigvals > 0)

    resid_hist = rng.normal(0.0, 0.015, size=(120, n_stocks))
    exp_mat = rng.normal(0.0, 1.0, size=(n_stocks, len(factor_cols)))
    spec_var = estimate_specific_risk(resid_hist, exp_mat, stock_mvs)
    assert np.all(spec_var > 0)

    # Risk decomposition & optimization
    wb = stock_mvs / stock_mvs.sum()
    decomp = decompose_portfolio_risk(wb, exp_mat, F, spec_var, factor_cols)
    assert abs(decomp["factor_var_pct"] + decomp["specific_var_pct"] - 100.0) < 1e-8

    w_opt = optimize_tracking_error(
        wb, exp_mat, F, spec_var, factor_cols, max_stock_weight=0.05, style_tol=0.05, industry_tol=0.05
    )
    assert abs(w_opt.sum() - 1.0) < 1e-6
    assert np.all(w_opt >= -1e-8) and np.all(w_opt <= 0.05 + 1e-6)


def test_bias_statistic_calibrated():
    rng = np.random.default_rng(99)
    sig = np.full(300, 0.04)
    rets = rng.normal(0.0, 0.04, size=300)
    res = compute_bias_statistic(rets, sig)
    assert res["ci_low"] < res["bias"] < res["ci_high"]


def test_causal_vra_and_gmvp():
    rng = np.random.default_rng(2026)
    # 150 days calm (std=0.01) followed by 25 days high vol (std=0.025)
    f_calm = rng.normal(0.0, 0.01, size=(150, 8))
    f_spike = rng.normal(0.0, 0.025, size=(25, 8))
    lam_calm = compute_causal_factor_vra(f_calm)
    lam_spike = compute_causal_factor_vra(np.vstack([f_calm, f_spike]))
    assert 0.8 <= lam_calm <= 1.25
    assert lam_spike > lam_calm + 0.2

    u_calm = rng.normal(0.0, 0.015, size=(150, 40))
    u_spike = rng.normal(0.0, 0.035, size=(25, 40))
    lam_d_calm = compute_causal_specific_vra(u_calm)
    lam_d_spike = compute_causal_specific_vra(np.vstack([u_calm, u_spike]))
    assert 0.8 <= lam_d_calm <= 1.25
    assert lam_d_spike > lam_d_calm + 0.2

    # GMVP variance must be <= equal-weight variance
    X = rng.normal(0.0, 1.0, size=(50, 8))
    F = estimate_factor_covariance(np.vstack([f_calm, f_spike]), eigen_mc=50, use_vra=True)
    F_blk5 = estimate_factor_covariance(
        np.vstack([f_calm, f_spike]), eigen_mc=50, block_days=5, var_halflife=126, corr_halflife=252
    )
    assert np.all(np.linalg.eigvalsh(F_blk5) > 0)
    F_blk5_lw = estimate_factor_covariance(
        np.vstack([f_calm, f_spike]),
        eigen_mc=0,
        block_days=5,
        var_halflife=126,
        corr_halflife=252,
        use_lw_shrinkage=True,
    )
    assert np.all(np.linalg.eigvalsh(F_blk5_lw) > 0)
    F_hyb_lw = estimate_factor_covariance(
        np.vstack([f_calm, f_spike]),
        eigen_mc=50,
        block_days=5,
        corr_block_days=1,
        var_halflife=126,
        corr_halflife=252,
        use_lw_shrinkage=True,
    )
    assert np.all(np.linalg.eigvalsh(F_hyb_lw) > 0)

    # On small-sample high-dim data (T=60, K=25), LW shrinkage must strictly reduce condition number
    f_small = rng.normal(0.0, 0.015, size=(60, 25))
    F_no_lw = estimate_factor_covariance(f_small, eigen_mc=0, use_lw_shrinkage=False)
    F_with_lw = estimate_factor_covariance(f_small, eigen_mc=0, use_lw_shrinkage=True)
    assert np.linalg.cond(F_with_lw) < np.linalg.cond(F_no_lw)
    D = estimate_specific_risk(
        rng.normal(0.0, 0.02, size=(150, 50)), X, rng.uniform(1e9, 1e11, size=50), use_vra=True
    )
    w_gmvp = optimize_min_variance(X, F, D, max_stock_weight=0.05)
    w_eq = np.full(50, 1.0 / 50.0)
    var_gmvp = float((X.T @ w_gmvp) @ F @ (X.T @ w_gmvp) + np.dot(w_gmvp**2, D))
    var_eq = float((X.T @ w_eq) @ F @ (X.T @ w_eq) + np.dot(w_eq**2, D))
    assert abs(w_gmvp.sum() - 1.0) < 1e-6
    assert var_gmvp <= var_eq + 1e-10
