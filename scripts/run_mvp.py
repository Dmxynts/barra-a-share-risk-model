"""End-to-end A-share Barra CNE5 MVP + Phase 2 VRA/GMVP Ablation Runner."""

from __future__ import annotations

import argparse

import duckdb
import numpy as np
import pandas as pd
import polars as pl

from barra.apps.charts import (
    plot_attribution_and_opt,
    plot_explanatory_and_factors,
    plot_oos_ablation,
)
from barra.apps.portfolio import (
    decompose_portfolio_risk,
    optimize_min_variance,
    optimize_tracking_error,
)
from barra.config import BarraConfig
from barra.data.baostock_loader import (
    fetch_benchmark_daily,
    fetch_daily_quotes,
    fetch_index_universe,
    fetch_quarterly_fundamentals,
    generate_snapshot_dates,
)
from barra.data.cleaning import build_clean_panel
from barra.data.ifind_supplement import fetch_monthly_ifind_supplement
from barra.evaluation.metrics import compute_bias_statistic, summarize_explanatory_power
from barra.factors.cne5 import CNE5_STYLE_FACTORS, compute_cne5_exposures
from barra.model.risk import (
    compute_causal_factor_vra,
    compute_causal_specific_vra,
    estimate_factor_covariance,
    estimate_specific_risk,
)
from barra.model.wls import run_wls_cross_section


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append(f"{v:.4f}" if np.isfinite(v) else "NaN")
            else:
                vals.append(str(v))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


def _build_design_matrix(
    day_panel: pd.DataFrame,
    day_exp: pd.DataFrame,
    factor_cols: list[str],
    style_factors: tuple[str, ...] = CNE5_STYLE_FACTORS,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Align stocks on a single date and construct (N, K) factor exposure matrix X."""
    df = day_panel.merge(day_exp, on="ths_code", how="inner")
    df = df.dropna(subset=["total_mv", *style_factors]).sort_values("ths_code").reset_index(drop=True)
    N = len(df)
    K = len(factor_cols)
    X = np.zeros((N, K), dtype=np.float64)
    col_to_idx = {c: i for i, c in enumerate(factor_cols)}
    X[:, col_to_idx["COUNTRY"]] = 1.0
    for r_i, ind in enumerate(df["industry"]):
        col_name = f"IND_{ind}"
        if col_name in col_to_idx:
            X[r_i, col_to_idx[col_name]] = 1.0
    for s in style_factors:
        X[:, col_to_idx[s]] = df[s].to_numpy(dtype=np.float64)
    return df, X


def run_ablation_oos_evaluation(
    clean_panel: pl.DataFrame,
    exposures_df: pl.DataFrame,
    factor_returns_df: pl.DataFrame,
    residuals_df: pl.DataFrame,
    cfg: BarraConfig,
    horizon: int,
    eval_step: int,
    min_hist_days: int = 180,
    include_gmvp: bool = True,
) -> pd.DataFrame:
    """Compare Naive-Sample vs Barra-Base vs Barra-VRA over fixed non-overlapping/rolling horizon."""
    panel_pd = clean_panel.select(
        ["trade_date", "ths_code", "ret", "industry", "total_mv", "in_universe", "is_suspended"]
    ).to_pandas()
    panel_pd["trade_date"] = pd.to_datetime(panel_pd["trade_date"])

    exp_pd = exposures_df.to_pandas()
    exp_pd["trade_date"] = pd.to_datetime(exp_pd["trade_date"])

    f_pd = factor_returns_df.to_pandas()
    f_pd["trade_date"] = pd.to_datetime(f_pd["trade_date"])
    factor_cols = [c for c in f_pd.columns if c != "trade_date"]
    f_pd = f_pd.set_index("trade_date").sort_index()

    res_pd = residuals_df.to_pandas()
    res_pd["trade_date"] = pd.to_datetime(res_pd["trade_date"])
    res_piv = res_pd.pivot(index="trade_date", columns="ths_code", values="specific_ret").sort_index()
    ret_piv = panel_pd.pivot(index="trade_date", columns="ths_code", values="ret").sort_index()

    eval_dates = f_pd.index.tolist()
    if len(eval_dates) <= min_hist_days + horizon:
        return pd.DataFrame()

    rng = np.random.default_rng(42)
    records: list[dict] = []

    for idx in range(min_hist_days, len(eval_dates) - horizon, eval_step):
        dt = eval_dates[idx]
        day_p = panel_pd[(panel_pd["trade_date"] == dt) & (panel_pd["in_universe"])].copy()
        day_e = exp_pd[exp_pd["trade_date"] == dt].copy()
        aligned_df, X = _build_design_matrix(day_p, day_e, factor_cols)
        if len(aligned_df) < 50:
            continue

        codes = aligned_df["ths_code"].tolist()
        mvs = aligned_df["total_mv"].to_numpy(dtype=np.float64)

        f_hist = f_pd.loc[:dt, factor_cols].tail(504).to_numpy(dtype=np.float64)
        r_hist = res_piv.loc[:dt].reindex(columns=codes).tail(252).to_numpy(dtype=np.float64)

        # Estimate daily Barra-Base, then apply causal VRA multipliers cleanly
        F_base = estimate_factor_covariance(
            f_hist,
            var_halflife=cfg.var_halflife,
            corr_halflife=cfg.corr_halflife,
            nw_lags=cfg.nw_lags_factor,
            horizon=horizon,
            eigen_mc=200,
            use_adjustments=True,
            use_vra=False,
        )
        D_base = estimate_specific_risk(
            r_hist,
            X,
            mvs,
            var_halflife=cfg.var_halflife,
            nw_lags=cfg.nw_lags_specific,
            horizon=horizon,
            use_adjustments=True,
            use_vra=False,
        )

        F_naive = estimate_factor_covariance(f_hist, horizon=horizon, use_adjustments=False)
        D_naive = estimate_specific_risk(r_hist, X, mvs, horizon=horizon, use_adjustments=False)

        n_stk = len(codes)
        w_cap = mvs / mvs.sum()
        w_eq = np.full(n_stk, 1.0 / n_stk)
        rand_idx = rng.choice(n_stk, size=min(30, n_stk), replace=False)
        w_rand = np.zeros(n_stk)
        w_rand[rand_idx] = 1.0 / len(rand_idx)

        beta_vals = aligned_df["BETA"].to_numpy(dtype=np.float64)
        w_lowb = np.where(beta_vals <= np.quantile(beta_vals, 0.2), 1.0, 0.0)
        w_lowb /= max(w_lowb.sum(), 1.0)

        fwd_dates = eval_dates[idx + 1 : idx + 1 + horizon]
        fwd_rets = ret_piv.loc[fwd_dates, codes].fillna(0.0).to_numpy(dtype=np.float64)
        stock_cum_ret = np.prod(1.0 + fwd_rets, axis=0) - 1.0

        models_list: list[tuple[str, np.ndarray, np.ndarray]] = [
            ("Naive-Sample", F_naive, D_naive),
            ("Barra-Base", F_base, D_base),
        ]
        if horizon == 1:
            lam_f = compute_causal_factor_vra(
                f_hist, var_halflife=cfg.var_halflife, vra_halflife=21.0
            )
            lam_d = compute_causal_specific_vra(
                r_hist, var_halflife=cfg.var_halflife, vra_halflife=21.0
            )
            models_list.append(("Barra-VRA", F_base * (lam_f**2), D_base * (lam_d**2)))
        else:
            F_blk5 = estimate_factor_covariance(
                f_hist,
                var_halflife=126.0,
                corr_halflife=252.0,
                nw_lags=2,
                horizon=horizon,
                eigen_mc=200,
                use_adjustments=True,
                block_days=5,
                use_lw_shrinkage=False,
            )
            F_hyb_lw = estimate_factor_covariance(
                f_hist,
                var_halflife=126.0,
                corr_halflife=252.0,
                nw_lags=2,
                horizon=horizon,
                eigen_mc=200,
                use_adjustments=True,
                block_days=5,
                corr_block_days=1,
                use_lw_shrinkage=True,
            )
            D_hl126 = estimate_specific_risk(
                r_hist,
                X,
                mvs,
                var_halflife=126.0,
                nw_lags=6,
                horizon=horizon,
                use_adjustments=True,
            )
            models_list.append(("Barra-Blk5", F_blk5, D_hl126))
            models_list.append(("Barra-Hyb-LW", F_hyb_lw, D_hl126))
        models = tuple(models_list)

        for pname, w in (
            ("Cap-Weighted", w_cap),
            ("Equal-Weighted", w_eq),
            ("Random-30", w_rand),
            ("Low-Beta-20%", w_lowb),
        ):
            realized = float(np.dot(w, stock_cum_ret))
            for mname, F_m, D_m in models:
                p_exp = X.T @ w
                pred_var = float(p_exp @ F_m @ p_exp + np.dot(w * w, D_m))
                records.append(
                    {
                        "date": dt,
                        "portfolio": pname,
                        "model": mname,
                        "realized_ret": realized,
                        "pred_vol": float(np.sqrt(max(pred_var, 1e-12))),
                    }
                )

        if include_gmvp:
            for mname, F_m, D_m in models:
                w_gmvp = optimize_min_variance(X, F_m, D_m, max_stock_weight=0.05)
                realized_g = float(np.dot(w_gmvp, stock_cum_ret))
                p_exp_g = X.T @ w_gmvp
                pred_var_g = float(p_exp_g @ F_m @ p_exp_g + np.dot(w_gmvp * w_gmvp, D_m))
                records.append(
                    {
                        "date": dt,
                        "portfolio": "GMVP-5%Cap",
                        "model": mname,
                        "realized_ret": realized_g,
                        "pred_vol": float(np.sqrt(max(pred_var_g, 1e-12))),
                    }
                )

    if not records:
        return pd.DataFrame()

    raw_df = pd.DataFrame(records)
    summary_rows: list[dict] = []
    for (pname, mname), grp in raw_df.groupby(["portfolio", "model"]):
        stats = compute_bias_statistic(
            grp["realized_ret"].to_numpy(), grp["pred_vol"].to_numpy()
        )
        summary_rows.append({"portfolio": pname, "model": mname, **stats})
    return pd.DataFrame(summary_rows).sort_values(["portfolio", "model"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run A-share Barra CNE5 MVP + VRA pipeline.")
    parser.add_argument("--universe", choices=["hs300", "csi800"], default="hs300")
    parser.add_argument("--start", default="2022-06-01")
    parser.add_argument("--end", default="2026-12-18")
    parser.add_argument("--skip-ifind", action="store_true")
    args = parser.parse_args()

    cfg = BarraConfig(start_date=args.start, end_date=args.end, universe_mode=args.universe)
    cfg.ensure_dirs()

    snap_dates = generate_snapshot_dates(cfg.start_date, cfg.end_date, freq="QS")
    include_zz500 = cfg.universe_mode == "csi800"

    print(f"=== Step 1: Loading {cfg.universe_mode.upper()} universe ({cfg.start_date} ~ {cfg.end_date}) ===")
    cons_df, basic_df = fetch_index_universe(
        snapshot_dates=snap_dates,
        include_zz500=include_zz500,
        constituents_cache=cfg.raw_dir / f"{cfg.universe_mode}_constituents.parquet",
        basic_cache=cfg.raw_dir / f"{cfg.universe_mode}_stock_basic.parquet",
    )
    bs_codes = sorted(cons_df["bs_code"].unique().to_list())
    ths_codes = sorted(cons_df["ths_code"].unique().to_list())

    benchmark_df = fetch_benchmark_daily(
        "sh.000300", cfg.start_date, cfg.end_date, cfg.raw_dir / "benchmark_hs300.parquet"
    )
    daily_df = fetch_daily_quotes(
        bs_codes,
        cfg.start_date,
        cfg.end_date,
        cfg.raw_dir / f"{cfg.universe_mode}_daily_quotes.parquet",
    )

    start_yr = int(cfg.start_date[:4]) - 1
    end_yr = int(cfg.end_date[:4])
    end_month = int(cfg.end_date[5:7])
    year_quarters = [(start_yr, 4)]
    for y in range(start_yr + 1, end_yr + 1):
        for q in (1, 2, 3, 4):
            if y == end_yr and q * 3 > end_month:
                continue
            year_quarters.append((y, q))

    fundamentals_df = fetch_quarterly_fundamentals(
        bs_codes, year_quarters, cfg.raw_dir / f"{cfg.universe_mode}_fundamentals.parquet"
    )

    ifind_supp_df = None
    ifind_cache = cfg.raw_dir / f"{cfg.universe_mode}_ifind_monthly.parquet"
    if not args.skip_ifind:
        if cfg.ifind_dir is not None and (cfg.ifind_dir / "ifind_client.py").exists():
            ifind_supp_df = fetch_monthly_ifind_supplement(
                ths_codes=ths_codes,
                start_date=cfg.start_date,
                end_date=cfg.end_date,
                cache_path=ifind_cache,
                ifind_dir=cfg.ifind_dir,
                interval="M",
                max_points=cfg.max_ifind_basic_points_per_run,
            )
        elif ifind_cache.exists():
            ifind_supp_df = pl.read_parquet(ifind_cache)
        else:
            print(
                "[iFinD supplement] BARRA_IFIND_DIR not configured; running in pure free Baostock mode."
            )

    print("=== Step 2: Building PIT-clean panel & DuckDB warehouse ===")
    clean_panel = build_clean_panel(
        daily_df=daily_df,
        fundamentals_df=fundamentals_df,
        stock_basic_df=basic_df,
        constituents_df=cons_df,
        ifind_supp_df=ifind_supp_df,
        min_listing_days=cfg.min_listing_calendar_days,
    )
    clean_panel.write_parquet(cfg.processed_dir / f"{cfg.universe_mode}_clean_panel.parquet")

    con = duckdb.connect(str(cfg.warehouse_path))
    con.execute("CREATE OR REPLACE TABLE daily_panel AS SELECT * FROM clean_panel")
    con.execute("CREATE OR REPLACE TABLE benchmark_daily AS SELECT * FROM benchmark_df")
    con.close()

    print("=== Step 3: Computing CNE5 10 style exposures & constrained WLS ===")
    exposures_df = compute_cne5_exposures(
        clean_panel, benchmark_df, mad_scale=cfg.mad_winsor_scale
    )
    exposures_df.write_parquet(cfg.processed_dir / f"{cfg.universe_mode}_cne5_exposures.parquet")

    wls_res = run_wls_cross_section(clean_panel, exposures_df)
    wls_res.factor_returns.write_parquet(
        cfg.processed_dir / f"{cfg.universe_mode}_factor_returns.parquet"
    )
    wls_res.residuals.write_parquet(cfg.processed_dir / f"{cfg.universe_mode}_residuals.parquet")
    wls_res.diagnostics.write_parquet(
        cfg.processed_dir / f"{cfg.universe_mode}_diagnostics.parquet"
    )

    exp_summary = summarize_explanatory_power(wls_res.diagnostics)
    print(
        f"WLS completed: {exp_summary['n_days']} days, avg N_est={exp_summary['mean_n_est']:.1f}, "
        f"mean R2={exp_summary['mean_r2']:.2%}, median R2={exp_summary['median_r2']:.2%}"
    )

    print("=== Step 4A: 1-day Non-Overlapping OOS Ablation (Naive vs Barra-Base vs Barra-VRA) ===")
    oos_1d = run_ablation_oos_evaluation(
        clean_panel,
        exposures_df,
        wls_res.factor_returns,
        wls_res.residuals,
        cfg,
        horizon=1,
        eval_step=3,  # ~260 independent non-overlapping daily observations
        include_gmvp=True,
    )
    print(
        oos_1d[
            ["portfolio", "model", "n_obs", "bias", "ci_low", "ci_high", "qlike", "mean_pred_vol", "realized_vol"]
        ].to_string(index=False)
    )

    print("=== Step 4B: 21-day Non-Overlapping OOS Ablation (Naive vs Barra-Base vs Blk5 vs Hyb-LW) ===")
    oos_21d = run_ablation_oos_evaluation(
        clean_panel,
        exposures_df,
        wls_res.factor_returns,
        wls_res.residuals,
        cfg,
        horizon=21,
        eval_step=21,  # strictly non-overlapping monthly periods
        include_gmvp=True,
    )
    print(
        oos_21d[
            ["portfolio", "model", "n_obs", "bias", "ci_low", "ci_high", "qlike", "mean_pred_vol", "realized_vol"]
        ].to_string(index=False)
    )

    print("=== Step 5: Latest-date risk attribution & CVXPY TE optimization demo ===")
    f_pd = wls_res.factor_returns.to_pandas()
    f_pd["trade_date"] = pd.to_datetime(f_pd["trade_date"])
    factor_cols = [c for c in f_pd.columns if c != "trade_date"]
    f_pd = f_pd.set_index("trade_date").sort_index()
    latest_dt = f_pd.index[-1]

    panel_pd = clean_panel.to_pandas()
    panel_pd["trade_date"] = pd.to_datetime(panel_pd["trade_date"])
    exp_pd = exposures_df.to_pandas()
    exp_pd["trade_date"] = pd.to_datetime(exp_pd["trade_date"])
    res_pd = wls_res.residuals.to_pandas()
    res_pd["trade_date"] = pd.to_datetime(res_pd["trade_date"])
    res_piv = res_pd.pivot(index="trade_date", columns="ths_code", values="specific_ret").sort_index()

    day_p = panel_pd[(panel_pd["trade_date"] == latest_dt) & (panel_pd["in_universe"])].copy()
    day_e = exp_pd[exp_pd["trade_date"] == latest_dt].copy()
    aligned_df, X_latest = _build_design_matrix(day_p, day_e, factor_cols)
    codes_latest = aligned_df["ths_code"].tolist()
    mvs_latest = aligned_df["total_mv"].to_numpy(dtype=np.float64)

    f_hist_latest = f_pd[factor_cols].tail(504).to_numpy(dtype=np.float64)
    r_hist_latest = res_piv.reindex(columns=codes_latest).tail(252).to_numpy(dtype=np.float64)
    F_ann = estimate_factor_covariance(
        f_hist_latest,
        var_halflife=cfg.var_halflife,
        corr_halflife=cfg.corr_halflife,
        nw_lags=cfg.nw_lags_factor,
        horizon=252,
        eigen_mc=cfg.eigen_mc_simulations,
        use_adjustments=True,
        use_vra=True,
    )
    D_ann = estimate_specific_risk(
        r_hist_latest,
        X_latest,
        mvs_latest,
        var_halflife=cfg.var_halflife,
        nw_lags=cfg.nw_lags_specific,
        horizon=252,
        use_adjustments=True,
        use_vra=True,
    )

    wb = mvs_latest / mvs_latest.sum()
    mom_rank = np.argsort(aligned_df["MOMENTUM"].to_numpy())[-30:]
    w_mom30 = np.zeros(len(codes_latest))
    w_mom30[mom_rank] = 1.0 / len(mom_rank)

    active_decomp = decompose_portfolio_risk(w_mom30 - wb, X_latest, F_ann, D_ann, factor_cols)
    w_opt = optimize_tracking_error(
        wb,
        X_latest,
        F_ann,
        D_ann,
        factor_cols,
        alpha=aligned_df["MOMENTUM"].to_numpy(),
        alpha_weight=0.002,
        max_stock_weight=0.04,
        neutral_style_factors=("SIZE", "BETA"),
        style_tol=0.05,
        industry_tol=0.02,
    )
    opt_decomp = decompose_portfolio_risk(w_opt - wb, X_latest, F_ann, D_ann, factor_cols)

    fig_dir = cfg.reports_dir / "figures"
    fig1_path = plot_explanatory_and_factors(
        wls_res.diagnostics,
        wls_res.factor_returns,
        fig_dir / f"{cfg.universe_mode}_fig1_explanatory_and_factors.png",
    )
    fig2_path = plot_oos_ablation(
        oos_1d,
        oos_21d,
        fig_dir / f"{cfg.universe_mode}_fig2_oos_ablation.png",
    )
    fig3_path = plot_attribution_and_opt(
        active_decomp,
        opt_decomp,
        str(latest_dt.date()),
        fig_dir / f"{cfg.universe_mode}_fig3_risk_attribution_opt.png",
    )
    print(f"Charts saved to: {fig_dir}")

    report_path = cfg.reports_dir / f"{cfg.universe_mode}_mvp_report.md"
    cols_show = [
        "portfolio",
        "model",
        "n_obs",
        "bias",
        "ci_low",
        "ci_high",
        "qlike",
        "mean_pred_vol",
        "realized_vol",
    ]
    lines = [
        f"# Barra CNE5 {cfg.universe_mode.upper()} 验证报告（含 VRA、周度块、LW 收缩与可视化，{latest_dt.date()}）",
        "",
        "## 1. 样本与截面解释力",
        f"- 样本区间：`{cfg.start_date}` ~ `{cfg.end_date}`（WLS 有效交易日：{exp_summary['n_days']} 天）",
        f"- 平均每日估计池股票数：`{exp_summary['mean_n_est']:.1f}`",
        f"- 日频截面加权 $R^2$ 均值：**{exp_summary['mean_r2']:.2%}**（中位数：**{exp_summary['median_r2']:.2%}**，调整 $R^2$ 均值：{exp_summary['mean_adj_r2']:.2%}）",
        "",
        f"![截面解释力与纯因子累计收益](figures/{fig1_path.name})",
        "",
        "### 因子截面显著性统计",
        _df_to_md(exp_summary["factor_t_stats"]),
        "",
        "## 2. 样本外 1 日非重叠风险预测消融（Naive vs Barra-Base vs Barra-VRA）",
        _df_to_md(oos_1d[cols_show]) if not oos_1d.empty else "样本期不足。",
        "",
        "## 3. 样本外 21 日非重叠风险预测消融（Naive vs Barra-Base vs Barra-Blk5 vs Barra-Hyb-LW）",
        _df_to_md(oos_21d[cols_show]) if not oos_21d.empty else "样本期不足。",
        "",
        f"![样本外风险预测消融对比](figures/{fig2_path.name})",
        "",
        f"## 4. 组合主动风险归因与 CVXPY 优化示例（{latest_dt.date()}，Barra-VRA 年化口径）",
        f"- **非约束 Top-30 动量等权组合**（相对市值基准）：年化主动跟踪误差 **{active_decomp['total_vol']:.2%}**（共同因子风险占 **{active_decomp['factor_var_pct']:.1f}%**，特质风险占 **{active_decomp['specific_var_pct']:.1f}%**）",
        f"- **CVXPY 风格/行业中性增强组合**（Size/Beta 主动暴露 <= 0.05，行业 <= 0.02）：年化主动跟踪误差压降至 **{opt_decomp['total_vol']:.2%}**（因子占 **{opt_decomp['factor_var_pct']:.1f}%**，特质占 **{opt_decomp['specific_var_pct']:.1f}%**）",
        "",
        f"![组合主动风险拆解与优化对比](figures/{fig3_path.name})",
        "",
        "### Top-30 动量组合主要主动风险来源（前 8 因子）",
        _df_to_md(active_decomp["factor_contributions"].head(8)),
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to: {report_path}")


if __name__ == "__main__":
    main()
