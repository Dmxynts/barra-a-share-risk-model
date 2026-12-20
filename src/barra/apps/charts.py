"""Publication-grade static charts for Barra CNE5 empirical validation reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

# Institutional muted color palette (non-default, high print/readability contrast)
NAVY = "#1B365D"
SLATE = "#4A77A8"
TERRACOTTA = "#C85A32"
SAGE = "#2E7D6B"
AMBER = "#B8860B"
MUTED_GRAY = "#7A869A"
PLUM = "#6B4C7A"
TEAL = "#2C7A7B"
GRID_GRAY = "#E5E7EB"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "grid.color": GRID_GRAY,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
        }
    )


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.8)
    ax.set_axisbelow(True)


def plot_explanatory_and_factors(
    diagnostics_df: pl.DataFrame,
    factor_returns_df: pl.DataFrame,
    out_path: Path,
) -> Path:
    """Plot daily cross-sectional R2 and cumulative pure CNE5 style factor returns."""
    _apply_style()
    diag = diagnostics_df.to_pandas()
    diag["trade_date"] = pd.to_datetime(diag["trade_date"])
    diag = diag.sort_values("trade_date")

    fac = factor_returns_df.to_pandas()
    fac["trade_date"] = pd.to_datetime(fac["trade_date"])
    fac = fac.sort_values("trade_date")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.35]}
    )

    # Top panel: Daily R2 and 21-day rolling mean
    r2_pct = diag["r2"] * 100.0
    r2_roll = r2_pct.rolling(21, min_periods=5).mean()
    mean_r2 = float(r2_pct.mean())
    ax1.plot(diag["trade_date"], r2_pct, color="#94A3B8", alpha=0.45, linewidth=0.8, label="日频截面加权 $R^2$")
    ax1.plot(diag["trade_date"], r2_roll, color=NAVY, linewidth=1.8, label="21 日移动平均")
    ax1.axhline(mean_r2, color=TERRACOTTA, linestyle="--", linewidth=1.2, label=f"全样本均值 ({mean_r2:.2f}%)")
    ax1.set_ylabel("解释力 $R^2$ (%)")
    ax1.set_title("图 1A：沪深 300 日频截面 WLS 解释力 $R^2$ 时序演变")
    ax1.set_ylim(0, max(90.0, float(r2_pct.quantile(0.99)) + 5.0))
    ax1.legend(loc="upper right", ncol=3)
    _clean_axes(ax1)

    # Bottom panel: Cumulative pure style factor returns
    style_palette = [
        ("SIZE", NAVY, "市值 (SIZE)"),
        ("BETA", TERRACOTTA, "贝塔 (BETA)"),
        ("MOMENTUM", SAGE, "动量 (MOMENTUM)"),
        ("BTOP", SLATE, "估值 (BTOP)"),
        ("EARNYILD", AMBER, "盈利收益 (EARNYILD)"),
        ("RESVOL", PLUM, "残差波动 (RESVOL)"),
        ("LIQUIDITY", TEAL, "流动性 (LIQUIDITY)"),
    ]
    for col, color, label in style_palette:
        if col in fac.columns:
            cum = ((1.0 + fac[col].fillna(0.0)).cumprod() - 1.0) * 100.0
            ax2.plot(fac["trade_date"], cum, color=color, linewidth=1.5, label=label)

    ax2.axhline(0.0, color="#64748B", linewidth=0.8, linestyle=":")
    ax2.set_ylabel("纯因子累计收益 (%)")
    ax2.set_title("图 1B：主要 Barra CNE5 纯风格因子累计收益曲线（剥离行业与其余风格）")
    ax2.legend(loc="upper left", ncol=4)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    _clean_axes(ax2)

    fig.tight_layout(pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_ablation_panel(
    ax_bias: plt.Axes,
    ax_qlike: plt.Axes,
    df: pd.DataFrame,
    model_specs: list[tuple[str, str, str]],
    title_prefix: str,
) -> None:
    portfolios = sorted(df["portfolio"].unique().tolist())
    x = np.arange(len(portfolios))
    n_models = len(model_specs)
    width = 0.72 / n_models

    ci_low = float(df["ci_low"].iloc[0])
    ci_high = float(df["ci_high"].iloc[0])
    ax_bias.axhspan(ci_low, ci_high, color="#DBEAFE", alpha=0.55, label=f"95% CI [{ci_low:.2f}, {ci_high:.2f}]")
    ax_bias.axhline(1.0, color="#334155", linestyle="--", linewidth=1.0)

    for m_idx, (m_key, m_label, color) in enumerate(model_specs):
        sub = df[df["model"] == m_key].set_index("portfolio").reindex(portfolios)
        offset = (m_idx - (n_models - 1) / 2.0) * width
        b_vals = sub["bias"].to_numpy(dtype=np.float64)
        q_vals = sub["qlike"].to_numpy(dtype=np.float64)
        bars_b = ax_bias.bar(x + offset, b_vals, width=width, color=color, label=m_label, alpha=0.92)
        bars_q = ax_qlike.bar(x + offset, q_vals, width=width, color=color, label=m_label, alpha=0.92)
        for bar in bars_b:
            h = bar.get_height()
            if np.isfinite(h):
                ax_bias.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.015,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                )
        for bar in bars_q:
            h = bar.get_height()
            if np.isfinite(h):
                ax_qlike.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.03,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                )

    ax_bias.set_xticks(x)
    ax_bias.set_xticklabels(portfolios, rotation=12)
    ax_bias.set_ylabel("Bias Statistic ($B$)")
    ax_bias.set_title(f"{title_prefix} — 预测偏差 Bias（越接近 1.0 越准）")
    ax_bias.set_ylim(0.55, max(1.52, float(df["bias"].max()) + 0.24))
    ax_bias.legend(loc="upper right", ncol=2, fontsize=7.5)
    _clean_axes(ax_bias)

    ax_qlike.set_xticks(x)
    ax_qlike.set_xticklabels(portfolios, rotation=12)
    ax_qlike.set_ylabel("QLIKE 损失（越低越优）")
    ax_qlike.set_title(f"{title_prefix} — 方差评分 QLIKE")
    ax_qlike.set_ylim(0.0, float(df["qlike"].max()) * 1.28)
    ax_qlike.legend(loc="upper right", ncol=2, fontsize=7.5)
    _clean_axes(ax_qlike)


def plot_oos_ablation(
    oos_1d_df: pd.DataFrame,
    oos_21d_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot 2x2 grid comparing Bias & QLIKE across models on 1-day and 21-day horizons."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))

    specs_1d = [
        ("Naive-Sample", "Naive-Sample", MUTED_GRAY),
        ("Barra-Base", "Barra-Base", SLATE),
        ("Barra-VRA", "Barra-VRA", NAVY),
    ]
    specs_21d = [
        ("Naive-Sample", "Naive-Sample", MUTED_GRAY),
        ("Barra-Base", "Barra-Base (NW2)", SLATE),
        ("Barra-Blk5", "Barra-Blk5", SAGE),
        ("Barra-Hyb-LW", "Barra-Hyb-LW", TERRACOTTA),
    ]

    _plot_ablation_panel(
        axes[0, 0],
        axes[0, 1],
        oos_1d_df,
        specs_1d,
        f"图 2A：1 日非重叠预测 (n={int(oos_1d_df['n_obs'].iloc[0])})",
    )
    _plot_ablation_panel(
        axes[1, 0],
        axes[1, 1],
        oos_21d_df,
        specs_21d,
        f"图 2B：21 日非重叠预测 (n={int(oos_21d_df['n_obs'].iloc[0])})",
    )

    fig.tight_layout(pad=1.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_attribution_and_opt(
    active_decomp: dict[str, object],
    opt_decomp: dict[str, object],
    latest_date_str: str,
    out_path: Path,
) -> Path:
    """Plot Top-8 active risk factor contributions and pre/post CVXPY TE decomposition."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    top8 = active_decomp["factor_contributions"].head(8).iloc[::-1]
    colors_bar = [TERRACOTTA if v >= 0 else SLATE for v in top8["ctr_pct"]]
    bars = ax1.barh(top8["factor"], top8["ctr_pct"], color=colors_bar, alpha=0.9)
    for bar in bars:
        w = bar.get_width()
        ax1.text(
            w + (0.8 if w >= 0 else -0.8),
            bar.get_y() + bar.get_height() / 2.0,
            f"{w:.1f}%",
            va="center",
            ha="left" if w >= 0 else "right",
            fontsize=8.2,
        )
    ax1.set_xlabel("对主动跟踪误差的风险贡献占比 CTR (%)")
    ax1.set_title(f"图 3A：非约束 Top-30 动量组合主动风险前 8 因子 ({latest_date_str})")
    ax1.set_xlim(0, max(15.0, float(top8["ctr_pct"].max()) * 1.18))
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, axis="x", alpha=0.8)
    ax1.set_axisbelow(True)

    # Right panel: Total active TE split by Factor vs Specific Risk (using variance shares * total_vol)
    labels = ["非约束 Top-30 动量\n(主动等权)", "CVXPY 风格/行业中性\n(TE 最小化约束)"]
    decomps = [active_decomp, opt_decomp]
    fac_part = [d["total_vol"] * 100.0 * (d["factor_var_pct"] / 100.0) for d in decomps]
    spec_part = [d["total_vol"] * 100.0 * (d["specific_var_pct"] / 100.0) for d in decomps]
    totals = [d["total_vol"] * 100.0 for d in decomps]

    x = np.arange(len(labels))
    ax2.bar(x, fac_part, width=0.48, color=NAVY, label="共同因子风险贡献", alpha=0.92)
    ax2.bar(x, spec_part, bottom=fac_part, width=0.48, color=SAGE, label="个股特质风险贡献", alpha=0.92)
    for i, (tot, d) in enumerate(zip(totals, decomps)):
        ax2.text(
            i,
            tot + 0.35,
            f"年化 TE = {tot:.2f}%\n(因子 {d['factor_var_pct']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1E293B",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("年化主动跟踪误差 TE (%)")
    ax2.set_title("图 3B：CVXPY 约束优化前后主动跟踪误差拆解对比")
    ax2.set_ylim(0, max(totals) * 1.25)
    ax2.legend(loc="upper right")
    _clean_axes(ax2)

    fig.tight_layout(pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path
