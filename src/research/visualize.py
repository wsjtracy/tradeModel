"""Visualization helpers for quantitative research reports."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest.engine import BacktestResult, TradeRecord
from src.backtest.metrics import trades_to_df

plt.rcParams["figure.facecolor"] = "#0f172a"
plt.rcParams["axes.facecolor"] = "#1e293b"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.labelcolor"] = "#e2e8f0"
plt.rcParams["xtick.color"] = "#94a3b8"
plt.rcParams["ytick.color"] = "#94a3b8"
plt.rcParams["text.color"] = "#f1f5f9"
plt.rcParams["grid.color"] = "#334155"
plt.rcParams["grid.alpha"] = 0.5


def plot_portfolio_equity_drawdown(
    eq_df: pd.DataFrame,
    splits: Dict[str, str],
    out_path: Path,
    title: str = "Portfolio Equity Curve & Drawdown (50x Isolated, Net of Fees & Funding)",
) -> None:
    daily = eq_df.set_index("datetime")["equity"].resample("1D").last().dropna()
    peaks = daily.cummax()
    dd = (daily - peaks) / peaks * 100.0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.4, 1]})
    fig.subplots_adjust(hspace=0.10)

    is_end = pd.Timestamp(splits["in_sample_end"], tz="UTC")
    oos1_end = pd.Timestamp(splits["oos1_end"], tz="UTC")

    for ax in (ax1, ax2):
        ax.axvspan(daily.index.min(), is_end, color="#3b82f6", alpha=0.07, label="In-Sample (IS)")
        ax.axvspan(is_end, oos1_end, color="#eab308", alpha=0.08, label="OOS1 Validation")
        ax.axvspan(oos1_end, daily.index.max(), color="#22c55e", alpha=0.09, label="Blind Holdout (OOS2)")
        ax.axvline(is_end, color="#eab308", ls="--", lw=1.2, alpha=0.8)
        ax.axvline(oos1_end, color="#22c55e", ls="--", lw=1.2, alpha=0.8)
        ax.grid(True)

    ax1.plot(daily.index, daily.values, color="#38bdf8", lw=2.0, label="Portfolio Equity (USDT)")
    ax1.set_ylabel("Equity (USDT)")
    ax1.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor="#475569", ncol=4, fontsize=9)

    ax2.fill_between(dd.index, dd.values, 0, color="#f43f5e", alpha=0.45)
    ax2.plot(dd.index, dd.values, color="#fb7185", lw=1.2)
    ax2.set_ylabel("Drawdown (%)")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_per_asset_equity(
    results: Dict[str, BacktestResult],
    splits: Dict[str, str],
    out_path: Path,
) -> None:
    colors = {"BTCUSDT": "#f59e0b", "ETHUSDT": "#818cf8", "SOLUSDT": "#2dd4bf", "BNBUSDT": "#facc15"}
    fig, ax = plt.subplots(figsize=(13, 5.5))
    is_end = pd.Timestamp(splits["in_sample_end"], tz="UTC")
    oos1_end = pd.Timestamp(splits["oos1_end"], tz="UTC")
    ax.axvline(is_end, color="#eab308", ls="--", lw=1.1, alpha=0.8, label="IS | OOS1")
    ax.axvline(oos1_end, color="#22c55e", ls="--", lw=1.1, alpha=0.8, label="OOS1 | Holdout")

    for sym, res in results.items():
        if res.equity_curve.empty:
            continue
        daily = res.equity_curve.set_index("datetime")["equity"].resample("1D").last().dropna()
        ret = (daily / res.initial_equity - 1.0) * 100.0
        ax.plot(ret.index, ret.values, lw=1.8, color=colors.get(sym, "#e2e8f0"), label=f"{sym} ({ret.iloc[-1]:+.1f}%)")

    ax.axhline(0, color="#64748b", lw=1.0, ls=":")
    ax.set_title("Per-Asset Cumulative Return % (IS / OOS1 / Blind Holdout)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Cumulative Return (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor="#475569")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_monthly_heatmap(eq_df: pd.DataFrame, out_path: Path) -> None:
    daily = eq_df.set_index("datetime")["equity"].resample("1D").last().dropna()
    monthly_eq = daily.resample("ME").last()
    monthly_ret = monthly_eq.pct_change() * 100.0
    # Compute first month relative to initial equity
    if len(monthly_eq) > 0:
        monthly_ret.iloc[0] = (monthly_eq.iloc[0] / daily.iloc[0] - 1.0) * 100.0

    piv = pd.DataFrame({"year": monthly_ret.index.year, "month": monthly_ret.index.month, "ret": monthly_ret.values})
    mat = piv.pivot(index="year", columns="month", values="ret").reindex(columns=range(1, 13))

    fig, ax = plt.subplots(figsize=(12, 3.6))
    vals = mat.to_numpy(dtype=np.float64)
    vmax = max(np.nanmax(np.abs(vals)), 5.0)
    im = ax.imshow(vals, cmap="RdYlGn", aspect="auto", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(12))
    ax.set_xticklabels([f"{m:02d}" for m in range(1, 13)])
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels([str(y) for y in mat.index])
    ax.set_title("Monthly Net Returns Heatmap (%)", fontsize=13, fontweight="bold")

    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if not np.isnan(v):
                txt_col = "#0f172a" if abs(v) < vmax * 0.65 else "#ffffff"
                ax.text(j, i, f"{v:+.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_col)

    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_trade_diagnostics(trades: List[TradeRecord], out_path: Path) -> None:
    df = trades_to_df(trades)
    if df.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # 1. R-multiple distribution
    rs = df["r_multiple"].to_numpy()
    axes[0].hist(rs, bins=30, color="#38bdf8", edgecolor="#0f172a", alpha=0.85)
    axes[0].axvline(0, color="#f43f5e", ls="--", lw=1.2)
    axes[0].axvline(rs.mean(), color="#22c55e", ls="-", lw=1.5, label=f"Mean: {rs.mean():+.3f}R")
    axes[0].set_title("Trade R-Multiple Distribution")
    axes[0].set_xlabel("R-Multiple (Net)")
    axes[0].legend(facecolor="#0f172a", edgecolor="#475569")
    axes[0].grid(True)

    # 2. MFE vs MAE scatter
    colors = np.where(df["net_pnl"] > 0, "#22c55e", "#f43f5e")
    axes[1].scatter(df["mae_r"], df["mfe_r"], c=colors, alpha=0.6, s=20)
    axes[1].set_title("MFE vs MAE (in R)")
    axes[1].set_xlabel("MAE (R)")
    axes[1].set_ylabel("MFE (R)")
    axes[1].grid(True)

    # 3. Gross PnL vs Costs vs Net PnL
    labels = ["Gross PnL", "Fees Paid", "Funding Net", "Net PnL"]
    values = [df["gross_pnl"].sum(), -df["fees_paid"].sum(), df["funding_pnl"].sum(), df["net_pnl"].sum()]
    b_cols = ["#38bdf8", "#f97316", "#eab308", "#22c55e" if values[3] >= 0 else "#f43f5e"]
    axes[2].bar(labels, values, color=b_cols, alpha=0.9)
    axes[2].axhline(0, color="#94a3b8", lw=0.8)
    axes[2].set_title("Cost Attribution (USDT)")
    axes[2].grid(True, axis="y")
    for idx, v in enumerate(values):
        axes[2].text(idx, v, f"{v:+.0f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sample_trades(
    kline_df: pd.DataFrame,
    trades: List[TradeRecord],
    out_path: Path,
    max_trades: int = 3,
) -> None:
    if not trades:
        return
    # Pick top 2 winning OOS trades and 1 losing OOS trade for honest illustration
    wins = sorted([t for t in trades if t.net_pnl > 0], key=lambda x: x.r_multiple, reverse=True)
    losses = sorted([t for t in trades if t.net_pnl < 0], key=lambda x: x.r_multiple)
    chosen: List[TradeRecord] = []
    if wins:
        chosen.append(wins[0])
    if len(wins) > 1:
        chosen.append(wins[min(2, len(wins) - 1)])
    if losses:
        chosen.append(losses[0])
    chosen = chosen[:max_trades]
    if not chosen:
        return

    fig, axes = plt.subplots(len(chosen), 1, figsize=(13, 3.8 * len(chosen)))
    if len(chosen) == 1:
        axes = [axes]

    k = kline_df.set_index("datetime")
    for ax, tr in zip(axes, chosen):
        s_dt = tr.entry_time - pd.Timedelta(hours=10)
        e_dt = tr.exit_time + pd.Timedelta(hours=6)
        sub = k.loc[s_dt:e_dt]
        if sub.empty:
            continue
        ax.plot(sub.index, sub["close"], color="#cbd5e1", lw=1.2, label="Close")
        ax.fill_between(sub.index, sub["low"], sub["high"], color="#475569", alpha=0.35)
        ax.axhline(tr.entry_price, color="#38bdf8", ls="--", lw=1.1, label=f"Entry {tr.entry_price:.1f}")
        ax.axhline(tr.stop_price, color="#f43f5e", ls="--", lw=1.1, label=f"SL {tr.stop_price:.1f}")
        ax.scatter([tr.entry_time], [tr.entry_price], color="#38bdf8", marker="^" if tr.direction > 0 else "v", s=90, zorder=5)
        ax.scatter([tr.exit_time], [tr.exit_price], color="#22c55e" if tr.net_pnl > 0 else "#f43f5e", marker="o", s=80, zorder=5, label=f"Exit ({tr.exit_reason}) {tr.r_multiple:+.2f}R")
        dir_str = "LONG" if tr.direction > 0 else "SHORT"
        ax.set_title(f"{tr.symbol} {dir_str} | {tr.wave_phase} | {tr.trigger_type} | Net {tr.r_multiple:+.2f}R ({tr.net_pnl:+.1f} USDT)", fontsize=11, fontweight="bold")
        ax.legend(loc="best", facecolor="#0f172a", edgecolor="#475569", fontsize=8.5, ncol=4)
        ax.grid(True)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
