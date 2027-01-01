"""Performance metrics, trade diagnostics, and Monte Carlo bootstrap."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.backtest.engine import BacktestResult, TradeRecord


def trades_to_df(trades: List[TradeRecord]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    return pd.DataFrame([t.__dict__ for t in trades])


def compute_metrics(res: BacktestResult) -> Dict[str, Any]:
    trades = res.trades
    eq_df = res.equity_curve
    init_eq = res.initial_equity
    fin_eq = res.final_equity
    net_ret_pct = (fin_eq / max(init_eq, 1e-9) - 1.0) * 100.0

    if eq_df.empty or len(eq_df) < 2:
        return {
            "symbol": res.symbol,
            "trades": 0,
            "net_return_pct": 0.0,
            "cagr_pct": 0.0,
            "max_dd_pct": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "calmar": 0.0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_r": 0.0,
            "avg_win_r": 0.0,
            "avg_loss_r": 0.0,
            "payoff_ratio": 0.0,
            "total_fees": 0.0,
            "total_funding": 0.0,
            "gross_pnl": 0.0,
            "net_pnl": 0.0,
            "cost_drag_pct": 0.0,
            "avg_margin_roi_pct": 0.0,
            "liquidations": res.liquidation_count,
            "fill_rate_pct": 0.0,
        }

    eq = eq_df["equity"].to_numpy(dtype=np.float64)
    peaks = np.maximum.accumulate(eq)
    dd = np.where(peaks > 0, (eq - peaks) / peaks, 0.0)
    max_dd_pct = float(abs(dd.min()) * 100.0)

    # Daily equity returns for Sharpe / Sortino
    daily = eq_df.set_index("datetime")["equity"].resample("1D").last().dropna()
    days = max((eq_df["datetime"].iloc[-1] - eq_df["datetime"].iloc[0]).total_seconds() / 86400.0, 1.0)
    years = days / 365.25
    cagr_pct = ((max(fin_eq, 1e-9) / max(init_eq, 1e-9)) ** (1.0 / max(years, 1e-6)) - 1.0) * 100.0

    d_ret = daily.pct_change().dropna().to_numpy(dtype=np.float64)
    if len(d_ret) > 2 and d_ret.std() > 1e-12:
        sharpe = float((d_ret.mean() / d_ret.std()) * np.sqrt(365.0))
    else:
        sharpe = 0.0
    down = d_ret[d_ret < 0]
    if len(down) > 2 and down.std() > 1e-12:
        sortino = float((d_ret.mean() / down.std()) * np.sqrt(365.0))
    else:
        sortino = 0.0
    calmar = float(cagr_pct / max(max_dd_pct, 0.01))

    fill_rate = (res.pending_filled / res.pending_placed * 100.0) if res.pending_placed > 0 else 100.0

    if not trades:
        return {
            "symbol": res.symbol,
            "trades": 0,
            "net_return_pct": round(net_ret_pct, 2),
            "cagr_pct": round(cagr_pct, 2),
            "max_dd_pct": round(max_dd_pct, 2),
            "sharpe": round(sharpe, 2),
            "sortino": round(sortino, 2),
            "calmar": round(calmar, 2),
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_r": 0.0,
            "avg_win_r": 0.0,
            "avg_loss_r": 0.0,
            "payoff_ratio": 0.0,
            "total_fees": 0.0,
            "total_funding": 0.0,
            "gross_pnl": 0.0,
            "net_pnl": 0.0,
            "cost_drag_pct": 0.0,
            "avg_margin_roi_pct": 0.0,
            "liquidations": res.liquidation_count,
            "fill_rate_pct": round(fill_rate, 1),
        }

    net_pnls = np.array([t.net_pnl for t in trades], dtype=np.float64)
    gross_pnls = np.array([t.gross_pnl for t in trades], dtype=np.float64)
    fees = np.array([t.fees_paid for t in trades], dtype=np.float64)
    funds = np.array([t.funding_pnl for t in trades], dtype=np.float64)
    rs = np.array([t.r_multiple for t in trades], dtype=np.float64)
    m_rois = np.array([t.margin_roi_pct for t in trades], dtype=np.float64)

    wins = rs[net_pnls > 0]
    losses = rs[net_pnls <= 0]
    win_rate = len(wins) / len(rs) * 100.0
    avg_win_r = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss_r = float(losses.mean()) if len(losses) > 0 else 0.0
    payoff = abs(avg_win_r / avg_loss_r) if abs(avg_loss_r) > 1e-9 else 0.0

    gross_win_usd = float(net_pnls[net_pnls > 0].sum())
    gross_loss_usd = float(abs(net_pnls[net_pnls <= 0].sum()))
    pf = (gross_win_usd / gross_loss_usd) if gross_loss_usd > 1e-9 else (99.0 if gross_win_usd > 0 else 0.0)

    total_fees = float(fees.sum())
    total_fund = float(funds.sum())
    total_gross = float(gross_pnls.sum())
    total_net = float(net_pnls.sum())
    cost_drag = ((total_fees - total_fund) / max(abs(total_gross), 1.0)) * 100.0

    return {
        "symbol": res.symbol,
        "trades": len(trades),
        "net_return_pct": round(net_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "win_rate_pct": round(win_rate, 1),
        "profit_factor": round(pf, 2),
        "expectancy_r": round(float(rs.mean()), 3),
        "avg_win_r": round(avg_win_r, 2),
        "avg_loss_r": round(avg_loss_r, 2),
        "payoff_ratio": round(payoff, 2),
        "total_fees": round(total_fees, 2),
        "total_funding": round(total_fund, 2),
        "gross_pnl": round(total_gross, 2),
        "net_pnl": round(total_net, 2),
        "cost_drag_pct": round(cost_drag, 1),
        "avg_margin_roi_pct": round(float(m_rois.mean()), 1),
        "liquidations": res.liquidation_count,
        "fill_rate_pct": round(fill_rate, 1),
    }


def monte_carlo_bootstrap(trades: List[TradeRecord], initial_equity: float = 10_000.0, n_runs: int = 1000, seed: int = 42) -> Dict[str, float]:
    """Bootstrap trade R-multiples / percentage returns to estimate MaxDD & final equity CI."""
    if len(trades) < 10:
        return {"ret_p5": 0.0, "ret_p50": 0.0, "ret_p95": 0.0, "dd_p5": 0.0, "dd_p50": 0.0, "dd_p95": 0.0}
    rng = np.random.default_rng(seed)
    rs = np.array([t.r_multiple for t in trades], dtype=np.float64)
    # Approximate risk fraction per trade
    risk_fracs = np.array([t.risk_usd / max(initial_equity, 1.0) for t in trades], dtype=np.float64)
    avg_risk = float(np.clip(np.median(risk_fracs), 0.005, 0.03))
    step_rets = np.clip(rs * avg_risk, -0.5, 2.0)

    n_t = len(step_rets)
    finals = np.empty(n_runs, dtype=np.float64)
    max_dds = np.empty(n_runs, dtype=np.float64)
    for i in range(n_runs):
        sample = rng.choice(step_rets, size=n_t, replace=True)
        eq = np.cumprod(1.0 + sample)
        peaks = np.maximum.accumulate(eq)
        dds = (eq - peaks) / peaks
        finals[i] = (eq[-1] - 1.0) * 100.0
        max_dds[i] = abs(dds.min()) * 100.0

    return {
        "ret_p5": round(float(np.percentile(finals, 5)), 1),
        "ret_p50": round(float(np.percentile(finals, 50)), 1),
        "ret_p95": round(float(np.percentile(finals, 95)), 1),
        "dd_p5": round(float(np.percentile(max_dds, 5)), 1),
        "dd_p50": round(float(np.percentile(max_dds, 50)), 1),
        "dd_p95": round(float(np.percentile(max_dds, 95)), 1),
    }


def trade_breakdown(trades: List[TradeRecord], by: str) -> pd.DataFrame:
    df = trades_to_df(trades)
    if df.empty or by not in df.columns:
        return pd.DataFrame()
    g = df.groupby(by, observed=False).agg(
        trades=("net_pnl", "count"),
        win_rate=("net_pnl", lambda s: round((s > 0).mean() * 100, 1)),
        avg_r=("r_multiple", lambda s: round(s.mean(), 3)),
        sum_r=("r_multiple", lambda s: round(s.sum(), 2)),
        net_pnl=("net_pnl", lambda s: round(s.sum(), 2)),
        fees=("fees_paid", lambda s: round(s.sum(), 2)),
    )
    return g.sort_values("sum_r", ascending=False)
