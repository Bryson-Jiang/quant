"""Evaluate 513600 in CL120. Outputs and candidate quotes are local to this study."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from etf_rotation.backtest import run_backtest
from etf_rotation.config import BENCHMARK, ETF_NAMES, PORTFOLIO_ETF_NAMES
from etf_rotation.data import _normalize_history, load_symbol, tushare_code
from etf_rotation.portfolio_strategy import load_portfolio_data, portfolio_signals
from etf_rotation.strategy_state import load_rotation_state
from research_cl120_pool_expansion import Client


ROOT = Path(__file__).resolve().parent
END = date(2026, 12, 22)
START = date(2018, 1, 1)
HISTORY = START - timedelta(days=400)
OUT = ROOT / "output" / "hang_seng_20261223"
OLD = ROOT / "data" / "dec14_review_20261214"
LIVE = ROOT / "data" / "cache"
CACHE = ROOT / "data" / "hang_seng_20261223"
CANDIDATE = "513600"
TECH = "513180"
SATELLITE = "512890"
NAMES = {**PORTFOLIO_ETF_NAMES, CANDIDATE: "恒生指数ETF（南方）"}
CASES = {"base": list(ETF_NAMES), "add": [*ETF_NAMES, CANDIDATE],
         "replace": [s for s in ETF_NAMES if s != TECH] + [CANDIDATE]}
LABELS = {"base": "当前池", "add": "加入 513600", "replace": "513600 替换 513180"}


def download():
    prices = load_symbol(CANDIDATE, HISTORY, END, CACHE)
    if pd.Timestamp(END) not in prices.index:
        prices = load_symbol(CANDIDATE, HISTORY, END, CACHE, refresh=True)
    if pd.Timestamp(END) not in prices.index:
        raise ValueError(f"{CANDIDATE} 缺少 {END} 收盘报价")
    path = CACHE / "recent_liquidity.csv"
    if not path.exists():
        client = Client()
        params = {"ts_code": tushare_code(CANDIDATE), "start_date": "20261001", "end_date": "20261222"}
        daily = client.query("fund_daily", params, "ts_code,trade_date,amount")
        daily.sort_values("trade_date").to_csv(path, index=False, encoding="utf-8-sig")


def price_history():
    closes, availability = {}, []
    for symbol in PORTFOLIO_ETF_NAMES:
        old = _normalize_history(pd.read_csv(OLD / f"quotes_{symbol}.csv"), symbol)
        current = _normalize_history(pd.read_csv(LIVE / f"tushare_{symbol}_hfq.csv"), symbol).loc[:str(END)]
        common = old.index.intersection(current.index)
        np.testing.assert_allclose(old.loc[common, "close"], current.loc[common, "close"], rtol=1e-9)
        combined = pd.concat([old.loc[old.index < current.index[0], "close"], current["close"]])
        closes[symbol] = combined
        availability.append((symbol, str(combined.index[0].date()), str(combined.index[-1].date())))
    closes[CANDIDATE] = load_symbol(CANDIDATE, HISTORY, END, CACHE, offline=True)
    availability.append((CANDIDATE, str(closes[CANDIDATE].index[0].date()), str(closes[CANDIDATE].index[-1].date())))
    if any(last != str(END) for _, _, last in availability):
        raise ValueError("行情截止日不一致")
    pd.DataFrame(availability, columns=["symbol", "first", "last"]).to_csv(OUT / "coverage.csv", index=False)
    prices = pd.DataFrame(closes, index=closes[BENCHMARK].index).loc[str(HISTORY):str(END)]
    prices.index.name = "date"
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("行情日期乱序或有重复")
    return prices


def build(prices, state, key):
    # Replay the current rules from their own historical targets in all counterfactuals.
    study_state = replace(state, core_symbols=tuple(CASES[key]), historical_anchors=(),
                          selection_anchor_date=END, initial_risky_selection=())
    return portfolio_signals(prices, prices[[SATELLITE]], study_state,
                             hypothetical_universe_history=True, hypothetical_ivol_history=True,
                             hypothetical_satellite_history=True)


def measures(equity):
    daily = equity.daily_return
    nav = (1 + daily).cumprod()
    return {
        "total_return": nav.iloc[-1] - 1,
        "annual_return": nav.iloc[-1] ** (252 / len(daily)) - 1,
        "volatility": daily.std() * np.sqrt(252),
        "sharpe": np.sqrt(252) * daily.mean() / daily.std(),
        "max_drawdown": (nav / nav.cummax().clip(lower=1) - 1).min(),
        "annual_turnover": equity.turnover.sum() * 252 / len(daily),
    }


def exposure(result, key, start):
    weights = result.weights.loc[start:]
    tech = weights.get(TECH, pd.Series(0.0, index=weights.index))
    candidate = weights.get(CANDIDATE, pd.Series(0.0, index=weights.index))
    hk = tech + candidate
    hhi = weights.drop(columns=[TECH, CANDIDATE], errors="ignore").pow(2).sum(axis=1) + hk.pow(2)
    days = candidate > 1e-9
    return {"case": key, "start": start, "candidate_days": int(days.sum()),
            "candidate_day_pct": days.mean(), "candidate_episodes": int((days & ~days.shift(fill_value=False)).sum()),
            "candidate_weight": candidate.mean(), "candidate_weight_when_held": candidate[days].mean(),
            "tech_day_pct": tech.gt(1e-9).mean(), "tech_weight": tech.mean(),
            "both_days": int((days & tech.gt(1e-9)).sum()), "hk_days_pct": hk.gt(1e-9).mean(),
            "hk_mean": hk.mean(), "hk_max": hk.max(), "grouped_hhi": hhi.mean()}


def correlations(prices):
    returns = prices.pct_change(fill_method=None)
    rows = []
    for symbol in PORTFOLIO_ETF_NAMES:
        pair = returns[[CANDIDATE, symbol]].loc["2022":].dropna()
        recent = pair.tail(252)
        weekly = prices[[CANDIDATE, symbol]].resample("W-FRI").last().pct_change(fill_method=None).loc["2022":].dropna()
        rolling = pair[CANDIDATE].rolling(126).corr(pair[symbol]).dropna()
        stress = pair.loc[returns[BENCHMARK].reindex(pair.index) <= returns[BENCHMARK].loc["2022":].quantile(.10)]
        rows.append({"symbol": symbol, "name": NAMES[symbol], "days": len(pair),
                     "daily_rho": pair[CANDIDATE].corr(pair[symbol]),
                     "weekly_rho": weekly[CANDIDATE].corr(weekly[symbol]),
                     "recent252_rho": recent[CANDIDATE].corr(recent[symbol]),
                     "down_a_share_rho": stress[CANDIDATE].corr(stress[symbol]),
                     "down_days": len(stress), "rolling126_p10": rolling.quantile(.10),
                     "rolling126_p90": rolling.quantile(.90)})
    return pd.DataFrame(rows).sort_values("daily_rho", ascending=False), returns


def paired_intervals(returns):
    rng = np.random.default_rng(513600)
    matrix = returns.loc["2022":, ["base", "add", "replace"]].to_numpy()
    growth = np.log1p(matrix)
    rows = []
    for block in (20, 60, 120):
        start = rng.integers(len(matrix), size=(2000, int(np.ceil(len(matrix) / block)), 1))
        indices = ((start + np.arange(block)) % len(matrix)).reshape(2000, -1)[:, :len(matrix)]
        gains = np.expm1(growth[indices].mean(axis=1) * 252)
        for i, key in enumerate(("add", "replace"), 1):
            lo, median, hi = np.quantile(gains[:, i] - gains[:, 0], [.025, .5, .975])
            rows.append({"case": key, "block_days": block, "lo": lo, "median": median, "hi": hi})
    return pd.DataFrame(rows)


def plots(results, table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False})
    colors = {"base": "#526478", "add": "#1962bd", "replace": "#e08733"}
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]}, layout="constrained")
    for key, result in results.items():
        nav = (1 + result.equity.daily_return.loc["2022":]).cumprod()
        axes[0].plot(nav.index, (nav - 1) * 100, label=LABELS[key], c=colors[key], lw=1.7)
        dd = nav / nav.cummax().clip(lower=1) - 1
        axes[1].plot(dd.index, dd * 100, c=colors[key], lw=1.2)
    axes[0].set_title("CL120 恒生指数扩池对照｜2022 至 2026-12-22", loc="left", fontweight="bold")
    axes[0].set_ylabel("累计收益（%）")
    axes[0].legend(loc="upper left", frameon=False, ncol=3)
    axes[1].set_ylabel("收盘回撤（%）")
    axes[1].set_xlabel("各方案沿用历史持仓，当期净值归一。单边成本 5 bp。")
    for axis in axes:
        axis.grid(alpha=.22)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "backtest.png", dpi=165)
    plt.close(fig)

    columns = ["daily_rho", "weekly_rho", "recent252_rho", "down_a_share_rho"]
    data = table[columns].to_numpy()
    fig, axis = plt.subplots(figsize=(8.1, 8.8), layout="constrained")
    view = axis.imshow(data, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    axis.set_yticks(range(len(table)), [f"{s}  {n}" for s, n in zip(table.symbol, table.name)])
    axis.set_xticks(range(len(columns)), ["日频", "周频", "近252日", "沪深300最差10%日"])
    axis.set_title("513600 与 CL120 池内 ETF 的收益相关性｜2022 至 2026-12-22", loc="left",
                   fontweight="bold", pad=15)
    for i, values in enumerate(data):
        for j, value in enumerate(values):
            axis.text(j, i, f"{value:.2f}", ha="center", va="center",
                      color="white" if abs(value) > .57 else "#14293f", fontsize=10)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0)
    fig.colorbar(view, ax=axis, fraction=.035, pad=.035)
    fig.savefig(OUT / "correlations.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="获取 513600 的 Tushare 行情")
    args = parser.parse_args()
    if args.download:
        download()
    OUT.mkdir(parents=True, exist_ok=True)
    prices = price_history()
    state = load_rotation_state(ROOT / "data" / "rotation_state.json")
    table, asset_returns = correlations(prices)
    table.to_csv(OUT / "correlations.csv", index=False, encoding="utf-8-sig")
    runs, metrics, exposures = {}, [], []
    periods = {"2018+": ("2018", str(END)), "2022+": ("2022", str(END)),
               "2018–2021": ("2018", "2021"), "2022–2024": ("2022", "2024"),
               "2025–2026": ("2025", str(END)), "2026": ("2026", str(END))}
    for key in CASES:
        bundle = build(prices, state, key)
        # A truncated Friday must give identical past targets, including the rank buffer.
        audit_day = "2024-12-27"
        clipped = build(prices.loc[:audit_day], state, key)
        pd.testing.assert_frame_equal(clipped.signals, bundle.signals.loc[:audit_day])
        for cost in (5, 20):
            result = run_backtest(bundle.prices, bundle.signals, START, END, fee_bps=0, slippage_bps=cost)
            if cost == 5:
                runs[key] = result
                exposures.extend(exposure(result, key, start) for start in ("2018", "2022"))
                result.weights.to_csv(OUT / f"weights_{key}.csv")
                result.trades.to_csv(OUT / f"trades_{key}.csv", index=False)
            for period, (left, right) in periods.items():
                metrics.append({"mode": "hypothetical", "case": key, "cost_bps": cost, "period": period,
                                **measures(result.equity.loc[left:right])})

    # Verify the current default replay from live inputs, with its original activation dates.
    prod_start = date(2022, 1, 1)
    live_core, live_satellite = load_portfolio_data(prod_start, END, LIVE, offline=True)
    official = portfolio_signals(live_core, live_satellite, state)
    pd.testing.assert_frame_equal(official.signals, portfolio_signals(
        prices.reindex(live_core.index), live_satellite, state).signals, check_freq=False)
    prod_core = live_core.assign(**{CANDIDATE: prices[CANDIDATE].reindex(live_core.index)})
    activation = replace(state.universe_policy, added_symbols=(TECH, CANDIDATE))
    alt_state = replace(state, core_symbols=tuple(CASES["add"]), universe_policy=activation)
    parallel = portfolio_signals(prod_core, live_satellite, alt_state)
    pd.testing.assert_frame_equal(official.signals.loc[:"2026-11-05"],
                                  parallel.signals[official.signals.columns].loc[:"2026-11-05"])
    for key, bundle in (("base", official), ("add", parallel)):
        result = run_backtest(bundle.prices, bundle.signals, prod_start, END)
        for period, left in (("2022+", "2022"), ("2026-11-09+", "2026-11-09")):
            metrics.append({"mode": "actual_activation_dates", "case": key, "cost_bps": 5, "period": period,
                            **measures(result.equity.loc[left:])})
        result.weights.loc["2026-11-09":].to_csv(OUT / f"dated_weights_{key}.csv")
        result.trades.to_csv(OUT / f"dated_trades_{key}.csv", index=False)
        result.equity.to_csv(OUT / f"dated_equity_{key}.csv")

    performance = pd.DataFrame(metrics)
    performance.to_csv(OUT / "performance.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(exposures).to_csv(OUT / "exposures.csv", index=False, encoding="utf-8-sig")
    returns = pd.DataFrame({key: result.equity.daily_return for key, result in runs.items()})
    returns.to_csv(OUT / "returns.csv")
    paired_intervals(returns).to_csv(OUT / "paired_intervals.csv", index=False)
    joined = asset_returns.loc["2022":].join(returns, how="inner")
    tails = []
    for symbol in (BENCHMARK, TECH):
        tail = joined.loc[joined[symbol] <= joined[symbol].quantile(.10)]
        tails.append({"shock": symbol, "days": len(tail), "shock_return": tail[symbol].mean(),
                      **tail[[CANDIDATE, TECH, *CASES]].mean().to_dict()})
    pd.DataFrame(tails).to_csv(OUT / "down_days.csv", index=False)
    plots(runs, table)
    print(performance.to_string(index=False))


if __name__ == "__main__":
    main()
