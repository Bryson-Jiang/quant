"""Local parameter sensitivity checks for the current CL120 pool."""
import argparse
from dataclasses import replace
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from etf_rotation.backtest import run_backtest
from etf_rotation.config import ETF_NAMES, PORTFOLIO_ETF_NAMES
from etf_rotation.data import _normalize_history
from etf_rotation.ivol_filter import market_ivol_filter
from etf_rotation.portfolio_strategy import portfolio_signals
from etf_rotation.risk_strategy import RiskConfig
from etf_rotation.strategy_state import load_rotation_state
from research_overfitting_audit import CoreAudit, satellite_targets, simulate, statistics
from etf_rotation.mean_reversion import ReversionRule

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "cl120_surface_20261224"
END = date(2026, 12, 22)
START = date(2018, 1, 1)
SAT = "512890"
DEFAULT = RiskConfig.current_default()
CENTERS = {"short": 20, "long": 40, "ivol": 120, "q": .75,
           "budget": .08, "strength": .50, "ma": 200, "exit": .04,
           "trend": 40, "buffer": 4}
GRIDS = {
    "mom": ("short", [15, 17, 20, 23, 25], "long", [30, 35, 40, 45, 50]),
    "ivol": ("ivol", [80, 100, 120, 140, 160], "q", [.65, .70, .75, .80, .85]),
    "risk": ("budget", [.06, .07, .08, .09, .10], "strength", [.25, .375, .50, .625, .75]),
    "sat": ("ma", [160, 180, 200, 220, 240], "exit", [.02, .03, .04, .05, .06]),
}
PERIODS = {"2018+": ("2018", "2026"), "2018–21": ("2018", "2021"),
           "2022+": ("2022", "2026"), "2022–24": ("2022", "2024"),
           "2025+": ("2025", "2026")}


def read_prices():
    closes = {}
    for code in PORTFOLIO_ETF_NAMES:
        old = _normalize_history(pd.read_csv(ROOT / "data" / "dec14_review_20261214" / f"quotes_{code}.csv"), code)
        current = _normalize_history(pd.read_csv(ROOT / "data" / "cache" / f"tushare_{code}_hfq.csv"), code)
        common = old.index.intersection(current.index)
        np.testing.assert_allclose(old.loc[common, "close"], current.loc[common, "close"], rtol=1e-9)
        assert pd.Timestamp(END) in current.index
        closes[code] = pd.concat([old.loc[old.index < current.index[0], "close"], current["close"]])
    return pd.DataFrame(closes, index=closes["510300"].index).loc["2016-11-27":str(END)].rename_axis("date")


def designs():
    for family, (x, xs, y, ys) in GRIDS.items():
        for a, b in product(xs, ys):
            yield family, {x: a, y: b}
    for short, long, ivol, budget in product([17, 20, 23], [35, 40, 45], [100, 120, 140], [.07, .08, .09]):
        yield "joint", {"short": short, "long": long, "ivol": ivol, "budget": budget}
    for key, values in {"trend": [30, 35, 40, 45, 50], "buffer": [3, 4, 5, 6]}.items():
        for value in values:
            yield key, {key: value}


def main(*, fine=False):
    OUT.mkdir(parents=True, exist_ok=True)
    prices = read_prices()
    state = load_rotation_state(ROOT / "data" / "rotation_state.json")
    study = replace(state, historical_anchors=(), selection_anchor_date=END, initial_risky_selection=())
    core = prices[list(ETF_NAMES)]
    engine = CoreAudit(core)
    filters, ledgers, rows = {}, {}, []
    tests = (("mom_fine", {"short": s, "long": l})
             for s, l in product(range(17, 24), range(37, 44))) if fine else designs()
    for family, changes in tests:
        p = {**CENTERS, **changes}
        base = p == CENTERS
        key = tuple(p.values())
        if key not in ledgers:
            cfg = replace(DEFAULT, short_momentum_days=p["short"], long_momentum_days=p["long"],
                          target_vol=p["budget"], ma_reversion_strength=p["strength"],
                          trend_days=p["trend"], rank_buffer_size=p["buffer"])
            ivol_key = (p["ivol"], p["q"])
            ivol_policy = replace(state.ivol_policy, window=p["ivol"], max_normalized_rank=p["q"])
            if ivol_key not in filters:
                filters[ivol_key] = market_ivol_filter(core, ivol_policy, hypothetical_history=True).eligibility_mask
            targets = engine.signals(cfg, eligibility_mask=filters[ivol_key])
            full = satellite_targets(prices, targets, prices[[SAT]], ReversionRule(p["ma"], 0., p["exit"], None))
            ledger = simulate(prices, full, START)
            check_case = not fine and family in GRIDS and len(ledgers) in {0, 25, 50, 75}
            if base or check_case:
                dividend = replace(state.dividend_policy, ma_days=p["ma"], exit_deviation=p["exit"])
                official = portfolio_signals(core, prices[[SAT]],
                                             replace(study, ivol_policy=ivol_policy, dividend_policy=dividend), cfg,
                                             hypothetical_universe_history=True, hypothetical_satellite_history=True,
                                             hypothetical_ivol_history=True)
                pd.testing.assert_frame_equal(full, official.signals, check_like=True, atol=2e-14)
                if base:
                    check = run_backtest(official.prices, official.signals, START, END)
                    np.testing.assert_allclose(ledger.returns, check.equity.daily_return, atol=2e-14, rtol=0)
                    previous = pd.read_csv(ROOT / "research" / "hang_seng_20261223" / "default_returns.csv").base
                    np.testing.assert_allclose(ledger.returns, previous, atol=2e-14, rtol=0)
            ledgers[key] = ledger
        ledger = ledgers[key]
        for cost in (5, 20):
            daily = pd.Series((1 + ledger.gross) * (1 - ledger.turnover * cost / 10000) - 1, index=ledger.dates)
            for period, (left, right) in PERIODS.items():
                rows.append({"family": family, "default": base, "period": period, "cost_bps": cost,
                             **p, **statistics(daily.loc[left:right])})
    result = pd.DataFrame(rows)
    result.to_csv(OUT / ("momentum_fine.csv" if fine else "metrics.csv"), index=False)
    print(f"{len(ledgers)} distinct configurations")
    if not fine:
        plot(result)


def plot(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 4, figsize=(15.2, 7.4), layout="constrained")
    fig.suptitle("CL120 默认值附近的夏普比率｜行情截至 2026-12-22", fontsize=17, fontweight="bold", x=.04, ha="left")
    studies = result[result.cost_bps.eq(5)]
    caption = {"mom": ("动量窗口", "短动量（日）", "长动量（日）"),
               "ivol": ("市场 IVOL", "回归窗口（日）", "允许排名上限"),
               "risk": ("仓位与短均线反转", "核心波动预算", "反转强度"),
               "sat": ("红利低波反转", "均线窗口（日）", "退出偏离")}
    norm = TwoSlopeNorm(vmin=-.5, vcenter=0, vmax=.5)
    for i, period in enumerate(("2018+", "2022+")):
        for j, (family, (x, xs, y, ys)) in enumerate(GRIDS.items()):
            ax = axes[i, j]
            sub = studies[studies.period.eq(period) & studies.family.eq(family)]
            values = sub.pivot(index=y, columns=x, values="sharpe").reindex(index=ys, columns=xs)
            center = float(sub.loc[sub.default, "sharpe"].iloc[0])
            delta = values.to_numpy() - center
            image = ax.imshow(delta, cmap="RdBu_r", norm=norm, aspect="equal", origin="lower")
            for row, col in np.ndindex(values.shape):
                ax.text(col, row, f"{values.iloc[row,col]:.2f}", ha="center", va="center", fontsize=10,
                        color="white" if abs(delta[row,col]) > .22 else "#112132")
            ax.add_patch(plt.Rectangle((xs.index(CENTERS[x])-.5, ys.index(CENTERS[y])-.5), 1, 1,
                                       fill=False, edgecolor="#111827", linewidth=2))
            title, xlabel, ylabel = caption[family]
            labels = lambda key, numbers: [f"{v:.0%}" if key in ("q", "budget", "exit") else f"{v:.3g}"
                                           for v in numbers]
            ax.set_xticks(range(len(xs)), labels(x, xs))
            ax.set_yticks(range(len(ys)), labels(y, ys))
            ax.set(xlabel=xlabel, ylabel=ylabel)
            ax.set_title(f"{period[:-1]} 年起 · {title}", loc="left", fontweight="bold", fontsize=11)
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=axes.ravel(), fraction=.018, pad=.016, extend="both",
                 label="相对默认夏普的差值（黑框为默认值）")
    fig.savefig(OUT / "surface.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fine", action="store_true", help="One-day steps around 20 / 40")
    main(fine=parser.parse_args().fine)
