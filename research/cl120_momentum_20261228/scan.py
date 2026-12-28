"""CL120 momentum horizons and aggregation, on frozen local Tushare closes."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import date
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from etf_rotation.backtest import run_backtest
from etf_rotation.config import ETF_NAMES, PORTFOLIO_ETF_NAMES
from etf_rotation.data import _normalize_history
from etf_rotation.factors import FactorSpec, compute_factor
from etf_rotation.ivol_filter import market_ivol_filter
from etf_rotation.mean_reversion import ReversionRule, reversion_states
from etf_rotation.portfolio_strategy import portfolio_signals
from etf_rotation.risk_strategy import BOND, RiskConfig, risk_score_components, weekly_signal_dates
from etf_rotation.strategy_state import load_rotation_state
from research_overfitting_audit import CoreAudit, simulate, statistics


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "cl120_momentum_20261228"
END = date(2026, 12, 25)
START = date(2018, 1, 1)
SAT = "512890"
DEFAULT = RiskConfig.current_default()
PERIODS = {
    "2018+": ("2018", "2026"), "2022+": ("2022", "2026"),
    "2018–21": ("2018", "2021"), "2022–24": ("2022", "2024"),
    "2025+": ("2025", "2026"), "2026": ("2026", "2026"),
}


@dataclass(frozen=True)
class Case:
    method: str
    windows: tuple[int, ...]
    gate: int = 40
    fast_weight: float = 0.0
    ma_strength: float = 0.5

    @property
    def key(self) -> str:
        windows = "_".join(map(str, self.windows))
        return f"{self.method}_{windows}_g{self.gate}_w{self.fast_weight:g}_ma{self.ma_strength:g}"


BASE = Case("pair", (20, 40))
REFERENCE = {
    BASE: "默认 20/40",
    Case("pair", (10, 20), 20): "10/20｜20日门槛",
    Case("pair", (10, 20)): "10/20｜40日门槛",
    Case("pair", (15, 30), 30): "15/30｜30日门槛",
    Case("pair", (15, 30)): "15/30｜40日门槛",
    Case("raw", (5, 20, 40), fast_weight=.2): "5/20/40｜原始收益",
    Case("scaled", (5, 20, 40), fast_weight=.2): "5/20/40｜按周期缩放",
    Case("blocks", (5, 20, 40), fast_weight=.2): "5/20/40｜分段计分",
    Case("acceleration", (5, 20, 40), fast_weight=.25): "20/40＋5日加速度",
    Case("ensemble", (10, 15, 20, 30, 40)): "三组动量平均",
}


def specifications():
    cases = set(REFERENCE)
    pair_grid = product([5, 8, 10, 12, 13, 15, 17, 20, 23], [15, 18, 20, 22, 25, 27, 30, 33, 35, 40, 45, 50])
    for short, long in pair_grid:
        if short < long:
            cases.update((Case("pair", (short, long), long), Case("pair", (short, long))))
    for method in ("raw", "scaled"):
        for fast, medium, slow, weight in product((3, 5, 7), (15, 20, 25), (30, 40, 50), (.10, .20, .35)):
            cases.add(Case(method, (fast, medium, slow), fast_weight=weight))
    for fast, slow, weight in product((3, 5, 7), (30, 40, 50), (.10, .20, .35)):
        cases.add(Case("blocks", (fast, 20, slow), fast_weight=weight))
    for fast, weight in product((3, 5, 7), (.125, .25, .375)):
        cases.add(Case("acceleration", (fast, 20, 40), fast_weight=weight))
    for case in REFERENCE:
        cases.update(replace(case, ma_strength=strength) for strength in (0., .25, .75))
    return [BASE, *sorted(cases - {BASE}, key=lambda case: case.key)]


def read_prices():
    closes = {}
    for symbol in PORTFOLIO_ETF_NAMES:
        old_path = ROOT / "data" / "dec14_review_20261214" / f"quotes_{symbol}.csv"
        current_path = ROOT / "data" / "cache" / f"tushare_{symbol}_hfq.csv"
        old = _normalize_history(pd.read_csv(old_path), symbol)
        current = _normalize_history(pd.read_csv(current_path), symbol).loc[:str(END)]
        common = old.index.intersection(current.index)
        if common.empty or current.index[-1] != pd.Timestamp(END):
            raise ValueError(f"{symbol} 行情重叠区为空或缺少截止日报价")
        np.testing.assert_allclose(old.loc[common, "close"], current.loc[common, "close"], rtol=1e-9)
        closes[symbol] = pd.concat([old.loc[old.index < current.index[0], "close"], current["close"]])
    return pd.DataFrame(closes, index=closes["510300"].index).loc["2016-11-27":].rename_axis("date")


class Study:
    def __init__(self, prices, state):
        self.prices = prices
        self.core = prices[list(ETF_NAMES)]
        self.state = replace(state, historical_anchors=(), selection_anchor_date=END, initial_risky_selection=())
        self.engine = CoreAudit(self.core)
        self.risk = self.core.columns.drop(BOND)
        self.factors = {}
        self.vol = self.factor("volatility", 60)
        self.trend = self.factor("trend", 40)
        self.reversion = self.factor("ma_zscore", 20)
        self.ivol = market_ivol_filter(self.core, state.ivol_policy, hypothetical_history=True).eligibility_mask
        self.decisions = weekly_signal_dates(self.core.index)
        dividend = state.dividend_policy
        self.satellite = reversion_states(prices[[SAT]], SAT, ReversionRule(
            dividend.ma_days, dividend.entry_deviation, dividend.exit_deviation, dividend.max_holding_days
        ), self.decisions)
        self.satellite_weight = dividend.max_weight
        state_changes = self.satellite.active.ne(self.satellite.active.shift(fill_value=False))
        assert self.satellite.index[state_changes].isin(self.decisions).all()

    def factor(self, name, days):
        spec = FactorSpec(name, days)
        if spec not in self.factors:
            self.factors[spec] = compute_factor(self.core, spec)
        return self.factors[spec]

    def momentum(self, days):
        return self.factor("momentum", days)

    def score(self, case, cfg):
        w = case.fast_weight
        a, b = case.windows[:2]
        if case.method == "pair":
            mixed = .5 * self.momentum(a) + .5 * self.momentum(b)
        elif case.method == "ensemble":
            mixed = sum(self.momentum(h) for h in (10, 20, 15, 30, 20, 40)) / 6
        elif case.method == "blend":
            slow = .5 * self.momentum(20) + .5 * self.momentum(40)
            fast = .5 * self.momentum(a) + .5 * self.momentum(2 * a)
            mixed = (1 - w) * slow + w * fast
        elif case.method == "smooth":
            radius = case.windows[2]
            # Average neighboring lookbacks with triangular weights, then keep the 40-day gate.
            mixed = sum((radius + 1 - abs(offset)) * (self.momentum(a + offset) + self.momentum(b + offset))
                        for offset in range(-radius, radius + 1)) / (2 * (radius + 1) ** 2)
        elif case.method == "acceleration" or case.method.startswith("style_"):
            mixed = .5 * self.momentum(20) + .5 * self.momentum(40)
        else:
            c = case.windows[2]
            weights = (w, (1 - w) / 2, (1 - w) / 2)
            if case.method == "raw":
                components = [self.momentum(h) for h in (a, b, c)]
            elif case.method == "scaled":
                components = [self.momentum(h) * np.sqrt(40 / h) for h in (a, b, c)]
            else:
                log_a, log_b, log_c = [np.log1p(self.momentum(h)) for h in (a, b, c)]
                components = [log_a * np.sqrt(40 / a), (log_b - log_a) * np.sqrt(40 / (b - a)),
                              (log_c - log_b) * np.sqrt(40 / (c - b))]
            mixed = sum(weight * move for weight, move in zip(weights, components))
        # Score only where the relevant gate's lookback has quotes. Gate positivity is checked separately.
        mixed = mixed.where(self.momentum(case.gate).notna())
        result = risk_score_components(mixed, mixed, self.vol, cfg, self.reversion)
        score = result["score"]
        if case.method == "acceleration":
            recent = np.log1p(self.momentum(a))
            earlier = np.log1p(self.momentum(b)) - recent
            volatility = self.vol.clip(lower=.05) * np.sqrt((a + a * a / (b - a)) / 252)
            signal = ((recent - earlier * a / (b - a)) / volatility).clip(-2, 2) / 2
            dispersion = result["base_score"][self.risk].std(axis=1, ddof=1).fillna(0.)
            score = score + signal.fillna(0.).mul(w * dispersion, axis=0)
        if case.method.startswith("style_"):
            groups = {
                "style_cn": self.state.ivol_policy.comparison_symbols,
                "style_foreign": ("159941", "513520", "513180"),
                "style_commodity": ("518880", "159980", "159985"),
                "style_all": self.risk,
            }
            scope = list(groups[case.method])
            denominator = self.vol[scope].clip(lower=.05) * np.sqrt(a / 252)
            impulse = (np.log1p(self.momentum(a)[scope]) / denominator).clip(-2, 2) / 2
            dispersion = result["base_score"][self.risk].std(axis=1, ddof=1).fillna(0.)
            score.loc[:, scope] += impulse.fillna(0.).mul(w * dispersion, axis=0)
        return score

    def eligibility(self, case, score):
        return (self.momentum(case.gate).gt(0) & self.trend.gt(0) & self.vol.gt(0)
                & self.ivol & score.notna())

    def targets(self, case, budget=.08):
        # CoreAudit checks cfg.long_momentum_days for qualification even when supplied a separate score.
        cfg = replace(DEFAULT, target_vol=budget, long_momentum_days=case.gate,
                      short_momentum_days=min(case.windows[0], case.gate - 1),
                      ma_reversion_strength=case.ma_strength)
        score = self.score(case, cfg)
        targets = self.engine.signals(cfg, eligibility_mask=self.ivol, score_override=score)
        full = targets.copy()
        cash = (1 - full.sum(axis=1)).clip(lower=0)
        sleeve = (cash + full[BOND]).clip(upper=self.satellite_weight).where(self.satellite.loc[full.index, "active"], 0.)
        full[BOND] -= (sleeve - cash).clip(lower=0)
        full[SAT] = sleeve
        return full, score

    def validate(self, targets, ledger):
        bundle = portfolio_signals(self.core, self.prices[[SAT]], self.state,
                                    hypothetical_satellite_history=True, hypothetical_universe_history=True,
                                    hypothetical_ivol_history=True)
        pd.testing.assert_frame_equal(targets, bundle.signals, atol=2e-14)
        official = run_backtest(bundle.prices, bundle.signals, START, END)
        np.testing.assert_allclose(ledger.returns, official.equity.daily_return, atol=2e-14, rtol=0)
        old = pd.read_csv(ROOT / "research" / "hang_seng_20261223" / "default_returns.csv", index_col="date").base
        actual = pd.Series(ledger.returns, index=ledger.dates.strftime("%Y-%m-%d"))
        np.testing.assert_allclose(actual.loc[old.index], old, atol=2e-14, rtol=0)

    def validate_variants(self, case, full):
        # Check the audited execution against the production backtest.
        ledger = simulate(self.prices, full, START)
        official = run_backtest(self.prices, full, START, END)
        np.testing.assert_allclose(ledger.returns, official.equity.daily_return, atol=2e-14, rtol=0)
        if case.method == "pair" and case.gate == case.windows[-1]:
            cfg = replace(DEFAULT, short_momentum_days=case.windows[0], long_momentum_days=case.gate)
            bundle = portfolio_signals(self.core, self.prices[[SAT]], self.state, cfg,
                                        hypothetical_satellite_history=True, hypothetical_universe_history=True,
                                        hypothetical_ivol_history=True)
            pd.testing.assert_frame_equal(full, bundle.signals, atol=2e-14)
        else:
            # No future observations should alter earlier scores or the buffered selection path.
            cut = "2024-12-27"
            truncated = Study(self.prices.loc[:cut], self.state)
            historical, _ = truncated.targets(case)
            pd.testing.assert_frame_equal(historical, full.loc[:cut], atol=2e-14)


def daily_returns(ledger, cost):
    return pd.Series((1 + ledger.gross) * (1 - ledger.turnover * cost / 10_000) - 1, index=ledger.dates)


def metrics(ledger, key, *, delay=0, budget=.08):
    rows = []
    turnover = pd.Series(ledger.turnover, index=ledger.dates)
    for cost in (5, 10, 20):
        daily = daily_returns(ledger, cost)
        for period, (left, right) in PERIODS.items():
            r = daily.loc[left:right]
            weekly = r.add(1).groupby(r.index.to_period("W-FRI")).prod().sub(1)
            rows.append({"case": key, "cost_bps": cost, "period": period, "budget": budget, "delay": delay,
                         **statistics(r), "annual_turnover": turnover.loc[r.index].sum() * 252 / len(r),
                         "positive_weeks": weekly.gt(0).mean(), "skips_total": ledger.skipped})
    return rows


def signal_diagnostics(study, case, full, score, base_targets):
    # 5 sessions from the executable next close, using future prices only as diagnostic labels.
    prices = study.core[study.risk]
    label = prices.shift(-6) / prices.shift(-1) - 1
    valid_score = score[study.risk]
    base = base_targets[study.risk].gt(1e-10)
    chosen = full[study.risk].gt(1e-10)
    short_gate_only = chosen & ~study.momentum(40).loc[chosen.index, study.risk].gt(0)
    rows = []
    shifts = []
    for day in chosen.loc["2022":].index:
        a = valid_score.loc[day]
        b = label.loc[day]
        valid = a.notna() & b.notna()
        rho = a[valid].rank().corr(b[valid].rank()) if valid.sum() >= 5 else np.nan
        added = chosen.loc[day] & ~base.loc[day] & b.notna()
        removed = base.loc[day] & ~chosen.loc[day] & b.notna()
        added_m = b[added].mean()
        removed_m = b[removed].mean()
        early_m = b[short_gate_only.loc[day] & b.notna()].mean()
        rows.append((day, rho, bool(chosen.loc[day].ne(base.loc[day]).any()), added_m - removed_m, early_m))
        if added.any() and removed.any():
            shifts.append({"case": case.key, "signal_date": day, "entered": ",".join(added.index[added]),
                           "displaced": ",".join(removed.index[removed]), "entered_forward_5d": added_m,
                           "displaced_forward_5d": removed_m, "difference": added_m - removed_m})
    diag = pd.DataFrame(rows, columns=["date", "ic", "changed", "swap_edge", "early_edge"])
    scored = diag["swap_edge"].dropna()
    return {"case": case.key, "rank_ic_5d": diag.ic.mean(), "ic_weeks": diag.ic.notna().sum(),
            "sets_changed_pct": diag.changed.mean(), "paired_swap_weeks": len(scored),
            "paired_swap_avg": scored.mean(), "paired_swap_win_rate": scored.gt(0).mean(),
            "early_weeks": diag.early_edge.notna().sum(), "early_avg_5d": diag.early_edge.mean()}, shifts


def stress_returns(prices, returns):
    # Condition on the same market days for every alternative, with no signal use of these labels.
    market = prices["510300"].pct_change(fill_method=None).reindex(returns.index)
    market = market.loc["2022":]
    rows = []
    for tag, days in (
        ("沪深300最强10%交易日", market.index[market.ge(market.quantile(.90))]),
        ("沪深300最弱10%交易日", market.index[market.le(market.quantile(.10))]),
    ):
        for key in REFERENCE:
            rows.append({"case": key.key, "condition": tag, "days": len(days),
                         "portfolio_daily_mean": returns.loc[days, key.key].mean(),
                         "market_daily_mean": market.loc[days].mean()})
    return pd.DataFrame(rows)


def supplementary():
    study = Study(read_prices(), load_rotation_state(ROOT / "data" / "rotation_state.json"))
    cases = [Case("raw", (f, m, s), fast_weight=w)
             for f, m, s, w in product((3, 5, 7), (19, 20, 21), (39, 40, 41), (.05, .10, .15))]
    cases += [Case("raw", (f, 20, 40), fast_weight=w)
              for f, w in product((4, 6), (.05, .10, .15))]
    cases += [Case("smooth", (m, s, radius)) for m, s, radius in product((19, 20, 21), (39, 40, 41), (0, 1, 2, 3))]
    cases += [Case("blend", (f, 20, 40), fast_weight=w) for f, w in product((8, 10, 12), (.1, .2, .3))]
    rows = []
    for i, case in enumerate(cases, 1):
        full, _ = study.targets(case)
        ledger = simulate(study.prices, full, START)
        extra = {"method": case.method, "windows": "-".join(map(str, case.windows)), "fast": case.windows[0],
                 "second": case.windows[1], "third": case.windows[2], "fast_weight": case.fast_weight}
        rows.extend({**extra, **record} for record in metrics(ledger, case.key))
        if i % 50 == 0 or i == len(cases):
            print(f"Supplementary {i}/{len(cases)}", flush=True)
    results = pd.DataFrame(rows)
    recentered = results.loc[results.case.eq(Case("smooth", (20, 40, 0)).key)].reset_index(drop=True)
    known = pd.read_csv(OUT / "metrics.csv").query("case == @BASE.key").reset_index(drop=True)
    np.testing.assert_allclose(recentered[["annual", "sharpe", "drawdown"]],
                               known[["annual", "sharpe", "drawdown"]], atol=2e-14, rtol=0)
    results.to_csv(OUT / "supplementary.csv", index=False)


def style_supplement():
    study = Study(read_prices(), load_rotation_state(ROOT / "data" / "rotation_state.json"))
    cases = [Case(f"style_{group}", (fast, 20, 40), fast_weight=weight)
             for group, fast, weight in product(("cn", "foreign", "commodity", "all"), (3, 5, 7), (.10, .20, .30))]
    rows = []
    for case in cases:
        full, _ = study.targets(case)
        ledger = simulate(study.prices, full, START)
        rows.extend({"group": case.method, "fast": case.windows[0], "strength": case.fast_weight, **record}
                    for record in metrics(ledger, case.key))
    pd.DataFrame(rows).to_csv(OUT / "by_asset_class.csv", index=False)
    print(f"Asset classes {len(cases)}/{len(cases)}", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    state = load_rotation_state(ROOT / "data" / "rotation_state.json")
    study = Study(read_prices(), state)
    designs = specifications()
    index = [{**asdict(case), "case": case.key, "label": REFERENCE.get(case, ""),
              "short": case.windows[0], "long": case.windows[-1],
              "medium": case.windows[1] if len(case.windows) == 3 else None} for case in designs]
    pd.DataFrame(index).to_csv(OUT / "cases.csv", index=False, encoding="utf-8-sig")
    (OUT / "manifest.json").write_text(json.dumps({
        "start": START.isoformat(), "cutoff": END.isoformat(), "cases": len(designs),
        "core_parameters": asdict(DEFAULT), "ivol": state.ivol_policy.metadata(),
        "satellite": state.dividend_policy.metadata(), "live_anchors_used": False,
        "cost_bps": [5, 10, 20], "rank_reference": list(ETF_NAMES), "periods": PERIODS,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    data, returns, checks, events = [], {}, [], []
    base_targets = None
    sensitivity = []
    for i, case in enumerate(designs, 1):
        full, score = study.targets(case)
        ledger = simulate(study.prices, full, START)
        data.extend(metrics(ledger, case.key))
        returns[case.key] = daily_returns(ledger, 5)
        if case == BASE:
            base_targets = full
            study.validate(full, ledger)
        if case in REFERENCE:
            check, case_events = signal_diagnostics(study, case, full, score, base_targets)
            checks.append(check)
            events.extend(case_events)
            for budget in (.07, .09):
                alt, _ = study.targets(case, budget)
                sensitivity.extend(metrics(simulate(study.prices, alt, START), case.key, budget=budget))
            delayed = simulate(study.prices, full, START, extra_delay=1)
            sensitivity.extend(metrics(delayed, case.key, delay=1))
        if case in {Case("pair", (10, 20), 20), Case("pair", (15, 30)),
                    Case("scaled", (5, 20, 40), fast_weight=.2),
                    Case("acceleration", (5, 20, 40), fast_weight=.25)}:
            study.validate_variants(case, full)
        if i % 50 == 0 or i == len(designs):
            print(f"{i}/{len(designs)}", flush=True)
    daily = pd.DataFrame(returns)
    pd.DataFrame(data).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(OUT / "execution_sensitivity.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "score_diagnostics.csv", index=False)
    pd.DataFrame(events).to_csv(OUT / "switches.csv", index=False)
    daily.to_csv(OUT / "returns_5bps.csv", index_label="date")
    stress_returns(study.prices, daily).to_csv(OUT / "market_tails.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplementary", action="store_true", help="Run the follow-up near-default grids")
    parser.add_argument("--by-asset-class", action="store_true", help="Test small fast overlays across fixed ETF groups")
    args = parser.parse_args()
    if args.by_asset_class:
        style_supplement()
    elif args.supplementary:
        supplementary()
    else:
        main()
