"""Evaluate position exits and multi-asset exposure limits around CL120."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from etf_rotation.backtest import run_backtest
from etf_rotation.factors import FactorSpec, compute_factor
from etf_rotation.mean_reversion import defensive_funding_targets
from etf_rotation.risk_overlay import COMMODITIES, ExitRule, RiskForecast, StyleRule, apply_style_limits, fund_defense
from etf_rotation.risk_strategy import BOND
from research_cl120_pool_expansion import BASE, protected
from research_joint_data import write_json
from research_overfitting_audit import Ledger
from research_volume_cl120 import COSTS, END, PERIODS, START, SWITCH, Data, Study, load_data, returns, statistics_rows

OUT = Path(__file__).resolve().parent / 'output/risk_overlay_20261129'
EPS = 1e-10


@dataclass(frozen=True)
class Case:
    name: str
    title: str
    time: ExitRule | None = None
    style: StyleRule | None = None


DEFAULT = Case('default', 'CL120')
TIME = (
    Case('loss5_half', '成本止损 5%／减半', ExitRule('loss', .05)),
    Case('loss8_half', '成本止损 8%／减半', ExitRule('loss', .08)),
    Case('loss5_full', '成本止损 5%／全卖', ExitRule('loss', .05, 1.)),
    Case('trail4_half', '回撤 4%／减半', ExitRule('trail', .04)),
    Case('trail6_half', '回撤 6%／减半', ExitRule('trail', .06)),
    Case('trail125', '波动止损 1.25 倍／减半', ExitRule('vol_trail', 1.25)),
    Case('trail175', '波动止损 1.75 倍／减半', ExitRule('vol_trail', 1.75)),
    Case('profit8', '固定止盈 8%／减半', ExitRule('profit', .08)),
    Case('profit10', '固定止盈 10%／减半', ExitRule('profit', .10)),
    Case('profit12', '固定止盈 12%／减半', ExitRule('profit', .12)),
    Case('lock8_trail4', '盈利 8% 后回撤 4%／减半', ExitRule('lock_gain', .04, activation_gain=.08)),
)
STYLES = (
    Case('weight35', '股票 35%／商品 25% 上限', style=StyleRule(.35, .25)),
    Case('weight40', '股票 40%／商品 30% 上限', style=StyleRule(.40, .30)),
    Case('weight50', '股票 50%／商品 30% 上限', style=StyleRule(.50, .30)),
    Case('slots2', '核心最多两只股票／空缺防守', style=StyleRule(equity_slots=2)),
    Case('slots2_fill', '核心最多两只股票／合格商品补位', style=StyleRule(equity_slots=2, use_qualified_commodity=True)),
    Case('budget_tight', '股商债风险预算 4.5/3.5/2.5%', style=StyleRule(equity_vol=.045, commodity_vol=.035, bond_vol=.025)),
    Case('budget', '股商债风险预算 5.5/4/3%', style=StyleRule(equity_vol=.055, commodity_vol=.04, bond_vol=.03)),
    Case('budget_loose', '股商债风险预算 6.5/5/3.5%', style=StyleRule(equity_vol=.065, commodity_vol=.05, bond_vol=.035)),
)
FAST = (
    Case('fast6', '全账户短窗波动目标 6%', style=StyleRule(fast_account_vol=.06)),
    Case('fast8', '全账户短窗波动目标 8%', style=StyleRule(fast_account_vol=.08)),
)
JOINT = (
    Case('joint_vol', '波动止损＋股商债风险预算', TIME[5].time, STYLES[6].style),
    Case('joint_profit', '回撤锁盈＋股商仓位上限', TIME[-1].time, STYLES[1].style),
)
ALL = (DEFAULT, *TIME, *STYLES, *FAST, *JOINT)
CASE_BY_NAME = {case.name: case for case in ALL}
MECHANISM = (
    Case('budget_without_bond', '仅限制股商风险', style=StyleRule(equity_vol=.055, commodity_vol=.04)),
    Case('bond_budget_only', '仅限制国债风险', style=StyleRule(bond_vol=.03)),
)


def plan() -> dict:
    return {'cutoff': END, 'start': START, 'switch': SWITCH, 'periods': PERIODS, 'cost_bps': COSTS,
            'cases': [asdict(case) for case in ALL], 'commodities': sorted(COMMODITIES), 'treasury': BOND,
            'exit': ('First crossing of the rule after a real close since the original nonzero holding. '
                     'Next close execution only when earlier than the next planned weekly execution. '
                     'No intraperiod re-entry. Released weight goes to bonds if the signal-day 60d trend allows it.'),
            'event': ('Baseline holdings only, compare through the next scheduled execution close from next close. '
                      'Report negative returns, upper and lower tails, and defense advantage after 20bp each side. '
                      'Compare near misses (0.60–1.00 of threshold) matched by ETF, phase, market and remaining days.'),
            'selection': ('By axis, select highest training Sharpe among rules that increase Sharpe >=.02, '
                          'improve drawdown >=.5 pp and lose at most 1pp CAGR at 20bp. Use baseline if none. '
                          'Freeze after 2021. Also evaluate a priori risk budgets, volatility trail and fixed combinations, '
                          'including a training-exposure-matched scalar de-risking control.'),
            'ablation': ('After the primary grid, remove the bond cap from the middle group budget or keep '
                         'only the bond cap. These mechanism checks do not enter selection.'),
            'stress': ['5/20/35bp', 'one additional execution day', '120-session sleeve covariance',
                       'removed portfolio treasury exposure held in cash',
                       'paired daily block intervals for Sharpe and max drawdown', 'equity+commodity/bond shocks']}


class RiskStudy(Study):
    def __init__(self, data: Data, cov_window=60):
        super().__init__(data)
        self.index = data.prices.index
        self.prices = data.prices.to_numpy(float)
        self.mark = data.prices.ffill(limit=3).to_numpy(float)
        self.forecast = RiskForecast(data.prices, cov_window)
        self.bond_allowed = compute_factor(data.prices[[BOND]], FactorSpec('momentum', 60))[BOND].gt(0).to_numpy()
        returns_1d = data.prices.pct_change(fill_method=None)
        self.prior_vol = returns_1d.rolling(20, min_periods=20).std().shift(1).to_numpy()
        self.market_bullish = compute_factor(data.prices[['510300']], FactorSpec('trend', 40))['510300'].gt(0).to_numpy()

    def limit_slots(self, rule: StyleRule, *, after: str, allow_bond: bool) -> pd.DataFrame:
        core = self.baseline.core_signals.copy()
        equity = core.columns.difference([BOND, *COMMODITIES])
        commodities = list(core.columns.intersection(sorted(COMMODITIES)))
        for day, row in core.loc[after:].iterrows():
            with_equity = row[equity].gt(0)
            if with_equity.sum() <= rule.equity_slots:
                continue
            row = row.copy()
            position = self.index.get_loc(day)
            original = row.reindex(self.data.prices.columns, fill_value=0.).to_numpy(copy=True)
            original[self.forecast.bond] = 0.
            original_sigma = self.forecast.volatility(position, original)
            ranked = self.score.loc[day, with_equity.index[with_equity]].sort_values(ascending=False, kind='stable')
            removed = ranked.index[rule.equity_slots:]
            removed_weight = float(row[removed].sum())
            row.loc[removed] = 0.
            if rule.use_qualified_commodity:
                eligible = self.eligible.loc[day, commodities] & row[commodities].eq(0.)
                candidates = self.score.loc[day, commodities].where(eligible).dropna().sort_index().sort_values(
                    ascending=False, kind='stable')
                if len(candidates):
                    replacement = min(removed_weight, BASE.max_single_risky_weight)
                    row.loc[candidates.index[0]] = replacement
                    removed_weight -= replacement
                    risk = row.reindex(self.data.prices.columns, fill_value=0.).to_numpy(copy=True)
                    risk[self.forecast.bond] = 0.
                    sigma = self.forecast.volatility(position, risk)
                    limit = min(BASE.target_vol, original_sigma)
                    if sigma > limit:
                        risk_core = core.columns.difference([BOND])
                        before = row[risk_core].sum()
                        row.loc[risk_core] *= limit / sigma
                        removed_weight += before - row[risk_core].sum()
            if allow_bond and self.bond_allowed[position]:
                row.loc[BOND] += removed_weight
            core.loc[day] = row
        policy = self.rotation.dividend_policy
        return defensive_funding_targets(self.baseline.prices, core, self.baseline.satellite_states,
                                         policy.symbol, policy.max_weight)

    def planned_targets(self, case: Case, *, after=START, fraction=1., allow_bond=True) -> pd.DataFrame:
        rule = case.style or StyleRule()
        targets = self.baseline.signals.copy()
        if rule.equity_slots is not None:
            targets = self.limit_slots(rule, after=after, allow_bond=allow_bond)
        if not allow_bond:
            targets[BOND] = 0.
        if case.style is not None or fraction != 1.:
            values = targets.to_numpy(copy=True)
            days = self.index.get_indexer(targets.index)
            for k in np.flatnonzero(targets.index >= after):
                day = days[k]
                values[k] = apply_style_limits(values[k], day, self.forecast, rule,
                                               allow_bond and self.bond_allowed[day], fraction=fraction)
            targets.iloc[:, :] = values
        return targets


@dataclass
class Run:
    book: Ledger
    trades: pd.DataFrame
    target: pd.DataFrame


def execution_map(index, target, delay=0):
    locations = index.searchsorted(target.index, side='right') + delay
    return {int(location): (signal, row.to_numpy(float))
            for location, (signal, row) in zip(locations, target.iterrows()) if location < len(index)}


class HoldingState:
    def __init__(self, size: int):
        self.entry = np.full(size, np.nan)
        self.high = self.entry.copy()
        self.age = np.zeros(size, dtype=int)
        self.breached = np.zeros(size, dtype=bool)

    def observe(self, close, held):
        existing = (held > EPS) & np.isfinite(self.entry)
        self.age = np.where(existing, self.age+1, 0)
        self.entry = np.where(held > EPS, np.where(existing, self.entry, close), np.nan)
        self.high = np.where(held > EPS, np.fmax(self.high, close), np.nan)
        self.breached &= existing


def book_with_exits(study: RiskStudy, target: pd.DataFrame, case: Case, *, after=START, delay=0,
                    allow_bond=True, exit_eligibility: np.ndarray | None = None) -> Run:
    date_index = study.index
    if not target.columns.equals(study.data.prices.columns):
        raise ValueError('Targets must follow the price layout')
    first = date_index.searchsorted(START)
    weekly = execution_map(date_index, target, delay)
    weekly_dates = np.asarray(sorted(weekly))
    plan_queue = {}
    num_days, size = len(date_index)-first, len(study.data.prices.columns)
    held = np.zeros(size)
    holding = HoldingState(size)
    blocked = np.zeros(size, dtype=bool)
    gross = np.zeros(num_days)
    turnover = np.zeros(num_days)
    weights = np.zeros((num_days, size))
    audit = []
    skipped = 0
    rule = case.time
    active_day = date_index.searchsorted(after)
    bond = study.forecast.bond
    bond_budget = case.style.bond_vol if case.style else None
    for k, day in enumerate(range(first, len(date_index))):
        if k and (held > 0).any():
            owned = held > 0
            growth = study.mark[day, owned] / study.mark[day-1, owned]
            if not np.isfinite(growth).all():
                raise ValueError(f'Held fund lacks a usable mark on {date_index[day].date()}')
            gross[k] = float(held[owned] @ (growth-1))
            held[owned] *= growth / (1+gross[k])
        desired = None
        pending = plan_queue.pop(day, None)
        if day in weekly:
            signal, desired = weekly[day]
            blocked[:] = False
            kind, names = 'weekly', ''
        elif pending is not None:
            trigger, mask = pending
            signal = date_index[trigger]
            desired = held.copy()
            released = float(desired[mask].sum() * rule.fraction)
            desired[mask] *= 1 - rule.fraction
            limit = study.forecast.bond_ceiling(trigger, bond_budget)
            fund_defense(desired, released, bond, allow_bond and study.bond_allowed[trigger], limit)
            kind = rule.kind
            names = ','.join(study.data.prices.columns[mask])
        if desired is not None:
            if not np.isfinite(desired).all() or np.any(desired < 0) or desired.sum() > 1+1e-8:
                raise ValueError('Infeasible target weights')
            changed = np.abs(desired-held) > EPS
            if np.any(changed & ~np.isfinite(study.prices[day])):
                skipped += 1
                status = 'skipped_no_quote'
            else:
                turnover[k] = np.abs(desired-held).sum()
                held = desired.copy()
                status = 'executed'
            audit.append({'signal_date': signal, 'execution_date': date_index[day], 'kind': kind,
                          'status': status, 'turnover': turnover[k], 'exit_symbols': names})

        holding.observe(study.mark[day], held)
        if rule is not None and day >= active_day:
            ratio = rule.trigger_ratio(study.mark[day], holding.entry, holding.high, study.prior_vol[day])
            observable = study.forecast.risky & (held > EPS) & np.isfinite(study.prices[day])
            breach = (ratio >= 1) & observable
            if exit_eligibility is not None:
                breach &= exit_eligibility[day]
            trigger = breach & ~holding.breached & ~blocked
            holding.breached[observable] = breach[observable]
            due = day + 1 + delay
            next_week = np.searchsorted(weekly_dates, day, side='right')
            next_execution = weekly_dates[next_week] if next_week < len(weekly_dates) else len(date_index)
            if trigger.any() and due < next_execution:
                blocked |= trigger
                plan_queue[due] = (day, trigger)
        weights[k] = held
    book = Ledger(date_index[first:], gross.copy(), gross, turnover, weights, skipped)
    return Run(book, pd.DataFrame(audit), target)


def evaluate(study, case, *, after=START, delay=0, allow_bond=True, fraction=1.) -> Run:
    target = study.planned_targets(case, after=after, allow_bond=allow_bond, fraction=fraction)
    return book_with_exits(study, target, case, after=after, delay=delay, allow_bond=allow_bond)


def holding_history(study: RiskStudy, book: Ledger):
    positions = study.index.get_indexer(book.dates)
    holders = book.weights > EPS
    entry = np.full_like(book.weights, np.nan)
    high = entry.copy()
    age = np.zeros_like(book.weights, dtype=int)
    state = HoldingState(len(study.data.prices.columns))
    for i, day in enumerate(positions):
        state.observe(study.mark[day], book.weights[i])
        entry[i], high[i], age[i] = state.entry, state.high, state.age
    return positions, holders, entry, high, age


def event_panel(study: RiskStudy, base: Run, cases=TIME, exit_masks=None) -> pd.DataFrame:
    positions, holders, entry, high, age = holding_history(study, base.book)
    executed = np.asarray(sorted(execution_map(study.index, base.target)))
    later = executed.searchsorted(positions, side='right')
    next_week = np.r_[executed, len(study.index)][later]
    forward_start = positions + 1
    forward_end = np.minimum(next_week, forward_start + 5)
    usable = (forward_end < len(study.index)) & (forward_end > forward_start)
    quote_ok = np.isfinite(study.prices[positions])
    found = []
    for case in cases:
        gate = True if exit_masks is None or case.name not in exit_masks else exit_masks[case.name][positions]
        ratios = case.time.trigger_ratio(study.mark[positions], entry, high, study.prior_vol[positions])
        breach = (ratios >= 1) & holders & quote_ok & gate
        prior = np.zeros_like(breach)
        prior[1:] = breach[:-1] & (age[1:] > 0)
        candidate = (breach & ~prior) | ((ratios >= .60) & (ratios < 1.) & holders & quote_ok & gate)
        group_rows, members = np.nonzero(candidate & usable[:, None] & study.forecast.risky)
        day = positions[group_rows]
        left, right = forward_start[group_rows], forward_end[group_rows]
        asset_returns = study.prices[right, members] / study.prices[left, members] - 1
        b = study.forecast.bond
        bond_returns = study.prices[right, b] / study.prices[left, b] - 1
        defense_bond = study.bond_allowed[day]
        defensive = np.where(defense_bond, bond_returns, 0.)
        # Selling the ETF is one leg. Buying the treasury fund, if eligible, is the second.
        fee = np.where(defense_bond, 2., 1.) * 20. / 10_000
        use = np.isfinite(asset_returns) & np.isfinite(defensive)
        frame = pd.DataFrame({'case': case.name, 'signal': study.index[day], 'possible_execution': study.index[left],
                              'end': study.index[right], 'remaining_sessions': right-left,
                              'holding_age': age[group_rows, members], 'market_uptrend': study.market_bullish[day],
                              'symbol': study.data.prices.columns[members], 'trigger': breach[group_rows, members],
                              'ratio': ratios[group_rows, members], 'etf_return': asset_returns,
                              'defense_return': defensive, 'defense_gain_net': (1 + defensive)*(1-fee) - 1 - asset_returns})
        frame = frame.loc[use].drop_duplicates(['symbol', 'end', 'trigger'])
        frame['phase'] = np.select([frame.signal.lt(SWITCH), frame.signal.lt('2025-01-01')],
                                   ['train', 'validation'], default='late')
        found.append(frame)
    return pd.concat(found, ignore_index=True)


def defense_gain_interval(events: pd.DataFrame, calendar, block=20, reps=1200):
    if len(events) < 8:
        return np.nan, np.nan
    by_date = events.groupby('signal').defense_gain_net.agg(['sum', 'size']).reindex(calendar, fill_value=0.)
    rng = np.random.default_rng(20261129)
    length = len(calendar)
    starts = rng.integers(0, length, size=(reps, int(np.ceil(length/block))))
    paths = ((starts[:, :, None] + np.arange(block)) % length).reshape(reps, -1)[:, :length]
    sums = by_date.to_numpy()[paths].sum(axis=1)
    means = np.divide(sums[:, 0], sums[:, 1], out=np.full(reps, np.nan), where=sums[:, 1] > 0)
    return np.nanquantile(means, [.025, .975])


def event_summary(events: pd.DataFrame, calendar, periods=PERIODS) -> pd.DataFrame:
    rows = []
    for case, frame in events.groupby('case'):
        for period, (left, right) in periods.items():
            sample = frame.loc[frame.signal.ge(left) & frame.end.le(right)].copy()
            actual = sample.loc[sample.trigger]
            if actual.empty:
                continue
            actual_loss = actual.etf_return.lt(0)
            control_items = []
            sample['holding_age_group'] = sample.holding_age.gt(10)
            for _, group in sample.groupby(['symbol', 'phase', 'market_uptrend', 'remaining_sessions', 'holding_age_group']):
                hits, misses = group.loc[group.trigger], group.loc[~group.trigger]
                if len(hits) and len(misses):
                    control_items.append((len(hits), hits.etf_return.lt(0).mean(), misses.etf_return.lt(0).mean(),
                                          hits.defense_gain_net.mean()-misses.defense_gain_net.mean()))
            match = np.asarray(control_items)
            compared = np.average(match[:, 1:], axis=0, weights=match[:, 0]) if len(match) else [np.nan]*3
            interval = defense_gain_interval(actual, calendar[(calendar >= left) & (calendar <= right)])
            rows.append({'case': case, 'period': period, 'triggers': len(actual), 'symbols': actual.symbol.nunique(),
                         'loss_rate': actual_loss.mean(), 'mean_etf': actual.etf_return.mean(),
                         'mean_net_defense_gain': actual.defense_gain_net.mean(),
                         'net_defense_win': actual.defense_gain_net.gt(0).mean(),
                         'net_defense_gain_ci_low': interval[0], 'net_defense_gain_ci_high': interval[1],
                         'tail_10_mean': actual.etf_return.nsmallest(max(1, int(np.ceil(len(actual)*.1)))).mean(),
                         'matched_triggers': int(match[:, 0].sum()) if len(match) else 0,
                         'matched_trigger_loss': compared[0], 'matched_nontrigger_loss': compared[1],
                         'matched_incremental_defense_gain': compared[2]})
    return pd.DataFrame(rows)


def daily_exposures(study: RiskStudy, run: Run) -> pd.DataFrame:
    weights = run.book.weights
    forecast = study.forecast
    days = study.index.get_indexer(run.book.dates)
    shares = np.asarray([forecast.allocation_risk(day, row) for day, row in zip(days, weights)])
    return pd.DataFrame({'equity_weight': weights[:, forecast.equity].sum(axis=1),
                         'commodity_weight': weights[:, forecast.commodity].sum(axis=1),
                         'bond_weight': weights[:, forecast.bond], 'cash_weight': 1-weights.sum(axis=1),
                         'equity_variance_share': shares[:, forecast.equity].sum(axis=1),
                         'commodity_variance_share': shares[:, forecast.commodity].sum(axis=1),
                         'bond_variance_share': shares[:, forecast.bond],
                         'core_equity_names': (weights[:, forecast.equity & (forecast.columns != '512890')] > EPS).sum(axis=1),
                         'risk_estimate': [forecast.volatility(day, row) for day, row in zip(days, weights)]},
                        index=run.book.dates)


def exposure_summary(exposure: pd.DataFrame) -> dict:
    equity = exposure.equity_weight
    commodity = exposure.commodity_weight
    bond = exposure.bond_weight
    active = exposure.risk_estimate.gt(0)
    has_risk = (equity + commodity).gt(1e-8)
    shock = -.10*equity - .05*commodity
    # Fixed one-off scenarios, distinct from portfolio drawdown estimates.
    stress_bond_up = shock + .01*bond
    stress_bond_down = shock - .02*bond
    return {**{key: exposure[key].mean() for key in ('equity_weight', 'commodity_weight', 'bond_weight', 'cash_weight')},
            'equity_weight_p95': equity.quantile(.95), 'equity_variance_share_median': exposure.loc[active, 'equity_variance_share'].median(),
            'equity_variance_share_p90': exposure.loc[active, 'equity_variance_share'].quantile(.90),
            'days_equity_rc_above_80': float(exposure.loc[active, 'equity_variance_share'].gt(.8).mean()),
            'all_risk_in_equities_share': float(commodity.loc[has_risk].le(1e-8).mean()),
            'share_days_three_core_equities': float(exposure.core_equity_names.ge(3).mean()),
            'stress_bond_up_p05': stress_bond_up.quantile(.05), 'stress_bond_down_p05': stress_bond_down.quantile(.05)}


def extra_risk_metrics(frame, runs) -> pd.DataFrame:
    rows = []
    for _, row in frame.iterrows():
        book = runs[row['case']].book
        left, right = PERIODS[row['period']]
        daily = returns(book, float(row.cost_bps)).loc[left:right]
        nav = (1+daily).cumprod()
        dd = nav/nav.cummax().clip(lower=1.) - 1
        end = dd.idxmin()
        trail = nav.loc[:end]
        peak = trail.idxmax() if trail.max() >= 1. else trail.index[0]
        rows.append({'drawdown_peak': peak, 'drawdown_trough': end,
                     'daily_es05': daily.nsmallest(max(1, int(np.ceil(len(daily)*.05)))).mean(),
                     'ulcer_index': np.sqrt(dd.pow(2).mean())})
    return frame.join(pd.DataFrame(rows, index=frame.index))


def drawdown_attribution(study: RiskStudy, runs, results, *, cost=20.) -> pd.DataFrame:
    focus = results.query("period == 'since2022' and cost_bps == @cost").set_index('case')
    reference = focus.loc['default']
    left, right = reference.drawdown_peak, reference.drawdown_trough
    forecast = study.forecast
    labels = ('equity', 'commodity', 'bond', 'cost')
    rows = []
    for name, run in runs.items():
        book = run.book
        begin = book.dates.get_loc(left)
        end = book.dates.get_loc(right)
        selected = np.arange(begin+1, end+1)
        days = study.index.get_indexer(book.dates[selected])
        change = np.nan_to_num(study.mark[days] / study.mark[days-1] - 1, nan=0.)
        owned_moves = book.weights[selected-1] * change
        gross = owned_moves.sum(axis=1)
        np.testing.assert_allclose(gross, book.gross[selected], atol=1e-10, rtol=0.)
        factor = np.divide(np.log1p(gross), gross, out=np.ones_like(gross), where=np.abs(gross)>1e-14)
        parts = [float((owned_moves[:, forecast.equity].sum(axis=1) * factor).sum()),
                 float((owned_moves[:, forecast.commodity].sum(axis=1) * factor).sum()),
                 float((owned_moves[:, forecast.bond] * factor).sum()),
                 float(np.log1p(-book.turnover[selected] * cost/10_000).sum())]
        cumulative = np.expm1(sum(parts))
        expected = (1 + returns(book, cost).iloc[selected]).prod() - 1.
        np.testing.assert_allclose(cumulative, expected, atol=1e-10, rtol=0.)
        rows.append({'case': name, 'peak': left, 'trough': right, 'cumulative_return': cumulative,
                     **dict(zip((f'log_{label}' for label in labels), parts))})
    return pd.DataFrame(rows)


def training_pick(performance: pd.DataFrame, candidates: tuple[Case, ...]) -> tuple[Case, Case]:
    train = performance.query("period == 'train' and cost_bps == 20").set_index('case')
    base = train.loc[DEFAULT.name]
    eligible = train.loc[[case.name for case in candidates]].sort_values('sharpe', ascending=False, kind='stable')
    acceptable = eligible.loc[eligible.sharpe.ge(base.sharpe+.02) & eligible.drawdown.ge(base.drawdown+.005)
                               & eligible.annual.ge(base.annual-.01)]
    mapping = {case.name: case for case in (*candidates, DEFAULT)}
    return mapping[eligible.index[0]], mapping[acceptable.index[0]] if len(acceptable) else DEFAULT


def matched_risk_fraction(study: RiskStudy, run: Run, base: Run) -> float:
    risky = study.forecast.risky
    compared = run.target.loc[START:'2021-12-31'].to_numpy()[:, risky].sum(axis=1).mean()
    reference = base.target.loc[START:'2021-12-31'].to_numpy()[:, risky].sum(axis=1).mean()
    return min(1., float(compared/reference))


def paired_risk_intervals(base: Run, candidate: Run, *, reps=1500) -> list[dict]:
    sample = pd.concat([returns(base.book, 20.), returns(candidate.book, 20.)], axis=1).loc[SWITCH:].to_numpy()
    rng = np.random.default_rng(20261129)
    n = len(sample)
    rows = []
    for block in (20, 60):
        starts = rng.integers(0, n, size=(reps, int(np.ceil(n/block))))
        order = ((starts[:, :, None]+np.arange(block)) % n).reshape(reps, -1)[:, :n]
        series = sample[order]
        sharpe = series.mean(axis=1)/series.std(axis=1, ddof=1)*np.sqrt(252)
        nav = np.log1p(series).cumsum(axis=1)
        drawdown = np.expm1(nav-np.maximum.accumulate(np.maximum(nav, 0.), axis=1)).min(axis=1)
        difference = np.column_stack([sharpe[:, 1]-sharpe[:, 0], drawdown[:, 1]-drawdown[:, 0]])
        left, right = np.quantile(difference, [.025, .975], axis=0)
        rows.append({'block': block, 'reps': reps, 'sharpe_low': left[0], 'sharpe_high': right[0],
                     'drawdown_improvement_low': left[1], 'drawdown_improvement_high': right[1]})
    return rows


def selection_diagnostics(study: RiskStudy) -> pd.DataFrame:
    core = study.baseline.core_signals
    equity = core.columns.difference([BOND, *COMMODITIES])
    commodities = list(core.columns.intersection(sorted(COMMODITIES)))
    eq_count = core[equity].gt(0).sum(axis=1)
    co_count = core[commodities].gt(0).sum(axis=1)
    eligible = study.eligible.loc[core.index, commodities].sum(axis=1)
    return pd.DataFrame({'core_equity_count': eq_count, 'core_commodity_count': co_count,
                         'eligible_commodity_count': eligible,
                         'core_entirely_equity': eq_count.gt(0) & co_count.eq(0)})


def trade_audit(run: Run) -> dict:
    log = run.trades
    overlay = log.loc[log.kind.ne('weekly') & log.status.eq('executed')]
    switches = log.loc[log.kind.eq('weekly') & log.status.eq('executed'), 'execution_date']
    reentries = 0
    full_exits = 0
    for event in overlay.itertuples(index=False):
        later = switches[switches.gt(event.execution_date)]
        if later.empty:
            continue
        current = run.book.dates.get_loc(event.execution_date)
        future = run.book.dates.get_loc(later.iloc[0])
        for symbol in event.exit_symbols.split(','):
            position = run.target.columns.get_loc(symbol)
            if run.book.weights[current, position] <= EPS:
                full_exits += 1
                reentries += int(run.book.weights[future, position] > EPS)
    return {'exit_trading_days': len(overlay), 'weighted_exit_turnover': float(overlay.turnover.sum()),
            'missing_quote_cancels': run.book.skipped, 'full_exits_with_next_week': full_exits,
            'reentries_next_week': reentries}


def validate(study: RiskStudy, runs, candidate: Case) -> dict:
    base = runs[DEFAULT.name]
    for name in (DEFAULT.name, 'budget'):
        run = runs[name]
        reference = run_backtest(study.data.prices, run.target, pd.Timestamp(START).date(), END,
                                 fee_bps=0., slippage_bps=20.)
        np.testing.assert_allclose(reference.equity.daily_return, returns(run.book, 20.), rtol=0., atol=1e-10)
        if run.book.skipped != reference.trades.status.eq('skipped_no_quote').sum():
            raise AssertionError('Missing-quote execution differed from production')
    for name, run in runs.items():
        pd.testing.assert_frame_equal(run.target.loc[:'2021-12-31'], base.target.loc[:'2021-12-31'], rtol=0., atol=1e-10)
        prefix = run.book.dates < SWITCH
        np.testing.assert_allclose(run.book.weights[prefix], base.book.weights[prefix], rtol=0., atol=1e-10)
        if not run.trades.execution_date.gt(run.trades.signal_date).all() or run.trades.signal_date.eq(study.index[-1]).any():
            raise AssertionError(f'Noncausal trade at {name}')
    budget = STYLES[6].style
    forecast = study.forecast
    for day, row in runs['budget'].target.loc[SWITCH:].iterrows():
        position = study.index.get_loc(day)
        values = row.to_numpy()
        for mask, limit in ((forecast.equity, budget.equity_vol), (forecast.commodity, budget.commodity_vol)):
            risk = forecast.volatility(position, np.where(mask, values, 0.))
            if risk > limit + EPS:
                raise AssertionError('Sleeve target exceeds its ex-ante risk budget')
        if values[forecast.bond] > forecast.bond_ceiling(position, budget.bond_vol) + EPS:
            raise AssertionError('Treasury target exceeds its ex-ante risk budget')
        rc = forecast.allocation_risk(position, values)
        if np.isfinite(rc).all() and forecast.volatility(position, values) > 1e-8:
            np.testing.assert_allclose(rc.sum(), 1., rtol=0., atol=1e-10)

    data = study.data
    cut = pd.Timestamp('2024-12-27')
    smaller = Data(*(frame.loc[:cut] for frame in (data.prices, data.lots, data.amount, data.adjustment)))
    short_study = RiskStudy(smaller)
    perturb = data.prices.copy()
    perturb.loc[perturb.index > cut] *= np.linspace(.6, 1.5, len(perturb.columns))
    future_changed = RiskStudy(Data(perturb, data.lots, data.amount, data.adjustment))
    case = candidate if candidate.time and candidate.style else JOINT[0]
    original = evaluate(study, case, after=SWITCH)
    short = evaluate(short_study, case, after=SWITCH)
    different = evaluate(future_changed, case, after=SWITCH)
    for replay in (short, different):
        pd.testing.assert_frame_equal(original.target.loc[:cut], replay.target.loc[:cut], rtol=0., atol=1e-10)
        take = replay.book.dates <= cut
        np.testing.assert_allclose(original.book.weights[original.book.dates <= cut], replay.book.weights[take],
                                   rtol=0., atol=1e-10)
    return {'production_pnl_matches': True, 'reference_and_weekly_target_match': True, 'shared_state_at_switch': True,
            'timing_and_no_future_perturbation': True, 'standalone_budgets_and_euler_check': True}


def drawdowns_figure(runs, cases) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'DejaVu Sans'], 'axes.unicode_minus': False})
    fig, (net, dd) = plt.subplots(2, 1, figsize=(10.7, 7.2), sharex=True, layout='constrained',
                                 gridspec_kw={'height_ratios': (1.05, 1)})
    colors = ['#243346', '#087e76', '#b46717', '#8a5ba1']
    for color, case in zip(colors, cases):
        daily = returns(runs[case.name].book, 20.).loc[SWITCH:]
        nav = (1+daily).cumprod()
        net.plot(nav.index, nav-1, color=color, label=case.title, linewidth=1.5)
        dd.plot(nav.index, nav/nav.cummax().clip(lower=1.)-1, color=color, linewidth=1.2)
    for axis in (net, dd):
        axis.yaxis.set_major_formatter(PercentFormatter(1.))
        axis.grid(alpha=.2)
        for spine in ('top', 'right'):
            axis.spines[spine].set_visible(False)
    dd.axhline(-.05, color='#8a8e94', linewidth=.8, linestyle='--')
    net.set_ylabel('累计净收益')
    dd.set_ylabel('收盘回撤')
    net.legend(loc='upper left', frameon=False, fontsize=9)
    fig.suptitle('CL120 风控研究的净值与回撤', fontsize=16, fontweight='bold')
    fig.supxlabel('从同一旧仓于 2022 年启用 · 下一交易日收盘执行 · 单边成本 20 bp', fontsize=10)
    fig.savefig(OUT / 'drawdowns.png', dpi=160)
    plt.close(fig)


def execute() -> None:
    before = protected()
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'plan.json', plan())
    study = RiskStudy(load_data())
    base = evaluate(study, DEFAULT)
    events = event_panel(study, base)
    events.to_csv(OUT / 'trigger_events.csv', index=False, encoding='utf-8-sig')
    event_summary(events, base.book.dates).to_csv(OUT / 'trigger_statistics.csv', index=False, encoding='utf-8-sig')
    selection_diagnostics(study).to_csv(OUT / 'weekly_selection_exposure.csv', encoding='utf-8-sig')
    print('Finished the matched event study and baseline exposure audit.', flush=True)

    full = {case.name: evaluate(study, case) for case in ALL}
    grid = statistics_rows({key: run.book for key, run in full.items()})
    extra_risk_metrics(grid, full).to_csv(OUT / 'continuous_grid.csv', index=False, encoding='utf-8-sig')
    time_lead, selected_time = training_pick(grid, TIME)
    style_lead, selected_style = training_pick(grid, STYLES)
    full_lead, selected_fast = training_pick(grid, FAST)
    cases = [*ALL, *MECHANISM]
    selected_joint = None
    if selected_time.time and selected_style.style:
        selected_joint = Case('selected_joint', '训练期所选的时序＋截面', selected_time.time, selected_style.style)
        cases.append(selected_joint)
    prospect = {case.name: evaluate(study, case, after=SWITCH) for case in cases}
    controls = {}
    for ref in dict.fromkeys(('budget', 'budget_loose', selected_style.name)):
        if ref == DEFAULT.name:
            continue
        fraction = matched_risk_fraction(study, full[ref], full['default'])
        label = 'matched_' + ref
        controls[label] = fraction
        prospect[label] = evaluate(study, DEFAULT, after=SWITCH, fraction=fraction)
    outcome = statistics_rows({key: run.book for key, run in prospect.items()})
    risks = extra_risk_metrics(outcome, prospect)
    risks.to_csv(OUT / 'common_holdings.csv', index=False, encoding='utf-8-sig')
    chosen = [DEFAULT, time_lead, style_lead, full_lead, CASE_BY_NAME['budget'], CASE_BY_NAME['budget_loose'],
              CASE_BY_NAME['trail6_half'], selected_time, selected_style, selected_fast, *JOINT, *MECHANISM]
    if selected_joint is not None:
        chosen.append(selected_joint)
    chosen = list(dict.fromkeys(chosen))
    detail_cases = {case.name: prospect[case.name] for case in chosen}
    for name in controls:
        detail_cases[name] = prospect[name]
    intervals, snapshots, logs = [], [], []
    for name, run in detail_cases.items():
        log = run.trades.copy()
        log.insert(0, 'case', name)
        logs.append(log)
        exposures = daily_exposures(study, run)
        exposures.to_csv(OUT / f'exposures_{name}.csv', encoding='utf-8-sig')
        for period, (left, right) in PERIODS.items():
            metrics = exposure_summary(exposures.loc[left:right])
            snapshots.append({'case': name, 'period': period, **metrics})
        if name != DEFAULT.name:
            intervals.extend({'case': name, **row} for row in paired_risk_intervals(prospect['default'], run))
    pd.DataFrame(snapshots).to_csv(OUT / 'style_exposure_statistics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(intervals).to_csv(OUT / 'paired_intervals.csv', index=False, encoding='utf-8-sig')
    drawdown_attribution(study, detail_cases, risks).to_csv(OUT / 'common_drawdown_attribution.csv', index=False, encoding='utf-8-sig')
    pd.concat(logs).to_csv(OUT / 'executions.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame({'case': key, **trade_audit(run)} for key, run in prospect.items()).to_csv(
        OUT / 'execution_counts.csv', index=False, encoding='utf-8-sig')
    print(f'Training choices time={selected_time.name}, style={selected_style.name}, fast={selected_fast.name}.', flush=True)

    stress_results = []
    longer = RiskStudy(study.data, cov_window=120)
    for scenario, engine, delay, allow_bond in [('delayed_close', study, 1, True), ('defense_cash', study, 0, False),
                                               ('covariance_120', longer, 0, True)]:
        runs = {case.name: evaluate(engine, case, after=SWITCH, delay=delay, allow_bond=allow_bond) for case in chosen}
        performance = statistics_rows({key: run.book for key, run in runs.items()}, costs=(20., 35.))
        stress_results.append(performance.assign(stress=scenario))
    pd.concat(stress_results).to_csv(OUT / 'stress.csv', index=False, encoding='utf-8-sig')
    checks = validate(study, prospect, JOINT[0])
    write_json(OUT / 'checks.json', checks)
    write_json(OUT / 'selection.json', {'time_lead': time_lead.name, 'time_choice': selected_time.name,
                                       'style_lead': style_lead.name, 'style_choice': selected_style.name,
                                       'fast_lead': full_lead.name, 'fast_choice': selected_fast.name,
                                       'combined_training_choice': selected_joint.name if selected_joint else None,
                                       'matched_risk_fractions': controls})
    drawdowns_figure(prospect, [DEFAULT, CASE_BY_NAME['trail6_half'], CASE_BY_NAME['budget_loose'],
                               Case('matched_budget_loose', '等平均风险仓位对照')])
    if protected() != before:
        raise AssertionError('Default strategy or live plan changed during the research')
    print(f'All results and timing checks saved to {OUT}', flush=True)


if __name__ == '__main__':
    execute()
