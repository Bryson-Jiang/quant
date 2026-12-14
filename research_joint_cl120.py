"""Joint CL120 study using a fixed Tushare snapshot and the production timing."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from etf_rotation.backtest import run_backtest
from etf_rotation.data import tushare_code
from etf_rotation.etf_factors import (announced_premium, funding_change, lagged_share_growth,
                                      premium_penalty, trend_consistency, volume_confirmation)
from etf_rotation.extended_factors import ExtendedFactorSpec, compute_extended, low_ivol_utility
from etf_rotation.factors import FactorSpec, compute_factor
from etf_rotation.mean_reversion import defensive_funding_targets
from etf_rotation.portfolio_strategy import portfolio_signals
from etf_rotation.risk_strategy import BOND, risk_controlled_signals, risk_score_components, weekly_signal_dates
from research_cl120_pool_expansion import A_BASE, BASE, protected, state
from research_joint_data import (CACHE, CORE_NAMES, DEFENSE, DOMESTIC, END, FLOW_SYMBOLS, FOREIGN,
                                 NAMES, OUT, POOL, SAT, Snapshot, prepare, read_snapshot, write_json)
from research_overfitting_audit import CoreAudit, simulate, statistics
from research_pool_expansion import paired_bootstrap
from research_rsi import predictive_metrics

STARTS = ('2018-01-01', '2022-01-01')
TUNE_END = '2024-12-31'
COSTS = (5., 20.)
LONG, SHORT = '511010', '511360'
ROOT = Path(__file__).resolve().parent
UNIVERSE_GROUPS = {'core': (), 'domestic': DOMESTIC, 'foreign': FOREIGN, 'all': tuple(POOL)}
FEATURES = {
    'base': (), 'path': ('path',), 'volume': ('volume',), 'flow_reverse': ('flow_reverse',),
    'flow_follow': ('flow_follow',), 'premium': ('premium',), 'price_volume': ('path', 'volume'),
    'flow_premium': ('flow_reverse', 'premium'), 'pv_flow': ('path', 'volume', 'flow_reverse'),
    'joint': ('path', 'volume', 'flow_reverse', 'premium'),
}
FACTOR_NAMES_ZH = {
    'base':'原评分', 'path':'趋势连续性', 'volume':'量能确认', 'flow_reverse':'申赎反转',
    'flow_follow':'申赎跟随', 'premium':'过高溢价扣分', 'price_volume':'价＋量',
    'flow_premium':'申赎反转＋溢价', 'pv_flow':'价＋量＋申赎反转', 'joint':'价＋量＋申赎反转＋溢价',
}
RESERVE_NAMES = {'base':'原防守', 'short_credit':'闲置现金部分配短融', 'rate_switch':'资金偏紧切五年国债',
                 'both':'短融＋利率切换', 'five_year':'五年国债替代对照'}


@dataclass(frozen=True)
class Scenario:
    name: str
    added: tuple[str, ...] = ()
    pool_rule: str = 'fixed'
    factor: str = 'base'
    strength: float = 0.
    reserve: str = 'base'


@dataclass(frozen=True)
class Settings:
    flow_lag: int = 2
    correlation_limit: float = .70
    score_margin: float = .25
    new_weight_cap: float = .15
    rate_trigger_pct_point: float = .20


def scenarios():
    grid = []
    for group, members in UNIVERSE_GROUPS.items():
        rule = 'guarded' if members else 'fixed'
        for factor in FEATURES:
            for strength in (0.,) if factor == 'base' else (.25, .50):
                grid.append(Scenario(f'{group}_{factor}_{strength:g}', members, rule, factor, strength))
    grid += [Scenario('open_' + symbol, (symbol,), 'open') for symbol in POOL]
    grid += [Scenario('open_' + name, members, 'open') for name, members in UNIVERSE_GROUPS.items() if members]
    for group, factor in [('core', 'base'), ('core', 'joint'), ('all', 'joint')]:
        prefix = f'{group}_{factor}_{0 if factor == "base" else 0.5:g}'
        original = next(case for case in grid if case.name == prefix)
        grid += [replace(original, name=f'{prefix}_{reserve}', reserve=reserve)
                 for reserve in ('short_credit', 'rate_switch', 'both')]
    grid.append(Scenario('core_five_year', reserve='five_year'))
    return grid


BASELINE = scenarios()[0].name


def title(case: Scenario):
    if case.name == BASELINE:
        return 'CL120'
    groups = {DOMESTIC:'A股', FOREIGN:'跨境及港股', tuple(POOL):'全候选'}
    label = '原池'
    if case.added:
        label = ('直接扩' if case.pool_rule == 'open' else '条件扩') + (
            POOL[case.added[0]] if len(case.added) == 1 else groups[case.added])
    if case.factor != 'base':
        label += f' | {FACTOR_NAMES_ZH[case.factor]} {case.strength:g}'
    if case.reserve != 'base':
        label += ' | ' + RESERVE_NAMES[case.reserve]
    return label


def experiment_plan():
    return {'cutoff': str(END), 'development_end': TUNE_END, 'cash_starts': STARTS, 'cost_bps': COSTS,
            'cl120_core': asdict(BASE), 'fixed_universe': CORE_NAMES, 'satellite': SAT,
            'pool_candidates': POOL, 'reserve_candidates': DEFENSE, 'scenarios': [asdict(s) for s in scenarios()],
            'settings': asdict(Settings()), 'factors': FEATURES,
            'eligibility': 'Candidate age >=252 quoted sessions, lagged 20-day median RMB turnover >=10m, lagged shares times raw close >=200m. '
                           'Guarded pools preserve incumbent score scale and IVOL filter, allow at most one addition, cap its weight at 15%. '
                           'At capacity new score must exceed weakest incumbent by 0.25 D, compare correlation to remaining names on trailing 60 days (45 pairs).',
            'timing': 'Week-end signal, next trading close execution, only that close forward for new holdings. Historical adopted rules and universe are replayed hypothetically.',
            'selection': 'Before holdout choose highest 20bp training Sharpe, at least +.03 versus CL120, CAGR improves, DD no more than CL120 +.5 pp. '
                         'Apply same rule yearly with 20-day embargo. Full history maxima are descriptive.',
            'watch_screen': 'Positive economic differences across 4 full-sample start/cost cells, 5bp DD <=10%/5.5%, no DD worse than base by >.5pp, and positive CAGR and Sharpe differences at 20bp since 2025.',
            'stress': ['35bp', 'extra trading day delay', 'share lag 5', 'correlation .60/.80', 'new cap .10/.20', 'Shibor trigger .10/.30'],
            'references': ['https://doi.org/10.1016/j.jfineco.2011.11.003', 'https://doi.org/10.1093/rfs/hhu003',
                           'https://doi.org/10.1111/0022-1082.00349', 'https://doi.org/10.1093/rof/rfaa027',
                           'https://doi.org/10.1111/fima.12396', 'https://doi.org/10.2469/faj.v73.n1.7']}


def admitted(data: Snapshot, symbol: str, lag: int):
    price = data.prices[symbol]
    median_amount = data.amount[symbol].where(data.amount[symbol].gt(0)).rolling(20, min_periods=18).median().shift(1)
    market_value = (data.shares[symbol].ffill(limit=2) * data.raw[symbol]).shift(lag)
    return price.notna() & price.notna().cumsum().ge(252) & median_amount.ge(10_000_000) & market_value.ge(200_000_000)


def make_features(data, settings):
    p = data.prices
    flow = lagged_share_growth(data.shares[list(FLOW_SYMBOLS)], data.adjustment[list(FLOW_SYMBOLS)], lag=settings.flow_lag)
    flow = (flow / .10).clip(-1, 1).reindex(columns=p.columns)
    premium = {}
    nav_details = {}
    for symbol, nav in data.nav.items():
        known = announced_premium(data.raw[symbol], nav)
        premium[symbol] = premium_penalty(known.premium)
        nav_details[symbol] = known
    features = {'path': (trend_consistency(p) / .35).clip(-1, 1),
                'volume': (volume_confirmation(p, data.amount) / .25).clip(-1, 1),
                'flow_reverse': -flow, 'flow_follow': flow,
                'premium': pd.DataFrame(premium, index=p.index).reindex(columns=p.columns)}
    return features, nav_details


@dataclass
class Panel:
    prices: pd.DataFrame
    engine: CoreAudit
    score: pd.DataFrame
    spread: pd.Series
    eligibility: pd.DataFrame
    candidates: tuple[str, ...]
    rule: str


class Experiment:
    def __init__(self, data: Snapshot, settings: Settings = Settings()):
        self.data, self.settings = data, settings
        self.rotation = state()
        self.calendar = data.prices.index
        self.weekly = weekly_signal_dates(self.calendar)
        self.core = data.prices[list(CORE_NAMES)]
        self.full_core = data.prices[[*CORE_NAMES, *POOL]]
        self.base = portfolio_signals(self.core, data.prices[[SAT]], self.rotation, BASE,
                                      hypothetical_universe_history=True, hypothetical_satellite_history=True,
                                      hypothetical_ivol_history=True)
        self.available = pd.DataFrame(True, index=self.calendar, columns=self.full_core.columns)
        for symbol in POOL:
            self.available[symbol] = admitted(data, symbol, settings.flow_lag)
        self.features, self.nav_details = make_features(data, settings)
        self.factors = {name: compute_factor(self.full_core, FactorSpec(kind, window))
                        for name, kind, window in [('m20','momentum',20), ('m40','momentum',40),
                                                   ('trend','trend',40), ('vol','volatility',60), ('ma','ma_zscore',20)]}
        self.ivol = compute_extended(self.full_core, ExtendedFactorSpec('ivol', window=120, model='market'))
        original_scores = risk_score_components(self.factors['m20'][list(CORE_NAMES)], self.factors['m40'][list(CORE_NAMES)],
                                                self.factors['vol'][list(CORE_NAMES)], BASE, self.factors['ma'][list(CORE_NAMES)])
        self.original_spread = original_scores['base_score'].drop(columns=BOND).std(axis=1, ddof=1).fillna(0.)
        self.known_rate_change = funding_change(data.shibor)
        reserve_momentum = compute_factor(data.prices[list(DEFENSE)], FactorSpec('momentum', 60)).gt(0)
        self.reserve_ok = {s: admitted(data, s, settings.flow_lag) & reserve_momentum[s] for s in DEFENSE}
        self.panels: dict[tuple, Panel] = {}
        self.original_targets: dict[tuple, pd.DataFrame] = {}
        self.correlation: dict[tuple, pd.Series] = {}

    def panel(self, case):
        key = (case.added, case.pool_rule)
        if key in self.panels:
            return self.panels[key]
        columns = [*CORE_NAMES, *case.added]
        available = self.available[columns]
        short = self.factors['m20'][columns].where(available)
        long = self.factors['m40'][columns].where(available)
        scores = risk_score_components(short, long, self.factors['vol'][columns], BASE, self.factors['ma'][columns])
        spread = scores['base_score'].drop(columns=BOND).std(axis=1, ddof=1).fillna(0.)
        if case.pool_rule == 'guarded':
            spread = self.original_spread
            ma = (-self.factors['ma'][columns]/3).clip(-1, 1).fillna(0).mul(spread*BASE.ma_reversion_strength, axis=0)
            ma[BOND] = 0.
            score = scores['base_score'] + ma
            mask = self.base.ivol_filter.eligibility_mask.reindex(columns=columns, fill_value=True) & available
            peers = self.ivol.loc[:, list(A_BASE)]
            count = peers.notna().sum(axis=1)
            for symbol in case.added:
                if symbol in DOMESTIC:
                    value = self.ivol[symbol]
                    relative_rank = (peers.lt(value, axis=0).sum(axis=1) + .5*peers.eq(value, axis=0).sum(axis=1)) / count.where(count.gt(0))
                    mask[symbol] &= value.isna() | count.lt(2) | relative_rank.le(.75)
        else:
            score = scores['score']
            peers = [*A_BASE, *[s for s in case.added if s in DOMESTIC]]
            u = low_ivol_utility(self.ivol[columns].where(available), peers)
            mask = available & (u.ge(-.5) | u.isna())
        panel = Panel(self.data.prices[columns], CoreAudit(self.data.prices[columns], self.rotation),
                      score, spread, mask, case.added, case.pool_rule)
        self.panels[key] = panel
        return panel

    def score(self, panel, case):
        members = FEATURES[case.factor]
        if not members:
            return panel.score
        columns = panel.prices.columns
        combined = sum(self.features[n][columns].fillna(0.) for n in members) / len(members)
        combined[BOND] = 0.
        return panel.score + combined.mul(case.strength*panel.spread, axis=0)

    def rho(self, left, right):
        key = (left, right)
        if key not in self.correlation:
            values = self.data.prices[[left, right]].pct_change(fill_method=None)
            self.correlation[key] = values[left].rolling(60, min_periods=45).corr(values[right])
        return self.correlation[key]

    def guarded(self, case, panel, score):
        control_key = (case.factor, case.strength)
        if control_key not in self.original_targets:
            old = Scenario('old', factor=case.factor, strength=case.strength)
            base = self.panel(old)
            self.original_targets[control_key] = base.engine.signals(BASE, score_override=self.score(base, old),
                                                                    eligibility_mask=base.eligibility)
        control = self.original_targets[control_key]
        risk = [s for s in CORE_NAMES if s != BOND]
        admission = panel.eligibility.copy()
        admission.loc[:, list(case.added)] = False
        candidates = [*case.added]
        ok = (panel.eligibility[candidates] & self.factors['m40'][candidates].gt(0)
              & self.factors['trend'][candidates].gt(0) & self.factors['vol'][candidates].gt(0))
        for day in self.weekly:
            present = [s for s in risk if control.at[day, s] > 1e-10]
            preferred = sorted(present, key=lambda s: (-score.at[day, s], s))
            hurdle = -np.inf
            if len(preferred) == BASE.max_risky_positions:
                weakest = preferred.pop()
                hurdle = score.at[day, weakest] + self.settings.score_margin*panel.spread.at[day]
            viable = [s for s in candidates if ok.at[day, s] and score.at[day, s] > hurdle]
            for symbol in sorted(viable, key=lambda s: (-score.at[day, s], s)):
                # NaN correlation fails this gate. Empty incumbent portfolio needs no pair check.
                if all(self.rho(symbol, held).at[day] <= self.settings.correlation_limit for held in preferred):
                    admission.at[day, symbol] = True
                    break
        return admission

    def inputs(self, case):
        panel = self.panel(case)
        score = self.score(panel, case)
        allowed = self.guarded(case, panel, score) if case.pool_rule == 'guarded' else panel.eligibility
        return panel, score, allowed

    def cap_pool(self, core, case):
        if case.pool_rule != 'guarded':
            return core
        out = core.copy()
        names = list(case.added)
        original = out[names]
        out[names] = original.clip(upper=self.settings.new_weight_cap)
        unused = (original-out[names]).sum(axis=1)
        out[BOND] += unused.where(out[BOND].gt(0), 0.)
        return out

    def reserve(self, targets, rule):
        targets = targets.copy()
        for symbol in DEFENSE:
            targets[symbol] = 0.
        if rule in ('rate_switch', 'both', 'five_year'):
            use_shorter = self.reserve_ok[LONG].reindex(targets.index) & targets[BOND].gt(0)
            if rule != 'five_year':
                use_shorter &= self.known_rate_change.reindex(targets.index).gt(self.settings.rate_trigger_pct_point)
            targets.loc[use_shorter, LONG] = targets.loc[use_shorter, BOND]
            targets.loc[use_shorter, BOND] = 0.
        if rule in ('short_credit', 'both'):
            cash = (1-targets.sum(axis=1)).clip(0, .50)
            eligible = self.reserve_ok[SHORT].reindex(targets.index) & targets[[BOND, LONG]].sum(axis=1).lt(1e-10)
            targets[SHORT] = cash.where(eligible, 0.)
        return targets.reindex(columns=self.data.prices.columns, fill_value=0.)

    def compose(self, core, case):
        core = self.cap_pool(core, case)
        satellite = self.base.satellite_states.loc[core.index[0]:core.index[-1]]
        portfolio = defensive_funding_targets(self.data.prices, core, satellite, SAT, .30)
        return self.reserve(portfolio, case.reserve)

    def targets(self, case, *, reference=False):
        panel, score, allowed = self.inputs(case)
        if reference:
            original = risk_score_components(self.factors['m20'][panel.prices.columns], self.factors['m40'][panel.prices.columns],
                                              self.factors['vol'][panel.prices.columns], BASE,
                                              self.factors['ma'][panel.prices.columns])['score']
            core = risk_controlled_signals(panel.prices, BASE, score_overlay=score-original, eligibility_mask=allowed,
                                           **self.rotation.signal_kwargs(panel.prices))
        else:
            core = panel.engine.signals(BASE, score_override=score, eligibility_mask=allowed)
        return self.compose(core, case)

    def yearly_path(self, choices):
        """Recompute a single buffer and portfolio under the historically chosen annual rules."""
        columns = self.full_core.columns
        scores = pd.DataFrame(np.nan, index=self.calendar, columns=columns)
        eligibility = pd.DataFrame(False, index=self.calendar, columns=columns)
        per_year = {year: case for year, case in choices.items()}
        for year in sorted(set(self.calendar.year)):
            case = per_year.get(year, Scenario(BASELINE))
            _, score, allowed = self.inputs(case)
            dates = self.calendar[self.calendar.year == year]
            scores.loc[dates] = score.loc[dates].reindex(columns=columns)
            eligibility.loc[dates] = allowed.loc[dates].reindex(columns=columns, fill_value=False)
        path = CoreAudit(self.full_core, self.rotation).signals(BASE, score_override=scores, eligibility_mask=eligibility)
        targets = []
        for year, rows in path.groupby(path.index.year):
            case = per_year.get(year, Scenario(BASELINE))
            targets.append(self.compose(rows, case))
        return pd.concat(targets).sort_index()


def trade_returns(ledger, cost):
    return pd.Series((1+ledger.gross)*(1-ledger.turnover*cost/10_000)-1, index=ledger.dates)


def cash_book(experiment, target, start, *, delay=0):
    return simulate(experiment.data.prices, target, pd.Timestamp(start), cost_bps=0., extra_delay=delay)


def summary(ledger, cost):
    return {**statistics(trade_returns(ledger, cost)), 'annual_turnover':ledger.turnover.mean()*252,
            'skipped_rebalances':ledger.skipped}


def choose_on_history(returns, end):
    train = returns.loc[:end]
    if len(train) < 504:
        return BASELINE, None
    stats = pd.DataFrame({name: statistics(train[name]) for name in train}).T
    baseline = stats.loc[BASELINE]
    candidates = stats.loc[(stats.sharpe.ge(baseline.sharpe+.03)) & (stats.annual.gt(baseline.annual))
                           & (stats.drawdown.ge(baseline.drawdown-.005))]
    chosen = candidates.sharpe.idxmax() if len(candidates) else BASELINE
    return chosen, float(stats.at[chosen, 'sharpe'])


def data_audit(experiment):
    data = experiment.data
    rows = []
    for symbol in NAMES:
        series = data.prices[symbol].dropna()
        row = {'symbol':symbol, 'name':NAMES[symbol], 'first_quote':series.index[0], 'last_quote':series.index[-1],
               'amount20_yuan':float(data.amount[symbol].iloc[-20:].median()),
               'share_report_days':int(data.shares[symbol].notna().sum()) if symbol in data.shares else 0}
        if symbol in [*POOL, *DEFENSE]:
            meta = data.products.loc[tushare_code(symbol)]
            known_value = (data.raw[symbol]*data.shares[symbol].ffill(limit=2)).shift(experiment.settings.flow_lag)
            active = admitted(data, symbol, experiment.settings.flow_lag)
            row.update(list_date=int(meta.list_date), fund_found=int(meta.found_date),
                       cap_proxy_yuan=known_value.iloc[-1], admitted_days=int(active.sum()),
                       first_admitted=active.index[active][0] if active.any() else pd.NaT,
                       admitted_at_cutoff=bool(active.iloc[-1]))
        row['share_factor_valid_days'] = int(experiment.features['flow_reverse'][symbol].loc['2018':].notna().sum())
        row['nav_factor_valid_days'] = int(experiment.features['premium'][symbol].loc['2018':].notna().sum())
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'data_coverage.csv', index=False, encoding='utf-8-sig')
    known = pd.concat(experiment.nav_details, names=['symbol','signal_date'])
    known.to_csv(OUT/'announced_premiums.csv', encoding='utf-8-sig')
    observed = known.loc[known.premium.notna()].reset_index()
    no_future = (observed.nav_date.le(observed.ann_date) & observed.ann_date.lt(observed.signal_date)
                 & observed.age_sessions.le(5)).all()
    assert no_future and len(observed), 'Announcement timing or NAV coverage failed'
    assert data.shibor.notna().sum() > 500, 'Not enough funding data'
    assert experiment.features['flow_reverse'].notna().sum().sum() > 500, 'No usable shares'
    return int(len(observed))


def diagnostics(experiment):
    panel = experiment.panel(Scenario('diagnostic', tuple(POOL), 'guarded'))
    core = panel.prices
    eligible = (panel.eligibility & experiment.factors['m40'].gt(0) & experiment.factors['trend'].gt(0)
                & experiment.factors['vol'].gt(0)).reindex(columns=core.columns)
    eligible[BOND] = False
    report, weekly = [], []
    for factor, members in FEATURES.items():
        if not members:
            continue
        frames = [experiment.features[name][core.columns] for name in members]
        all_missing = sum(frame.notna().astype(int) for frame in frames).eq(0)
        utility = (sum(frame.fillna(0.) for frame in frames)/len(frames)).mask(all_missing)
        for horizon in (5,20):
            future = core.shift(-(horizon+1)) / core.shift(-1) - 1
            dates = experiment.weekly[(experiment.weekly >= '2018-01-01') &
                                      (experiment.calendar.get_indexer(experiment.weekly)+horizon+1 < len(core))]
            points, aligned = [], []
            for day in dates:
                valid = eligible.loc[day] & utility.loc[day].notna() & panel.score.loc[day].notna() & future.loc[day].notna()
                if valid.sum() < (3 if factor == 'premium' else 4):
                    continue
                x, y, base = utility.loc[day, valid], future.loc[day, valid], panel.score.loc[day, valid]
                end = experiment.calendar[experiment.calendar.get_loc(day)+horizon+1]
                points.extend({'date':day, 'label_end':end, 'y':v, 'base':base.at[s], 'x':x.at[s]} for s,v in y.items())
                if x.nunique() < 2 or y.nunique() < 2:
                    continue
                overlay = base + .5*panel.spread.at[day]*x
                row = {'factor':factor, 'horizon':horizon, 'date':day, 'assets':int(valid.sum()),
                       'rank_ic':x.rank().corr(y.rank()), 'base_rank_ic':base.rank().corr(y.rank()),
                       'augmented_rank_ic':overlay.rank().corr(y.rank()), 'score_correlation':x.rank().corr(base.rank())}
                weekly.append(row); aligned.append(row)
            forecast = predictive_metrics(pd.DataFrame(points)) if points else {}
            ic = pd.DataFrame(aligned)
            summary_row = {'factor':factor, 'horizon':horizon, 'ic_weeks':len(ic), 'prediction_samples':len(points)}
            if len(ic):
                summary_row.update(ic[['rank_ic','base_rank_ic','augmented_rank_ic','score_correlation']].mean().to_dict())
            report.append({**summary_row, **forecast})
    pd.DataFrame(report).to_csv(OUT/'factor_diagnostics.csv', index=False)
    pd.DataFrame(weekly).to_csv(OUT/'weekly_ic.csv', index=False)


def holdout_screen(metrics, segments):
    by_case = metrics.set_index(['start','cost','case']).sort_index()
    base = by_case.xs(BASELINE, level='case')
    late = segments.loc[(segments.period == '2025+') & (segments.cost == 20.)].set_index('case')
    passes = []
    for name in metrics.case.unique():
        if name == BASELINE:
            continue
        row = by_case.xs(name, level='case').reindex(base.index)
        good = ((row.annual > base.annual+1e-8) & (row.sharpe > base.sharpe+1e-8) &
                (row.drawdown >= base.drawdown-.005)).all()
        dd_ok = row.loc[('2018-01-01', 5.), 'drawdown'] >= -.10 and row.loc[('2022-01-01', 5.), 'drawdown'] >= -.055
        holdout = late.loc[name]
        if good and dd_ok and holdout.annual > late.at[BASELINE,'annual'] and holdout.sharpe > late.at[BASELINE,'sharpe']:
            passes.append(name)
    return passes


def main_study(data):
    experiment = Experiment(data)
    reviewed = data_audit(experiment)
    cases = scenarios()
    targets, holdings, results, segments = {}, [], [], []
    daily = {f'{start}_{cost:g}':{} for start in STARTS for cost in COSTS}
    price_columns = data.prices.columns
    checks = [{'check': 'announced_NAV_values_respect_release_and_age', 'passed': True, 'observations': reviewed}]
    for index, case in enumerate(cases, start=1):
        t = experiment.targets(case)
        targets[case.name] = t
        risk_cols = [s for s in t if s not in [BOND, *DEFENSE, SAT]]
        risky = t[risk_cols]
        bounds = (risky.max().max() <= .30+1e-9 and risky.sum(axis=1).max() <= .70+1e-9
                  and risky.gt(1e-10).sum(axis=1).max() <= 3 and t.sum(axis=1).max() <= 1+1e-9
                  and t.gt(1e-10).sum(axis=1).max() <= 5 and t[SAT].max() <= .30+1e-9)
        if case.pool_rule == 'guarded':
            new = t[list(case.added)]
            bounds &= new.sum(axis=1).max() <= .15+1e-9 and new.gt(1e-10).sum(axis=1).max() <= 1
        checks.append({'check':case.name+'_weight_and_count_limits', 'passed':bool(bounds)})
        for start in STARTS:
            ledger = cash_book(experiment, t, start)
            for cost in COSTS:
                r = trade_returns(ledger, cost)
                daily[f'{start}_{cost:g}'][case.name] = r
                results.append({'case':case.name, 'title':title(case), 'start':start, 'cost':cost,
                                'factor':case.factor, 'strength':case.strength, 'pool_rule':case.pool_rule,
                                'added':','.join(case.added), 'reserve':case.reserve, **summary(ledger, cost)})
                if start == STARTS[0]:
                    for period, left, right in [('2018-2021','2018','2021'), ('2022-2024','2022','2024'),
                                                ('development','2018',TUNE_END), ('2025+','2025',str(END))]:
                        segments.append({'case':case.name, 'cost':cost, 'period':period, **statistics(r.loc[left:right])})
            if start == STARTS[1]:
                weights = pd.DataFrame(ledger.weights, columns=price_columns)
                weights['CASH'] = (1-weights.sum(axis=1)).clip(lower=0.)
                for symbol in weights:
                    s = weights[symbol]
                    holdings.append({'case':case.name, 'symbol':symbol, 'avg_weight':s.mean(), 'held_days':int(s.gt(1e-8).sum())})
        if index % 8 == 0 or index == len(cases):
            print(f'scenarios {index}/{len(cases)}', flush=True)
    frames = {n:pd.DataFrame(values) for n,values in daily.items()}
    for name, frame in frames.items():
        frame.to_csv(OUT/f'daily_{name}bp.csv', index_label='date')
    metrics = pd.DataFrame(results); phases = pd.DataFrame(segments)
    metrics.to_csv(OUT/'performance.csv', index=False, encoding='utf-8-sig')
    phases.to_csv(OUT/'segments.csv', index=False)
    pd.DataFrame(holdings).to_csv(OUT/'holdings_2022.csv', index=False)
    main = metrics.loc[(metrics.start == STARTS[0]) & (metrics.cost == 5.)].set_index('case')
    long_best = main.drop(BASELINE).sharpe.idxmax()
    recent = metrics.loc[(metrics.start == STARTS[1]) & (metrics.cost == 5.)].set_index('case')
    recent_best = recent.drop(BASELINE).sharpe.idxmax()
    training = frames[f'{STARTS[0]}_20']
    dev_best, _ = choose_on_history(training, TUNE_END)
    passes = holdout_screen(metrics, phases)
    selection = {'baseline':BASELINE, 'full_history_best':long_best, 'recent_best':recent_best,
                 'frozen_pre2025_choice':dev_best, 'watch_screen':passes,
                 'development_cutoff':TUNE_END, 'cutoff':str(END)}
    write_json(OUT/'selection.json', selection)
    print(json.dumps(selection, ensure_ascii=False, indent=2), flush=True)
    return experiment, cases, targets, frames, metrics, phases, selection, checks


def representative_cases(cases, metrics, selection):
    candidates = {case.name:case for case in cases}
    primary = metrics.loc[(metrics.start == STARTS[0]) & (metrics.cost == 5.)].set_index('case')
    groups = {
        'direct_pool': [c.name for c in cases if c.pool_rule == 'open'],
        'guarded_pool': [c.name for c in cases if c.pool_rule == 'guarded' and c.factor == 'base'],
        'factor_only': [c.name for c in cases if not c.added and c.factor != 'base' and c.reserve == 'base'],
        'pool_and_factor': [c.name for c in cases if c.added and c.factor != 'base' and c.reserve == 'base'],
        'defense': [c.name for c in cases if c.reserve != 'base'],
    }
    best_by_group = {group:primary.loc[names].sharpe.idxmax() for group,names in groups.items()}
    names = [BASELINE, selection['full_history_best'], selection['recent_best'], selection['frozen_pre2025_choice'],
             *best_by_group.values()]
    # Matched controls separate the asset universe from the added score.
    for name in list(dict.fromkeys(names)):
        c = candidates[name]
        if c.added and c.factor != 'base':
            names.extend(x.name for x in cases if x.added == c.added and x.pool_rule == c.pool_rule
                         and x.factor == 'base' and x.reserve == 'base')
        if c.reserve != 'base':
            names.extend(x.name for x in cases if x.added == c.added and x.pool_rule == c.pool_rule
                         and x.factor == c.factor and x.strength == c.strength and x.reserve == 'base')
    return best_by_group, [candidates[name] for name in dict.fromkeys(names)]


def annual_validation(experiment, cases, training):
    by_name = {case.name:case for case in cases}
    choices, notes = {}, []
    for year in range(2022, END.year+1):
        preceding = training.index[training.index.year < year]
        cutoff = preceding[-21]
        name, sharpe = choose_on_history(training, cutoff)
        choices[year] = by_name[name]
        notes.append({'year':year, 'selection_data_end':str(cutoff.date()), 'case':name,
                      'title':title(by_name[name]), 'training_sharpe_20bp':sharpe})
    target = experiment.yearly_path(choices)
    assert target.index.is_unique and target.index.equals(experiment.weekly.rename('signal_date'))
    target.to_csv(OUT/'annual_policy_targets.csv')
    ledger = cash_book(experiment, target, STARTS[1])
    write_json(OUT/'annual_policy_choices.json', notes)
    return pd.DataFrame([{'cost':cost, **summary(ledger, cost)} for cost in COSTS])


def robustness(experiment, finalists, targets):
    default = Settings()
    alternatives = {
        'share_lag_5': replace(default, flow_lag=5),
        'correlation_.60': replace(default, correlation_limit=.60),
        'correlation_.80': replace(default, correlation_limit=.80),
        'new_cap_.10': replace(default, new_weight_cap=.10),
        'new_cap_.20': replace(default, new_weight_cap=.20),
        'rate_10bp': replace(default, rate_trigger_pct_point=.10),
        'rate_30bp': replace(default, rate_trigger_pct_point=.30),
    }
    output = []

    def record(case, scenario, t, cost, delay=0):
        for start in STARTS:
            ledger = cash_book(experiment, t, start, delay=delay)
            output.append({'test':scenario, 'case':case.name, 'start':start, 'cost':cost, **summary(ledger, cost)})

    for case in finalists:
        record(case, 'cost_35bp', targets[case.name], 35.)
        record(case, 'extra_execution_day', targets[case.name], 20., delay=1)
    for name, settings in alternatives.items():
        if name.startswith('rate'):
            chosen = [c for c in finalists if c.reserve in ('rate_switch','both')]
        elif name == 'share_lag_5':
            chosen = [c for c in finalists if c.added or c.reserve != 'base' or any(f.startswith('flow') for f in FEATURES[c.factor])]
        else:
            chosen = [c for c in finalists if c.pool_rule == 'guarded']
        if not chosen:
            continue
        alternate = Experiment(experiment.data, settings)
        for case in chosen:
            record(case, name, alternate.targets(case), 20.)
    pd.DataFrame(output).to_csv(OUT/'robustness.csv', index=False)


def verify(experiment, cases, targets, checks):
    def equality(name, left, right, tolerance=1e-10):
        error = float(np.max(np.abs(np.asarray(left)-np.asarray(right))))
        checks.append({'check':name, 'passed':error < tolerance, 'max_error':error})

    base = experiment.base.signals.reindex(columns=experiment.data.prices.columns, fill_value=0.)
    equality('CL120_full_production_targets', targets[BASELINE], base)
    for case in cases:
        t = targets[case.name]
        equality(case.name+'_production_signal_reconciliation', t, experiment.targets(case, reference=True))
        reference = run_backtest(experiment.data.prices, t, date(2022,1,1), END, fee_bps=0, slippage_bps=20)
        ledger = cash_book(experiment, t, STARTS[1])
        equality(case.name+'_daily_production_backtest_reconciliation', trade_returns(ledger, 20.), reference.equity.daily_return)
        if not reference.trades.empty:
            checks.append({'check':case.name+'_signal_precedes_execution',
                           'passed':bool((reference.trades.execution_date > reference.trades.signal_date).all())})
    # Truncate midweek and remove the last unfinished-week decision before comparing.
    for cut in ('2020-06-17','2024-09-27','2025-11-19'):
        data = experiment.data
        sliced = Snapshot(data.prices.loc[:cut], data.raw.loc[:cut], data.adjustment.loc[:cut],
                          data.amount.loc[:cut], data.shares.loc[:cut], data.nav, data.shibor.loc[:cut], data.products)
        prefix = Experiment(sliced)
        past = experiment.weekly[experiment.weekly < pd.Timestamp(cut)]
        for case in cases:
            equality(case.name+'_prefix_'+cut, prefix.targets(case).loc[past], targets[case.name].loc[past])


def comparison_windows(experiment, frames, representatives):
    daily = frames[f'{STARTS[0]}_5']
    days = daily.index
    market = experiment.data.prices['510300'].pct_change(fill_method=None).reindex(days)
    monthly_market = (1+market).groupby(days.to_period('M')).prod()-1
    # Labels describe the realized market after the fact. They are never trading inputs.
    up_months = monthly_market.index[monthly_market >= .03]
    down_months = monthly_market.index[monthly_market <= -.03]
    rows = []
    for name in representatives:
        r = daily[name]
        monthly = (1+r).groupby(days.to_period('M')).prod()-1
        nav = (1+r).cumprod()
        drawdown = nav/nav.cummax().clip(lower=1)-1
        trough = drawdown.idxmin()
        peak = nav.loc[:trough].idxmax()
        rows.append({'case':name,'strong_month_count':len(up_months),'weak_month_count':len(down_months),
                     'average_strong_month':monthly.loc[up_months].mean(), 'average_weak_month':monthly.loc[down_months].mean(),
                     'drawdown_start':peak,'drawdown_trough':trough,'worst_month':monthly.min()})
    pd.DataFrame(rows).to_csv(OUT/'market_regimes.csv', index=False)


def mechanism_checks(experiment, cases, targets, frames, selection, checks):
    """Explain weak edges and evaluate the development choice from a common starting state."""
    candidates = {case.name:case for case in cases}
    chosen = candidates[selection['frozen_pre2025_choice']]
    from_baseline = experiment.yearly_path({2025:chosen, 2026:chosen})
    past = from_baseline.loc[:TUNE_END]
    error = float((past-targets[BASELINE].loc[past.index]).abs().to_numpy().max())
    checks.append({'check':'frozen_pre2025_policy_starts_from_same_baseline_history', 'passed':error<1e-10,
                   'max_error':error})
    replay = cash_book(experiment, from_baseline, STARTS[0])
    holdout_rows = []
    for cost in COSTS:
        baseline = frames[f'{STARTS[0]}_{cost:g}'][BASELINE].loc['2025':]
        holdout_rows.append({'case':BASELINE, 'cost':cost, **statistics(baseline)})
        holdout_rows.append({'case':chosen.name, 'cost':cost, **statistics(trade_returns(replay, cost).loc['2025':])})
    pd.DataFrame(holdout_rows).to_csv(OUT/'frozen_2025_comparison.csv', index=False)
    from_baseline.to_csv(OUT/'frozen_2025_policy_targets.csv')

    # Neighborhood is an explanation of the already chosen continuous-momentum case.
    # It does not enter the original selection, ranking or family significance calculation.
    original = experiment.panel(Scenario(BASELINE))
    path_results = []
    for window in (20,40,60):
        u = (trend_consistency(original.prices, window)/.35).clip(-1,1).fillna(0.)
        u[BOND] = 0.
        for strength in (.125,.25,.5):
            scores = original.score + u.mul(original.spread*strength, axis=0)
            core = original.engine.signals(BASE, score_override=scores, eligibility_mask=original.eligibility)
            target = experiment.compose(core, Scenario(BASELINE))
            if window == 40 and strength == .25:
                error = float((target-targets['core_path_0.25']).abs().to_numpy().max())
                checks.append({'check':'path_neighborhood_center_matches_primary', 'passed':error<1e-10,
                               'max_error':error})
            for start in STARTS:
                ledger = cash_book(experiment, target, start)
                for cost in COSTS:
                    path_results.append({'window':window, 'strength':strength, 'start':start, 'cost':cost,
                                         **summary(ledger, cost)})
    pd.DataFrame(path_results).to_csv(OUT/'path_neighborhood_posthoc.csv', index=False)

    base = targets[BASELINE]
    ex_pos = experiment.calendar.searchsorted(base.index, side='right')
    ex_pos = ex_pos[ex_pos<len(experiment.calendar)]
    duration = []
    for name, compare in targets.items():
        different = compare.sub(base).abs().max(axis=1).iloc[:len(ex_pos)].gt(1e-8).to_numpy()
        selection_change = compare.gt(1e-8).ne(base.gt(1e-8)).any(axis=1).iloc[:len(ex_pos)].to_numpy()
        for start in STARTS:
            use = experiment.calendar[ex_pos] >= pd.Timestamp(start)
            duration.append({'case':name,'start':start,'weeks':int(use.sum()),
                             'different_targets':int((use&different).sum()),
                             'different_selected_assets':int((use&selection_change).sum())})
    pd.DataFrame(duration).to_csv(OUT/'target_change_frequency.csv', index=False)


def execute():
    OUT.mkdir(exist_ok=True, parents=True)
    plan = experiment_plan()
    plan_path = OUT/'experiment_plan.json'
    if plan_path.exists():
        current = json.loads(json.dumps(plan, ensure_ascii=False))
        if current != json.loads(plan_path.read_text(encoding='utf-8')):
            raise ValueError('The scenario grid or evaluation protocol differs from the frozen plan')
    else:
        write_json(plan_path, plan)
    before = protected()
    study = main_study(read_snapshot())
    experiment, cases, targets, frames, metrics, _, selection, checks = study
    best_by_group, finalists = representative_cases(cases, metrics, selection)
    selection['best_by_group'] = best_by_group
    selection['finalists'] = [c.name for c in finalists]
    write_json(OUT/'selection.json', selection)
    for case in finalists:
        targets[case.name].to_csv(OUT/f'targets_{case.name}.csv')
    print('Temporal validation, diagnostic IC and stress tests', flush=True)
    annual = annual_validation(experiment, cases, frames[f'{STARTS[0]}_20'])
    annual.to_csv(OUT/'annual_policy_results.csv', index=False)
    checks.append({'check':'annual_policy_respects_signal_calendar', 'passed':True})
    comparison_windows(experiment, frames, selection['finalists'])
    fixed_diagnostics = ['core_flow_reverse_0.25', 'core_flow_follow_0.25', 'core_base_0_rate_switch']
    stress_cases = {c.name:c for c in [*finalists, *[c for c in cases if c.name in fixed_diagnostics]]}
    robustness(experiment, list(stress_cases.values()), targets)
    mechanism_checks(experiment, cases, targets, frames, selection, checks)
    for cost in (5,20):
        result = paired_bootstrap(frames[f'{STARTS[0]}_{cost}'].to_numpy(), reps=1500)
        write_json(OUT/f'bootstrap_{cost}bp.json', result)
    diagnostics(experiment)
    verify(experiment, finalists, targets, checks)
    checks.append({'check':'protected_strategy_and_live_files_unchanged', 'passed':before == protected()})
    write_json(OUT/'checks.json', checks)
    digest = hashlib.sha256(pd.util.hash_pandas_object(experiment.data.prices,index=True).values.tobytes()).hexdigest()
    source_files = [Path(__file__), ROOT/'research_joint_data.py', ROOT/'etf_rotation/etf_factors.py']
    input_files = sorted(CACHE.glob('*.csv'))
    write_json(OUT/'manifest.json', {'through':END, 'cases':len(cases), 'rows':len(metrics), 'checks':len(checks),
               'all_checks_passed':all(c['passed'] for c in checks), 'price_hash':digest, 'protected':before,
               'input_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in input_files},
               'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}})
    if not all(c['passed'] for c in checks):
        raise AssertionError('One or more numerical/timing checks failed')
    print(f'Validated {len(cases)} cases and {len(checks)} checks', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='Prepare isolated Tushare data, then exit')
    args = parser.parse_args()
    if args.download:
        prepare()
    else:
        execute()


if __name__ == '__main__':
    main()
