"""Review the bank/consumer holding cycle, profit protection, and sector coverage."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from etf_rotation.backtest import run_backtest
from etf_rotation.config import BUFFERED_MOMENTUM_STRATEGY_NAME, ETF_NAMES, LEGACY_CORE_NAMES, PORTFOLIO_ETF_NAMES
from etf_rotation.data import tushare_code
from etf_rotation.extended_factors import rolling_ivol
from etf_rotation.factors import FactorSpec, compute_factor
from etf_rotation.mean_reversion import defensive_funding_targets
from etf_rotation.portfolio_strategy import portfolio_signals
from etf_rotation.risk_overlay import ExitRule
from etf_rotation.risk_strategy import BOND, RiskConfig, risk_controlled_signals, risk_score_components
from etf_rotation.strategy_state import load_rotation_state
from live_signal import signal_score_details
from research_cl120_pool_expansion import A_BASE, BASE, protected
from research_dec14_data import BANK, CACHE, CONSUMER, END, FRIDAY, OUT, POOL, ROOT, SAME_BANK_INDEX, read_quotes, read_shares
from research_joint_data import read_csv, write_json
from research_overfitting_audit import CoreAudit, simulate
from research_risk_overlay import (CASE_BY_NAME, Case, DEFAULT, EPS, RiskStudy, book_with_exits, event_panel,
                                   event_summary, paired_risk_intervals, trade_audit)
from research_volume_cl120 import Data, START, SWITCH, returns, statistics_rows

PHASES = {'full': (START, str(END)), 'train': (START, '2021-12-31'), 'since2022': (SWITCH, str(END)),
          'validation': (SWITCH, '2024-12-31'), 'late': ('2025-01-01', str(END)),
          'post_nov27': ('2026-11-30', str(END))}
FEE = (5., 20., 35.)
GIVEBACK = (
    Case('giveback_3_50', '峰值浮盈3%，回吐50%减半', ExitRule('profit_giveback', .50, activation_gain=.03, minimum_pullback=.02)),
    Case('giveback_5_50', '峰值浮盈5%，回吐50%减半', ExitRule('profit_giveback', .50, activation_gain=.05, minimum_pullback=.02)),
    Case('giveback_5_65', '峰值浮盈5%，回吐65%减半', ExitRule('profit_giveback', .65, activation_gain=.05, minimum_pullback=.02)),
    Case('giveback_8_50', '峰值浮盈8%，回吐50%减半', ExitRule('profit_giveback', .50, activation_gain=.08, minimum_pullback=.02)),
    Case('giveback_confirm', '浮盈5%回吐一半且相对弱势', ExitRule('profit_giveback', .50, activation_gain=.05, minimum_pullback=.02)),
)
WEAK = {'weekly_weak10': 10, 'weekly_weak20': 20}
RISK_CASES = (DEFAULT, *GIVEBACK, Case('weekly_weak10', '周度10日相对弱势减半'),
              Case('weekly_weak20', '周度20日相对弱势减半'),
              CASE_BY_NAME['loss5_full'], CASE_BY_NAME['trail6_half'], CASE_BY_NAME['budget_loose'])


def describe_plan():
    return {'freeze': str(FRIDAY), 'requested_through': str(END), 'exit_cases': [asdict(case) for case in RISK_CASES],
            'exit_condition': ('Check each close since the first fill. Exit uses the following close and only runs before '
                               'the next scheduled rebalance. Absolute pullback must reach two percent; never recompute '
                               'the profit anchor on a weekly top-up. Confirmed exits require MA20 and relative 10d weakness.'),
            'weekly_guard': ('When absolute 20d return, MA20 deviation and relative return are all negative, scale a held '
                             'risk ETF target by half at the regular execution. Relative windows 10 and 20 days.'),
            'new_pool': POOL, 'historical_admission': '252 observed days, past median amount at least RMB10m, past size proxy at least RMB200m',
            'pool_models': ('Direct addition, or at most one conditional new risk slot. Keep incumbent score dispersion and '
                            'IVOL comparison fixed. Conditional maximum weight 15%, correlation <=.70 to surviving '
                            'incumbents; when full require a score margin of .25 original score dispersion.'),
            'time_split': ('Apply research exits and expansion from 2022 with common holdings. Also compute continuous 2018 '
                           'research paths and separate 2022–2024 and 2025+ consistency. These history slices are already observed.'),
            'fees': FEE}


def as_panel(quotes, names, field, index):
    return pd.DataFrame({symbol: quotes[symbol][field] for symbol in names}, index=index)


def data_for_risk(quotes, symbols):
    common = min(quotes[name].index[-1] for name in symbols)
    index = quotes['510300'].loc[:common].index
    prices, amount, adjustment = [as_panel(quotes, symbols, key, index) for key in ('close', 'amount_yuan', 'adj_factor')]
    return Data(prices, pd.DataFrame(np.nan, index=index, columns=prices.columns), amount, adjustment)


def actual_rules(prices):
    new = load_rotation_state(ROOT/'data/rotation_state.json')
    old = load_rotation_state(ROOT/'data/rotation_state_20261006.json', expected_strategy=BUFFERED_MOMENTUM_STRATEGY_NAME)
    activation = pd.Timestamp(old.effective_signal_date)
    new_core = pd.Timestamp(new.effective_signal_date)
    core = prices.loc['2022':, list(ETF_NAMES)]
    legacy = core[list(LEGACY_CORE_NAMES)]
    six = risk_controlled_signals(legacy, RiskConfig.previous_default())
    seven = risk_controlled_signals(legacy, RiskConfig.buffered_momentum(), **old.signal_kwargs(legacy))
    bundle = portfolio_signals(core, prices.loc['2019':, ['512890']], new, BASE)
    targets = pd.concat([six.loc[six.index < activation], seven.loc[(seven.index >= activation) & (seven.index < new_core)],
                         bundle.signals.loc[new_core:]]).reindex(columns=prices.columns).fillna(0.)
    return targets, bundle, new


def current_metrics(prices, date, symbol):
    y = prices[symbol].loc[:date]
    return {f'momentum_{window}': float(y.iloc[-1]/y.iloc[-window-1]-1) for window in (5, 10, 20, 40)} | {
        f'ma_{window}_distance': float(y.iloc[-1]/y.tail(window).mean()-1) for window in (20, 40)}


def disclosed_nav(symbol, today):
    frame = read_csv(CACHE/f'nav_{symbol}.csv')
    frame['date'] = pd.to_datetime(frame.nav_date, format='%Y%m%d', errors='coerce')
    frame['announced'] = pd.to_datetime(frame.ann_date, format='%Y%m%d', errors='coerce')
    frame['unit_nav'] = pd.to_numeric(frame.unit_nav, errors='coerce')
    valid = frame.announced.le(today) & frame.date.le(frame.announced) & frame.unit_nav.gt(0)
    return frame.loc[valid].sort_values(['date', 'announced']).drop_duplicates('date', keep='last').set_index('date').unit_nav


def market_review(study, quotes):
    prices = study.data.prices
    targets, bundle, actual_state = actual_rules(prices)
    end = prices.index[-1]
    replay = run_backtest(prices, targets, pd.Timestamp('2026-09-01').date(), end.date())
    episodes = []
    for symbol in (BANK, CONSUMER):
        owned = replay.weights[symbol].gt(EPS)
        since = owned.index[owned & ~owned.shift(1, fill_value=False)][-1]
        marks = prices.loc[since:, symbol]
        high = marks.idxmax()
        current_gain, high_gain = marks.iloc[-1]/marks.iloc[0]-1, marks.max()/marks.iloc[0]-1
        raw = quotes[symbol].raw_close
        episodes.append({'symbol': symbol, 'entry': since, 'peak': high, 'as_of': end, 'holding_sessions': len(marks),
                         'entry_price': raw.loc[since], 'peak_price': raw.loc[high], 'last_price': raw.loc[end],
                         'peak_gain': high_gain, 'gain': current_gain, 'drawdown_from_peak': marks.iloc[-1]/marks.max()-1,
                         'giveback_fraction': (high_gain-current_gain)/high_gain if high_gain > 0 else np.nan,
                         'adj_factor_changes_since_entry': int(quotes[symbol].adj_factor.loc[since:end].nunique())-1,
                         **current_metrics(prices, end, symbol)})
    history = pd.DataFrame(episodes)
    history.to_csv(OUT/'holding_episodes.csv', index=False, encoding='utf-8-sig')

    by_week = []
    signals = bundle.core_signals.loc['2026-10-30':str(FRIDAY)]
    for day, row in signals.iterrows():
        explanations = signal_score_details(bundle.prices[list(ETF_NAMES)], BASE, row,
                                              universe_activation_dates=actual_state.universe_activation_dates(),
                                              ivol_filter=bundle.ivol_filter)
        selected = replay.trades.loc[replay.trades.signal_date.eq(day)]
        execution = selected.execution_date.iloc[0] if len(selected) else pd.NaT
        selected_names = [r['symbol'] for r in explanations if r['rank'] is not None]
        for entry in explanations:
            if entry['symbol'] in (BANK, CONSUMER):
                symbol = entry['symbol']
                by_week.append({'signal_date': day, 'execution_date': execution, 'qualifying': len(selected_names),
                                'qualifying_symbols': ','.join(selected_names), **entry, **current_metrics(prices, day, symbol)})
    weekly = pd.DataFrame(by_week)
    weekly.to_csv(OUT/'weekly_ranks.csv', index=False, encoding='utf-8-sig')
    saved_plan = ROOT/'output/live_signal.json'
    match = None
    if saved_plan.exists():
        plan = json.loads(saved_plan.read_text(encoding='utf-8'))
        if plan['signal_date'] == str(FRIDAY):
            weights = pd.Series(plan['target_weights']).reindex(prices.columns, fill_value=0.)
            np.testing.assert_allclose(targets.loc[str(FRIDAY)], weights, rtol=0., atol=6e-7)
            match = True

    peak = pd.Timestamp(history.loc[history.symbol.eq(BANK), 'peak'].iat[0])
    cohort_symbols = [BANK, SAME_BANK_INDEX, CONSUMER, '510300', '512890', BOND]
    comparison = as_panel(quotes, cohort_symbols, 'close', prices.loc[peak:end].index)
    market = (comparison.iloc[-1]/comparison.iloc[0]-1).rename('since_bank_peak').to_frame()
    market['last_daily_return'] = comparison.pct_change(fill_method=None).iloc[-1]
    for symbol in (BANK, CONSUMER):
        nav = disclosed_nav(symbol, end)
        common = nav.index.intersection(comparison.index)
        market.loc[symbol, 'latest_known_nav_date'] = str(common[-1].date())
        market.loc[symbol, 'nav_period_return'] = nav.loc[common[-1]]/nav.loc[common[0]]-1
        paired_raw = quotes[symbol].raw_close.loc[common]
        market.loc[symbol, 'same_period_price_return'] = paired_raw.iloc[-1]/paired_raw.iloc[0]-1
        shares = read_shares(symbol).loc[peak:end]
        if len(shares) > 1:
            market.loc[symbol, 'share_change'] = shares.iloc[-1]/shares.iloc[0]-1
            market.loc[symbol, 'share_date'] = str(shares.index[-1].date())
    market.to_csv(OUT/'recent_market_comparison.csv', encoding='utf-8-sig')

    realized = prices.ffill(limit=3).pct_change(fill_method=None).reindex(replay.weights.index)
    yesterday = replay.weights[prices.columns].shift(1).fillna(0.)
    item = (yesterday * realized.fillna(0.)).loc[peak:].iloc[1:]
    total_gross = replay.equity.gross_return.loc[item.index].to_numpy()
    np.testing.assert_allclose(item.sum(axis=1), total_gross, atol=1e-10, rtol=0.)
    scale = np.divide(np.log1p(total_gross), total_gross, out=np.ones(len(item)), where=np.abs(total_gross) > 1e-14)
    attribution = item.mul(scale, axis=0).sum().to_dict()
    attribution['cost'] = float(np.log1p(-replay.equity.cost_fraction.loc[item.index]).sum())
    portfolio_return = float(replay.equity.strategy_nav.loc[end]/replay.equity.strategy_nav.loc[peak]-1)
    np.testing.assert_allclose(np.expm1(sum(attribution.values())), portfolio_return, atol=1e-10, rtol=0.)
    write_json(OUT/'recent_account_model.json', {'start': peak, 'end': end, 'portfolio_return': portfolio_return,
               'log_attribution': attribution, 'signal_plan_reproduced': match,
               'average_prior_weights': yesterday.loc[item.index].mean().to_dict(),
               'bank_consumer_return_correlation_60': float(prices[[BANK, CONSUMER]].pct_change(fill_method=None).tail(60).corr().iat[0, 1])})
    return targets, weekly, comparison


def weakness(data, window):
    p = data.prices
    r = p.pct_change(window, fill_method=None)
    relative = r.sub(r['510300'], axis=0)
    under_ma = p.lt(p.rolling(20, min_periods=20).mean())
    return (under_ma & p.pct_change(20, fill_method=None).lt(0) & relative.lt(0))


def review_targets(study, case, after, *, targets=None):
    targets = study.planned_targets(case, after=after) if targets is None else targets.copy()
    if case.name in WEAK:
        m = weakness(study.data, WEAK[case.name]).loc[targets.index]
        m.loc[m.index < after] = False
        m[BOND] = False
        removed = (targets*.5).where(m, 0.)
        targets -= removed
        bond_ok = study.bond_allowed[study.index.get_indexer(targets.index)]
        targets[BOND] += removed.sum(axis=1).where(bond_ok, 0.)
    return targets


def risk_run(study, case, after, *, delay=0, targets=None):
    exit_ok = weakness(study.data, 10).to_numpy() if case.name == 'giveback_confirm' else None
    return book_with_exits(study, review_targets(study, case, after, targets=targets), case, after=after,
                           delay=delay, exit_eligibility=exit_ok)


def risk_research(study, actual_targets):
    full = {case.name: risk_run(study, case, START) for case in RISK_CASES}
    same = {case.name: risk_run(study, case, SWITCH) for case in RISK_CASES}
    for label, runs in (('continuous', full), ('shared_start', same)):
        statistics_rows({name: item.book for name, item in runs.items()}, periods=PHASES, costs=FEE).to_csv(
            OUT/f'exits_{label}.csv', index=False, encoding='utf-8-sig')
    histories = event_panel(study, full['default'], cases=[*GIVEBACK, CASE_BY_NAME['loss5_full'], CASE_BY_NAME['trail6_half']],
                            exit_masks={'giveback_confirm': weakness(study.data, 10).to_numpy()})
    event_summary(histories, full['default'].book.dates, PHASES).to_csv(OUT/'exit_event_statistics.csv', index=False, encoding='utf-8-sig')
    histories.to_csv(OUT/'exit_events.csv', index=False, encoding='utf-8-sig')
    delay = {case.name: risk_run(study, case, SWITCH, delay=1).book for case in RISK_CASES}
    statistics_rows(delay, periods=PHASES, costs=(20.,)).to_csv(OUT/'exits_delay_stress.csv', index=False, encoding='utf-8-sig')
    comparison = ('giveback_5_50', 'giveback_5_65', 'giveback_confirm', 'weekly_weak10', 'trail6_half', 'budget_loose')
    intervals = [{'case': name, **row} for name in comparison
                 for row in paired_risk_intervals(same['default'], same[name])]
    pd.DataFrame(intervals).to_csv(OUT/'exit_paired_intervals.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame({'case': name, **trade_audit(run)} for name, run in same.items()).to_csv(
        OUT/'exit_execution_counts.csv', index=False, encoding='utf-8-sig')
    recent = {case.name: risk_run(study, case, '2026-11-09', targets=actual_targets) for case in RISK_CASES if case.style is None}
    copies = {name: run.trades.assign(case=name) for name, run in recent.items()}
    pd.concat(copies).loc[lambda f:f.execution_date.ge('2026-11-09')].to_csv(OUT/'exits_recent_trades.csv', index=False, encoding='utf-8-sig')
    period = {'recent_peak': ('2026-11-27', str(END))}
    statistics_rows({name:r.book for name,r in recent.items()}, periods=period, costs=(5., 20.)).to_csv(
        OUT/'exits_recent_replay.csv', index=False, encoding='utf-8-sig')
    return same


@dataclass(frozen=True)
class Expansion:
    name: str
    added: tuple[str, ...] = ()
    guarded: bool = False


def expansion_cases():
    groups = {symbol: (symbol,) for symbol in POOL}
    groups |= {'coverage': tuple(symbol for symbol in POOL if symbol not in ('159326', '562500')),
               'equipment': ('159326', '562500'), 'all': tuple(POOL)}
    return [Expansion('default')] + [Expansion(f'{label}_{tag}', members, guarded=tag == 'guarded')
                                     for label, members in groups.items() for tag in ('direct', 'guarded')]


class PoolReview:
    def __init__(self, quotes, study, *, size_lag=2, extra_listings=None, ivol_exempt=()):
        self.study = study
        self.base = study.baseline
        self.quotes = quotes
        self.size_lag = size_lag
        self.index = study.index
        metadata = read_csv(CACHE/'products.csv').set_index('ts_code')
        self.listing = {s: pd.to_datetime(str(int(metadata.at[tushare_code(s), 'list_date'])), format='%Y%m%d') for s in POOL}
        if extra_listings:
            self.listing.update(extra_listings)
        candidates = list(self.listing)
        self.ivol_exempt = frozenset(ivol_exempt)
        self.names = [*ETF_NAMES, *candidates, '512890']
        self.prices = as_panel(quotes, self.names, 'close', self.index)
        self.raw = as_panel(quotes, candidates, 'raw_close', self.index)
        self.amount = as_panel(quotes, candidates, 'amount_yuan', self.index)
        for symbol, listing in self.listing.items():
            self.prices.loc[:listing-pd.Timedelta(days=1), symbol] = np.nan
            self.raw.loc[:listing-pd.Timedelta(days=1), symbol] = np.nan
            self.amount.loc[:listing-pd.Timedelta(days=1), symbol] = np.nan
        self.shares = pd.DataFrame({s: read_shares(s) for s in candidates}, index=self.index)
        self.candidate_days = self.prices[candidates].notna().cumsum()
        self.liquidity = self.amount.where(self.amount.gt(0)).rolling(20, min_periods=18).median()
        self.size = self.shares.ffill(limit=2) * self.raw
        self.admission = (self.candidate_days.ge(252) & self.liquidity.shift(1).ge(10_000_000)
                          & self.size.shift(size_lag).ge(200_000_000))
        self.core = self.prices.drop(columns='512890')
        self.eligible = self.candidate_eligibility()
        self.correlation = {}

    def candidate_eligibility(self):
        candidates = list(self.listing)
        m20 = compute_factor(self.core, FactorSpec('momentum', 20))
        m40 = compute_factor(self.core, FactorSpec('momentum', 40))
        vol = compute_factor(self.core, FactorSpec('volatility', 60))
        ma = compute_factor(self.core, FactorSpec('ma_zscore', 20))
        trend = compute_factor(self.core, FactorSpec('trend', 40))
        # Candidate scores use the old cross-sectional scale. This also keeps existing scores invariant.
        momentum = risk_score_components(m20, m40, vol, BASE, ma)['base_score'][candidates]
        ma_adjustment = (-ma[candidates]/3).clip(-1, 1).fillna(0.).mul(self.study.spread*BASE.ma_reversion_strength, axis=0)
        self.score = pd.concat([self.study.score, momentum+ma_adjustment], axis=1)
        residual = rolling_ivol(self.core, 120)
        peers = residual[list(A_BASE)]
        peer_count = peers.notna().sum(axis=1)
        gates = self.admission & m40[candidates].gt(0) & trend[candidates].gt(0) & vol[candidates].gt(0)
        for symbol in self.listing.keys() - self.ivol_exempt:
            value = residual[symbol]
            rank = (peers.lt(value, axis=0).sum(axis=1) + .5*peers.eq(value, axis=0).sum(axis=1))/peer_count.where(peer_count.gt(0))
            gates[symbol] &= value.isna() | peer_count.lt(2) | rank.le(.75)
        return gates

    def rho(self, symbol, peer):
        key = symbol, peer
        if key not in self.correlation:
            daily = self.prices[[symbol, peer]].pct_change(fill_method=None)
            self.correlation[key] = daily[symbol].rolling(60, min_periods=45).corr(daily[peer])
        return self.correlation[key]

    def allowed(self, spec: Expansion, after, correlation_limit, score_margin):
        new = self.eligible[list(spec.added)].copy()
        new.loc[new.index < after] = False
        if not spec.guarded:
            return new
        allowed = new & False
        core = self.base.core_signals.drop(columns=BOND)
        for day, scores in core.loc[after:].iterrows():
            potential = [s for s in spec.added if new.at[day, s]]
            if not potential:
                continue
            held = sorted(scores.index[scores.gt(EPS)], key=lambda s: (-self.score.at[day, s], s))
            bound = -np.inf
            if len(held) == BASE.max_risky_positions:
                weakest = held.pop()
                bound = self.score.at[day, weakest] + score_margin*self.study.spread.at[day]
            for symbol in sorted(potential, key=lambda s: (-self.score.at[day, s], s)):
                if self.score.at[day, symbol] > bound and all(self.rho(symbol, other).at[day] <= correlation_limit for other in held):
                    allowed.at[day, symbol] = True
                    break
        return allowed

    def targets(self, spec, *, after=SWITCH, reference=False, correlation_limit=.70, score_margin=.25,
                cap=.15):
        if not spec.added:
            return self.base.signals.reindex(columns=self.names, fill_value=0.)
        columns = [*ETF_NAMES, *spec.added]
        prices = self.core[columns]
        allowed = pd.concat([self.base.ivol_filter.eligibility_mask, self.allowed(spec, after, correlation_limit, score_margin)], axis=1)
        score = self.score[columns].copy()
        if reference:
            f = lambda name, n: compute_factor(prices, FactorSpec(name, n))
            original = risk_score_components(f('momentum', 20), f('momentum', 40), f('volatility', 60), BASE,
                                             f('ma_zscore', 20))['score']
            core = risk_controlled_signals(prices, BASE, score_overlay=score-original,
                                           eligibility_mask=allowed, **self.study.rotation.signal_kwargs(prices))
        else:
            core = CoreAudit(prices, self.study.rotation).signals(BASE, score_override=score,
                                                                    eligibility_mask=allowed)
        if spec.guarded:
            found = core[list(spec.added)]
            clipped = found.clip(upper=cap)
            freed = (found-clipped).sum(axis=1)
            core[list(spec.added)] = clipped
            core[BOND] += freed.where(core[BOND].gt(0.), 0.)
        state = self.study.rotation.dividend_policy
        targets = defensive_funding_targets(self.prices, core, self.base.satellite_states, state.symbol, state.max_weight)
        return targets.reindex(columns=self.names, fill_value=0.)


def coverage_table(pool: PoolReview):
    rows = []
    pct = pool.prices.pct_change(fill_method=None)
    asof = pd.Timestamp(FRIDAY)
    for symbol in POOL:
        sample = pct.loc[:asof].tail(252)
        peers = [*A_BASE, '159941', '513180', '513520', '512890']
        correlations = sample[peers].corrwith(sample[symbol]).where(sample[peers].notna().mul(sample[symbol].notna(), axis=0).sum().ge(100))
        down = sample.loc[sample['510300'].lt(0)]
        draw_correlations = down[peers].corrwith(down[symbol]).where(down[peers].notna().mul(down[symbol].notna(), axis=0).sum().ge(55))
        size = pool.size[symbol].loc[:asof].dropna()
        week = pool.base.signals.loc[SWITCH:str(FRIDAY)].index
        factors = current_metrics(pool.prices, asof, symbol)
        rows.append({'symbol': symbol, 'industry': POOL[symbol], 'listing_date': pool.listing[symbol],
                     'size_rmb': size.iloc[-1] if len(size) else np.nan, 'size_date': size.index[-1] if len(size) else pd.NaT,
                     'turnover_median_20_rmb': pool.liquidity.at[asof, symbol],
                     'most_correlated': correlations.idxmax() if correlations.notna().any() else '',
                     'max_correlation': correlations.max(), 'max_down_day_correlation': draw_correlations.max(),
                     'bank_correlation': correlations.get(BANK), 'consumer_correlation': correlations.get(CONSUMER),
                     'admitted_weeks_2022': int(pool.admission.loc[week, symbol].sum()),
                     'qualified_weeks_2022': int(pool.eligible.loc[week, symbol].sum()),
                     'admitted_dec11': bool(pool.admission.at[asof, symbol]), 'qualified_dec11': bool(pool.eligible.at[asof, symbol]),
                     'score_dec11': pool.score.at[asof, symbol], **factors})
    return pd.DataFrame(rows)


def expansion_research(quotes, study):
    pool = PoolReview(quotes, study)
    coverage = coverage_table(pool)
    coverage.to_csv(OUT/'industry_coverage.csv', index=False, encoding='utf-8-sig')
    scenarios = expansion_cases()
    actual = {}
    results, holding = [], []
    for label, after, start in [('continuous', START, START), ('shared_2022', SWITCH, START),
                                ('shared_2025', '2025-01-01', START)]:
        ledgers = {}
        for spec in scenarios:
            target = pool.targets(spec, after=after)
            ledger = simulate(pool.prices, target, start, cost_bps=0.)
            ledgers[spec.name] = ledger
            if label == 'shared_2022':
                actual[spec.name] = target
                for symbol in spec.added:
                    weights = pd.Series(ledger.weights[:, pool.prices.columns.get_loc(symbol)], index=ledger.dates).loc[SWITCH:]
                    holding.append({'case': spec.name, 'symbol': symbol, 'days_held': int(weights.gt(EPS).sum()),
                                    'average_weight': weights.mean(), 'max_daily_weight': weights.max(),
                                    'weight_dec11': float(target.at[pd.Timestamp(FRIDAY), symbol])})
        results.append(statistics_rows(ledgers, periods=PHASES, costs=FEE).assign(replay=label))
    grid = pd.concat(results, ignore_index=True)
    grid.to_csv(OUT/'pool_comparison.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(holding).to_csv(OUT/'pool_holding_days.csv', index=False, encoding='utf-8-sig')

    showcase = ('default', '159938_guarded', '159611_guarded', '159870_guarded', '159326_guarded', 'all_guarded')
    focus = grid.query("replay == 'shared_2025' and period == 'late' and cost_bps == 20 and case != 'default'")
    noteworthy = focus.loc[focus.annual_two_sided_turnover.notna()].nlargest(3, 'sharpe').case.to_list()
    relevant = [s for s in scenarios if s.name in set(showcase) | set(noteworthy)]
    sensitivities = []
    stricter = PoolReview(quotes, study, size_lag=5)
    for key, review, rho, cap, delay in (('lag5', stricter, .70, .15, 0), ('corr60_cap10', pool, .60, .10, 0),
                                        ('corr80_cap20', pool, .80, .20, 0), ('next_plus_one', pool, .70, .15, 1)):
        ledgers = {s.name: simulate(review.prices, review.targets(s, after='2025-01-01', correlation_limit=rho, cap=cap),
                                    START, cost_bps=0., extra_delay=delay) for s in relevant}
        sensitivities.append(statistics_rows(ledgers, periods=PHASES, costs=(20.,)).assign(stress=key))
    pd.concat(sensitivities).to_csv(OUT/'pool_stress.csv', index=False, encoding='utf-8-sig')
    return pool, actual, coverage


def validate(quotes, study, risk, pool, candidates):
    base = risk['default']
    official = run_backtest(study.data.prices, base.target, pd.Timestamp(START).date(), study.index[-1].date(),
                            fee_bps=0., slippage_bps=20.)
    np.testing.assert_allclose(official.equity.daily_return, returns(base.book, 20.), atol=1e-10, rtol=0.)
    controls = [run.target for run in risk.values()]
    controls += list(candidates.values())
    for target in controls:
        reference = base.target.reindex(columns=target.columns, fill_value=0.)
        pd.testing.assert_frame_equal(target.loc[:'2021-12-31'], reference.loc[:'2021-12-31'], atol=1e-10, rtol=0.)
    for run in risk.values():
        early = run.book.dates < SWITCH
        np.testing.assert_allclose(run.book.weights[early], base.book.weights[early], atol=1e-10, rtol=0.)
        if not run.trades.execution_date.gt(run.trades.signal_date).all():
            raise AssertionError('Execution cannot precede the signal close')
    deepest = ExitRule('profit_giveback', .5, activation_gain=.05, minimum_pullback=.02)
    np.testing.assert_allclose(deepest.trigger_ratio(np.array([103., 103., 105.]), np.array([100., 100., 100.]),
                                                     np.array([106., 104., 106.]), np.ones(3)), [1., np.nan, np.nan])
    spec = Expansion('159611_guarded', ('159611',), True)
    ref = pool.targets(spec, reference=True)
    pd.testing.assert_frame_equal(candidates[spec.name], ref, atol=1e-10, rtol=0.)
    cutoff = pd.Timestamp('2024-12-27')
    past = {name: frame.loc[:cutoff] for name, frame in quotes.items()}
    older = RiskStudy(data_for_risk(past, list(PORTFOLIO_ETF_NAMES)))
    old_pool = PoolReview(past, older)
    pd.testing.assert_frame_equal(candidates[spec.name].loc[:cutoff], old_pool.targets(spec), atol=1e-10, rtol=0.)
    time = GIVEBACK[-1]
    original = risk[time.name]
    truncated = risk_run(older, time, SWITCH)
    data = study.data
    changed = data.prices.copy()
    changed.loc[changed.index > cutoff] *= np.linspace(.55, 1.6, len(changed.columns))
    changed_study = RiskStudy(Data(changed, data.lots, data.amount, data.adjustment))
    edited = risk_run(changed_study, time, SWITCH)
    for replay in (truncated, edited):
        np.testing.assert_allclose(original.book.weights[original.book.dates <= cutoff],
                                   replay.book.weights[replay.book.dates <= cutoff], atol=1e-10, rtol=0.)
    return {'production_pnl': True, 'common_inherited_positions': True, 'execution_timing': True,
            'exit_threshold_and_future_prices': True, 'candidate_production_parity_and_prefix': True}


def chart(comparison, weekly):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.dates import DateFormatter, WeekdayLocator, MO
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'DejaVu Sans'], 'axes.unicode_minus': False})
    fig, (prices, target) = plt.subplots(2, 1, figsize=(10.8, 6.9), layout='constrained',
                                         gridspec_kw={'height_ratios': (1.6, 1.)})
    color = {BANK:'#254578', CONSUMER:'#bd652d', SAME_BANK_INDEX:'#678cbb', '510300':'#626773', BOND:'#18877b'}
    names = {BANK:'银行ETF华宝', SAME_BANK_INDEX:'同指数银行ETF汇添富', CONSUMER:'主要消费ETF',
             '510300':'沪深300ETF', BOND:'十年国债ETF'}
    for symbol in names:
        marks = comparison[symbol]/comparison[symbol].iloc[0] - 1
        prices.plot(marks.index, marks, color=color[symbol], label=names[symbol],
                    linestyle='--' if symbol == SAME_BANK_INDEX else '-', linewidth=1.8)
    prices.set_ylabel('11 月 26 日以来的累计收益')
    prices.legend(loc='upper left', frameon=False, ncol=2)
    for symbol in (BANK, CONSUMER):
        series = weekly.loc[weekly.symbol.eq(symbol), ['execution_date', 'target_weight']].dropna()
        target.step(series.execution_date, series.target_weight, where='post', color=color[symbol],
                    label=names[symbol], linewidth=2.)
    target.set_ylabel('策略周度目标权重')
    target.set_ylim(.11, .20)
    target.legend(loc='upper right', frameon=False, ncol=2)
    for axis in (prices, target):
        axis.yaxis.set_major_formatter(PercentFormatter(1.))
        axis.xaxis.set_major_locator(WeekdayLocator(byweekday=MO))
        axis.xaxis.set_major_formatter(DateFormatter('%m-%d'))
        axis.grid(alpha=.25)
        for spine in ('top', 'right'):
            axis.spines[spine].set_visible(False)
    fig.suptitle('银行回吐与消费走强发生在同一阶段', fontsize=16, fontweight='bold')
    fig.supxlabel('截至 2026 年 12 月 14 日收盘 · 按当时生效规则回放周度目标', fontsize=10)
    fig.savefig(OUT/'bank_consumer_review.png', dpi=165)
    plt.close(fig)


def execute():
    initial = {key: value for key, value in protected().items() if not key.startswith('output/')}
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT/'experiment_plan.json', describe_plan())
    quotes = read_quotes([*PORTFOLIO_ETF_NAMES, *POOL, SAME_BANK_INDEX])
    study = RiskStudy(data_for_risk(quotes, list(PORTFOLIO_ETF_NAMES)))
    adopted, weekly, comparison = market_review(study, quotes)
    chart(comparison, weekly)
    print('Holding-cycle replay and recent market comparison complete.', flush=True)
    risk = risk_research(study, adopted)
    print('Profit giveback and trend-decay tests complete.', flush=True)
    pool, candidates, _ = expansion_research(quotes, study)
    write_json(OUT/'checks.json', validate(quotes, study, risk, pool, candidates))
    if initial != {key: value for key, value in protected().items() if not key.startswith('output/')}:
        raise AssertionError('Trading strategy files changed during the review')
    print(f'Research completed and verified in {OUT}', flush=True)


if __name__ == '__main__':
    execute()
