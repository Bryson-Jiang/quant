"""Research trading activity on a fixed CL120 universe, without changing live rules."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from etf_rotation.backtest import run_backtest
from etf_rotation.config import ETF_NAMES, PORTFOLIO_ETF_NAMES
from etf_rotation.data import _normalize_history, _normalize_table, _windows, tushare_code
from etf_rotation.etf_factors import activity_weighted_return_spread, relative_amihud, volume_confirmation
from etf_rotation.extended_factors import ExtendedFactorSpec, abnormal_activity, compute_extended, short_move_z
from etf_rotation.factors import FactorSpec, compute_factor
from etf_rotation.mean_reversion import defensive_funding_targets
from etf_rotation.portfolio_strategy import portfolio_signals
from etf_rotation.risk_strategy import BOND, risk_controlled_signals, risk_score_components, weekly_signal_dates
from research_cl120_pool_expansion import BASE, Client, protected, state
from research_joint_data import read_csv, write_json
from research_overfitting_audit import CoreAudit, simulate, statistics
from research_pool_expansion import paired_bootstrap
from research_rsi import predictive_metrics

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'data/volume_cl120_20261127'
OUT = ROOT / 'output/volume_cl120_20261127'
END = date(2026, 11, 27)
WARMUP = date(2010, 1, 1)
START = '2018-01-01'
SWITCH = '2022-01-01'
SAT = '512890'
RISK = [symbol for symbol in ETF_NAMES if symbol != BOND]
COSTS = (5., 20., 35.)
PERIODS = {
    'full': (START, str(END)),
    'since2022': (SWITCH, str(END)),
    'train': (START, '2021-12-31'),
    'validation': (SWITCH, '2024-12-31'),
    'late': ('2025-01-01', str(END)),
}
LABELS = {
    'default': 'CL120', 'activity': '放量加分', 'quiet': '缩量加分',
    'confirmation': '涨跌方向放量', 'reversal': '双向放量反转', 'impact': '相对低冲击', 'floor': '成交额门槛',
    'weighted_return': '涨跌幅度放量', 'breakout': '放量突破', 'pullback_high': '放量回踩',
    'pullback_low': '缩量回踩', 'no_ma': '删除MA反转', 'replace_ma': '量价替代MA反转',
}


@dataclass(frozen=True)
class Case:
    family: str
    window: int = 0
    strength: float = 0.

    @property
    def key(self) -> str:
        return self.family if not self.window else f'{self.family}_{self.window}_{self.strength:g}'


CASES = [Case('default')]
for family, windows in (('activity', (5, 20)), ('quiet', (5, 20)), ('confirmation', (10, 20)),
                        ('reversal', (5, 10)), ('impact', (20, 60)), ('weighted_return', (10, 20)),
                        ('breakout', (20, 40)), ('pullback_high', (5, 10)), ('pullback_low', (5, 10))):
    CASES.extend(Case(family, window, strength) for window in windows for strength in (.25, .50))
CASES.extend(Case('floor', 20, amount) for amount in (5., 10., 20.))
CASES.extend([Case('no_ma'), Case('replace_ma', 20, .50)])


def experiment_plan() -> dict:
    return {
        'start': START, 'cutoff': END, 'universe': list(PORTFOLIO_ETF_NAMES), 'cases': [asdict(c) for c in CASES],
        'periods': PERIODS, 'cost_bps_per_side': COSTS, 'base_config': asdict(BASE),
        'timing': 'Friday or last exchange session of the week, after close. Execute at next trading close.',
        'frozen_selection': ('Choose highest 20bp training Sharpe if annual return is higher, Sharpe increases by .03, '
                             'and drawdown deteriorates at most .005. Use baseline otherwise. '
                             'Switch prospectively beginning 2022 with a shared portfolio and rank buffer.'),
        'diagnostics': ('5/20 trading day forward returns measured from execution close. '
                        'Within-date demeaning, rolling annual regression on completed labels only.'),
        'fixed_stress': ['20/35bp', 'one extra trading day', 'lots versus RMB amount', 'one-day volume lag',
                         'omit individually bank, gold or Nasdaq', 'top-three active weekly gains removed',
                         'paired max-test blocks of 20/60/120 trading days'],
        'expansion': ('User asked to pursue price-volume interactions after the first grid. Added magnitude '
                      'confirmation, breakouts, both types of pullback and an MA substitution/control.'),
        'matched_controls': ('After the grid, compare 10-day reversal and 20-day breakout to price-only '
                             'versions with equal average absolute training signal. These do not enter selection.'),
    }


def daily_fields(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    dates = pd.to_datetime(frame.trade_date.astype(str), format='%Y%m%d', errors='raise')
    daily = frame[['close', 'vol', 'amount']].astype(float).set_axis(pd.DatetimeIndex(dates, name='date'))
    if (daily.empty or daily.index.has_duplicates or not np.isfinite(daily.to_numpy()).all()
            or daily.close.le(0).any() or daily[['vol', 'amount']].lt(0).any().any()):
        raise ValueError(f'{symbol}: invalid or empty daily observations')
    return daily.sort_index()


def fetch_history(client: Client, method: str, symbol: str, start: date, fields: str) -> pd.DataFrame:
    parts = []
    for left, right in _windows(start, END):
        params = {'ts_code': tushare_code(symbol), 'start_date': left.strftime('%Y%m%d'),
                  'end_date': right.strftime('%Y%m%d')}
        parts.append(client.query(method, params, fields))
    return pd.concat(parts, ignore_index=True)


def check_overlap(old, recent, symbol, fields) -> None:
    common = old.index.intersection(recent.index)
    if len(common) < 3:
        raise ValueError(f'{symbol}: insufficient overlap for {fields}')
    np.testing.assert_allclose(old.loc[common, fields], recent.loc[common, fields], rtol=1e-9, atol=1e-9,
                               err_msg=f'{symbol}: prior Tushare snapshot differs in {fields}')


def download() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    client = Client()
    for symbol in PORTFOLIO_ETF_NAMES:
        destination = CACHE / f'quotes_{symbol}.csv'
        if destination.exists():
            continue
        previous_daily = ROOT / 'data/factor_extensions_20261109' / f'daily_{symbol}.csv'
        previous_quotes = ROOT / 'data/joint_cl120_20261122' / f'quotes_{symbol}.csv'
        old = daily_fields(read_csv(previous_daily), symbol) if previous_daily.exists() else None
        daily_start = old.index[-1].date() - timedelta(days=12) if old is not None else WARMUP
        fresh = daily_fields(fetch_history(client, 'fund_daily', symbol, daily_start,
                                           'ts_code,trade_date,close,vol,amount'), symbol)
        if old is not None:
            check_overlap(old, fresh, symbol, ['close', 'vol', 'amount'])
            fresh = pd.concat([old, fresh.loc[fresh.index > old.index[-1]]])
        old_quotes = _normalize_history(read_csv(previous_quotes), symbol) if previous_quotes.exists() else None
        if old_quotes is not None:
            check_overlap(old_quotes.rename(columns={'close': 'adjusted_close', 'raw_close': 'close'}),
                          fresh, symbol, ['close'])
        adj_start = old_quotes.index[-1].date() - timedelta(days=12) if old_quotes is not None else WARMUP
        factors = fetch_history(client, 'fund_adj', symbol, adj_start, 'ts_code,trade_date,adj_factor')
        adj = _normalize_table(factors, 'adj_factor', symbol)
        if old_quotes is not None:
            check_overlap(old_quotes, adj.to_frame(), symbol, ['adj_factor'])
            adj = pd.concat([old_quotes.adj_factor, adj.loc[adj.index > old_quotes.index[-1]]])
        adjustment = adj.reindex(fresh.index)
        if adjustment.isna().any() or fresh.index[-1].date() != END:
            raise ValueError(f'{symbol}: missing same-day adjustment values or data at cutoff')
        local = ROOT / 'data/cache' / f'tushare_{symbol}_hfq.csv'
        frame = pd.DataFrame({'raw_close': fresh.close, 'adj_factor': adjustment,
                              'close': fresh.close * adjustment, 'amount_yuan': fresh.amount * 1000,
                              'volume_lots': fresh.vol})
        if local.exists():
            check_overlap(_normalize_history(read_csv(local), symbol), frame, symbol, ['raw_close', 'adj_factor'])
        frame.to_csv(destination, encoding='utf-8-sig')
        print(f'{symbol}: {len(frame)} daily observations through {END}', flush=True)


@dataclass
class Data:
    prices: pd.DataFrame
    lots: pd.DataFrame
    amount: pd.DataFrame
    adjustment: pd.DataFrame


def load_data() -> Data:
    frames = {}
    for symbol in PORTFOLIO_ETF_NAMES:
        frame = read_csv(CACHE / f'quotes_{symbol}.csv')
        quote = _normalize_history(frame, symbol)
        variables = frame[['amount_yuan', 'volume_lots']].astype(float).set_axis(pd.to_datetime(frame.date))
        if not np.isfinite(variables.to_numpy()).all() or variables.lt(0).any().any():
            raise ValueError(f'{symbol}: invalid trading activity')
        frames[symbol] = quote.join(variables).loc[:str(END)]
        if frames[symbol].index[-1].date() != END:
            raise ValueError(f'{symbol}: snapshot does not reach {END}')
    calendar = frames['510300'].index
    prices, lots, amount, adjustment = [pd.DataFrame({s: f[field] for s, f in frames.items()}, index=calendar)
                                       for field in ('close', 'volume_lots', 'amount_yuan', 'adj_factor')]
    return Data(prices, lots, amount, adjustment)


def liquidity(data: Data) -> pd.DataFrame:
    return data.amount.where(data.amount.gt(0)).rolling(20, min_periods=18).median()


def features(data: Data, *, substitute: bool = False) -> dict[tuple[str, int], pd.DataFrame]:
    prices = data.prices[list(ETF_NAMES)]
    amount = data.amount[list(ETF_NAMES)].where(data.amount[list(ETF_NAMES)].gt(0))
    lots = data.lots[list(ETF_NAMES)].where(data.lots[list(ETF_NAMES)].gt(0))
    adjustment_jump = np.log(data.adjustment[list(ETF_NAMES)]).diff().abs().gt(np.log(1.10))
    # Possible unit-scale changes interrupt the trade-lot window from that day on.
    lots = lots.mask(adjustment_jump)
    activity = amount if substitute else lots
    confirmation = lots if substitute else amount
    result = {}
    for window in (5, 20):
        result['activity', window] = abnormal_activity(activity, window, 60)
        result['quiet', window] = -result['activity', window]
    for window in (10, 20):
        result['confirmation', window] = (volume_confirmation(prices, confirmation, window) / .25).clip(-1, 1)
        result['weighted_return', window] = (activity_weighted_return_spread(prices, confirmation, window) / .5).clip(-1, 1)
    shock = result['activity', 5]
    for window in (5, 10):
        spec = ExtendedFactorSpec('volume_reversal', window=window, fast=5, slow=60)
        result['reversal', window] = compute_extended(prices, spec, activity)
        downward = (-short_move_z(prices, window) / 3).clip(0, 1)
        result['pullback_high', window] = downward * shock.clip(lower=0)
        result['pullback_low', window] = downward * (-shock).clip(lower=0)
    for window in (20, 40):
        prior_high = prices.shift(1).rolling(window, min_periods=window).max()
        result['breakout', window] = shock.clip(lower=0).where(prices.gt(prior_high), 0.).where(
            shock.notna() & prior_high.notna() & prices.notna())
    for window in (20, 60):
        result['impact', window] = relative_amihud(prices, amount, window)
    return result


class Study:
    def __init__(self, data: Data):
        self.data = data
        self.core = data.prices[list(ETF_NAMES)]
        self.rotation = state()
        self.baseline = portfolio_signals(self.core, data.prices[[SAT]], self.rotation, BASE,
                                          hypothetical_satellite_history=True, hypothetical_universe_history=True,
                                          hypothetical_ivol_history=True)
        self.allowed = self.baseline.ivol_filter.eligibility_mask
        m20 = compute_factor(self.core, FactorSpec('momentum', 20))
        m40 = compute_factor(self.core, FactorSpec('momentum', 40))
        vol = compute_factor(self.core, FactorSpec('volatility', 60))
        trend = compute_factor(self.core, FactorSpec('trend', 40))
        ma = compute_factor(self.core, FactorSpec('ma_zscore', 20))
        scores = risk_score_components(m20, m40, vol, BASE, ma)
        self.score = scores['score']
        self.ma_adjustment = scores['ma_adjustment']
        self.spread = scores['base_score'][RISK].std(axis=1, ddof=1).fillna(0.)
        self.eligible = (self.allowed & m40.gt(0) & trend.gt(0) & vol.gt(0))[RISK]
        self.engine = CoreAudit(self.core, self.rotation)
        self.utility = features(data)
        self.capacity = liquidity(data)[RISK]

    def targets(self, case: Case, *, after=START, lag=0, alternate=None, dropped=None,
                reference=False) -> pd.DataFrame:
        eligible = self.allowed.copy()
        overlay = pd.DataFrame(0., index=self.core.index, columns=self.core.columns)
        active = self.core.index >= after
        if dropped is not None:
            eligible[dropped] = False
        if case.family == 'floor':
            adequate = self.capacity.shift(lag).ge(case.strength * 1e6)
            eligible.loc[active, RISK] &= adequate.loc[active]
        elif case.family not in ('default', 'no_ma'):
            family = 'confirmation' if case.family == 'replace_ma' else case.family
            utility = (self.utility if alternate is None else alternate)[family, case.window]
            overlay.loc[active, RISK] = utility[RISK].shift(lag).fillna(0.).mul(
                case.strength * self.spread, axis=0).loc[active]
        if case.family in ('no_ma', 'replace_ma'):
            overlay.loc[active, RISK] -= self.ma_adjustment.loc[active, RISK]
        if reference:
            core = risk_controlled_signals(self.core, BASE, score_overlay=overlay, eligibility_mask=eligible,
                                           **self.rotation.signal_kwargs(self.core))
        else:
            core = self.engine.signals(BASE, score_override=self.score + overlay, eligibility_mask=eligible)
        policy = self.rotation.dividend_policy
        return defensive_funding_targets(self.baseline.prices, core, self.baseline.satellite_states,
                                         SAT, policy.max_weight)

    def backtest(self, target, *, delay=0):
        return simulate(self.data.prices, target, pd.Timestamp(START), cost_bps=0., extra_delay=delay)


def returns(ledger, cost: float) -> pd.Series:
    return pd.Series((1 + ledger.gross) * (1 - ledger.turnover * cost / 10_000) - 1, index=ledger.dates)


def statistics_rows(ledgers: dict, periods=PERIODS, costs=COSTS) -> pd.DataFrame:
    rows = []
    for name, ledger in ledgers.items():
        for cost in costs:
            daily = returns(ledger, cost)
            turnover = pd.Series(ledger.turnover, index=daily.index)
            for period, (left, right) in periods.items():
                rows.append({'case': name, 'period': period, 'cost_bps': cost,
                             **statistics(daily.loc[left:right]),
                             'annual_two_sided_turnover': turnover.loc[left:right].mean() * 252})
    return pd.DataFrame(rows)


def choose(performance: pd.DataFrame) -> tuple[Case, Case]:
    training = performance.query("period == 'train' and cost_bps == 20").set_index('case')
    base = training.loc['default']
    training = training.drop(index=['default', 'no_ma']).sort_values('sharpe', ascending=False, kind='stable')
    qualified = training.loc[training.sharpe.ge(base.sharpe + .03) & training.annual.gt(base.annual)
                             & training.drawdown.ge(base.drawdown - .005)]
    qualified_key = qualified.index[0] if len(qualified) else 'default'
    by_key = {case.key: case for case in CASES}
    return by_key[training.index[0]], by_key[qualified_key]


def diagnostics(study: Study) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries, weekly = [], []
    dates = study.baseline.signals.index[study.baseline.signals.index >= START]
    for horizon in (5, 20):
        future = study.core[RISK].shift(-horizon-1) / study.core[RISK].shift(-1) - 1
        for (family, window), feature in study.utility.items():
            if family == 'quiet':
                continue  # The negative of the same variable supplies identical explanatory information.
            ic_rows, samples = [], []
            for day in dates:
                y, x, base = future.loc[day], feature.loc[day, RISK], study.score.loc[day, RISK]
                valid = study.eligible.loc[day] & x.notna() & y.notna() & base.notna()
                if valid.sum() < 4 or x[valid].nunique() < 2 or y[valid].nunique() < 2:
                    continue
                y, x, base = y[valid], x[valid], base[valid]
                mixed = base + .25 * study.spread.at[day] * x
                row = {'factor': family, 'window': window, 'horizon': horizon, 'date': day,
                       'assets': len(y), 'rank_ic': x.rank().corr(y.rank()),
                       'base_rank_ic': base.rank().corr(y.rank()), 'mixed_rank_ic': mixed.rank().corr(y.rank()),
                       'rank_correlation_with_price_score': x.rank().corr(base.rank())}
                ic_rows.append(row)
                ending = study.core.index[study.core.index.get_loc(day) + horizon + 1]
                samples.append(pd.DataFrame({'date': day, 'label_end': ending, 'base': base - base.mean(),
                                             'x': x - x.mean(), 'y': y - y.mean()}))
            if ic_rows:
                frame = pd.DataFrame(ic_rows)
                weekly.extend(ic_rows)
                summaries.append({'factor': family, 'window': window, 'horizon': horizon, 'weeks': len(frame),
                                  **frame.iloc[:, 5:].mean().to_dict(),
                                  **predictive_metrics(pd.concat(samples, ignore_index=True))})
    return pd.DataFrame(summaries), pd.DataFrame(weekly)


def validate(study: Study, candidate: Case, effective: pd.DataFrame) -> dict:
    default = study.targets(CASES[0])
    pd.testing.assert_frame_equal(default, study.baseline.signals, atol=1e-10, rtol=0.)
    reference = study.targets(candidate, after=SWITCH, reference=True)
    pd.testing.assert_frame_equal(effective, reference, atol=1e-10, rtol=0.)
    for target in (default, effective):
        exact = run_backtest(study.data.prices, target, date.fromisoformat(START), END, fee_bps=0., slippage_bps=20.)
        replay = returns(study.backtest(target), 20.)
        np.testing.assert_allclose(exact.equity.daily_return, replay, atol=1e-10, rtol=0.)
        if not exact.trades.execution_date.gt(exact.trades.signal_date).all():
            raise AssertionError('An execution precedes or equals its signal')
        if exact.trades.signal_date.eq(study.data.prices.index[-1]).any():
            raise AssertionError('The final signal was included without its next close')
    pd.testing.assert_frame_equal(effective.loc[:'2021-12-31'], default.loc[:'2021-12-31'], atol=1e-10, rtol=0.)

    cut = pd.Timestamp('2024-12-27')
    data = study.data
    truncated = Data(*(frame.loc[:cut] for frame in (data.prices, data.lots, data.amount, data.adjustment)))
    short = Study(truncated)
    tampered = Data(data.prices.copy(), data.lots.copy(), data.amount.copy(), data.adjustment)
    future = data.prices.index > cut
    tampered.prices.loc[future] = tampered.prices.loc[future] * np.linspace(.5, 2.5, len(data.prices.columns))
    tampered.lots.loc[future] *= 7
    tampered.amount.loc[future] *= .15
    perturbed = features(tampered)
    for name, frame in study.utility.items():
        pd.testing.assert_frame_equal(frame.loc[:cut], short.utility[name])
        pd.testing.assert_frame_equal(frame.loc[:cut], perturbed[name].loc[:cut])
    for case in (candidate, Case('floor', 20, 10.)):
        pd.testing.assert_frame_equal(study.targets(case, after=SWITCH).loc[:cut], short.targets(case, after=SWITCH),
                                      atol=1e-10, rtol=0.)
    pd.testing.assert_index_equal(weekly_signal_dates(truncated.prices.index), default.loc[:cut].index, check_names=False)
    return {'signals_match_production': True, 'daily_PnL_matches_production': True, 'shared_holdings_to_switch': True,
            'all_factors_prefix_and_future_perturbation': True, 'candidate_and_floor_targets_prefix': True,
            'last_signal_not_counted_before_next_close': True}


def diagnostics_stress(study: Study, chosen: Case, lead: Case) -> pd.DataFrame:
    rows = []
    alternate = features(study.data, substitute=True)
    for case in dict.fromkeys([chosen, lead, Case('floor', 20, 10.)]):
        comparisons = [('same_rules', {}), ('short_lag', {'lag': 1}),
                       ('swap_lots_and_amount', {'alternate': alternate}), ('extra_execution_day', {'delay': 1})]
        comparisons += [('omit_' + s, {'dropped': s}) for s in ('512800', '518880', '159941')]
        for label, spec in comparisons:
            delay = spec.get('delay', 0)
            spec = {key: value for key, value in spec.items() if key != 'delay'}
            base = study.backtest(study.targets(CASES[0], dropped=spec.get('dropped')), delay=delay)
            target = study.backtest(study.targets(case, after=SWITCH, **spec), delay=delay)
            record = statistics_rows({'default': base, case.key + '_candidate': target},
                                     {p: PERIODS[p] for p in ('since2022', 'late')}, (20., 35.))
            record.insert(0, 'variation', label)
            record.insert(0, 'tested_case', case.key)
            rows.append(record)
    return pd.concat(rows, ignore_index=True)


def price_only_controls(study: Study) -> pd.DataFrame:
    """Match scale using training data, then remove the time-varying volume multiplier."""
    short_reversal = (-short_move_z(study.core, 10) / 3).clip(-1, 1)
    prior_high = study.core.shift(1).rolling(20, min_periods=20).max()
    breakout = study.core.gt(prior_high).astype(float).where(prior_high.notna() & study.core.notna())
    dates = study.baseline.signals.loc[START:'2021-12-31'].index
    base = study.backtest(study.baseline.signals)
    rows = []
    for case, raw_price in ((Case('reversal', 10, .25), short_reversal), (Case('breakout', 20, .50), breakout)):
        key = case.family, case.window
        volume = study.utility[key]
        raw_price = raw_price.where(volume.notna())
        available = study.eligible.loc[dates]
        price_amplitude = raw_price.loc[dates, RISK].where(available).abs().stack().mean()
        overall_amplitude = volume.loc[dates, RISK].where(available).abs().stack().mean()
        if not np.isfinite(price_amplitude) or price_amplitude <= 0:
            raise ValueError(f'{case.key}: no training observations for the matched price-only control')
        multiplier = float(overall_amplitude / price_amplitude)
        portfolios = {'default': base, 'price_only': study.backtest(study.targets(
            case, after=SWITCH, alternate={key: raw_price * multiplier})),
            'price_volume': study.backtest(study.targets(case, after=SWITCH))}
        summary = statistics_rows(portfolios, {p: PERIODS[p] for p in ('since2022', 'validation', 'late')})
        summary.insert(0, 'matched_multiplier', multiplier)
        summary.insert(0, 'test_case', case.key)
        rows.append(summary)
    return pd.concat(rows, ignore_index=True)


def changed_weeks(target, base, calendar) -> pd.DataFrame:
    dates = target.index[(target.index >= SWITCH) & (target.index < calendar[-1])]
    diff = (target.loc[dates] - base.loc[dates]).abs().sum(axis=1)
    members = (target.loc[dates, RISK].gt(1e-8) != base.loc[dates, RISK].gt(1e-8)).any(axis=1)
    return pd.DataFrame({'signal_date': dates, 'execution_date': calendar[calendar.get_indexer(dates)+1],
                         'weight_distance': diff.to_numpy(), 'risk_membership_changed': members.to_numpy()})


def concentration(base, candidate, case) -> dict:
    incremental = np.log1p(returns(candidate, 20.)) - np.log1p(returns(base, 20.))
    period = incremental.loc[SWITCH:].groupby(lambda d: d.to_period('W-FRI')).sum()
    winners = period[period.gt(0)].nlargest(3)
    return {'case': case.key, 'active_return_multiple_minus_one': float(np.expm1(period.sum())),
            'without_top_three_active_weeks': float(np.expm1(period.sum()-winners.sum())),
            'largest_active_weeks': {str(week): float(v) for week, v in winners.items()}}


def coverage(data: Data) -> pd.DataFrame:
    raw = data.prices / data.adjustment
    ratio = data.amount / (100 * data.lots.where(data.lots.gt(0)) * raw)
    return pd.DataFrame({'first_quoted': data.prices.apply(pd.Series.first_valid_index),
                         'quoted_days': data.prices.count(),
                         'positive_amount_days': data.amount.gt(0).sum(), 'positive_lot_days': data.lots.gt(0).sum(),
                         'vwap_close_ratio_outside_0.5_to_2': ((ratio.gt(2) | ratio.lt(.5)) & ratio.notna()).sum(),
                         'adj_factor_jumps_over_10pct': np.log(data.adjustment).diff().abs().gt(np.log(1.10)).sum()})


def plot_family_comparison(performance: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    periods = ['train', 'validation', 'late']
    scores = performance.loc[performance.cost_bps.eq(20.)].pivot(index='case', columns='period', values='sharpe')
    scores = scores[periods].subtract(scores.loc['default', periods], axis=1).drop(index='default')
    family_of = {case.key: case.family for case in CASES}
    groups = [family for family in LABELS if family != 'default']
    table = scores.groupby(family_of).median().reindex(groups)
    data = table.to_numpy()
    limit = max(.10, np.abs(data).max())
    plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'DejaVu Sans'], 'axes.unicode_minus': False})
    fig, ax = plt.subplots(figsize=(8.5, 6.7), layout='constrained')
    heat = ax.imshow(data, cmap='RdBu', vmin=-limit, vmax=limit, aspect='auto')
    ax.set_xticks(range(3), ['训练\n2018–2021', '验证\n2022–2024', '后段\n2025–2026.11'])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(groups)), [LABELS[name] for name in groups])
    ax.tick_params(length=0, labelsize=10, pad=9)
    for i, j in np.ndindex(data.shape):
        value = data[i, j]
        ax.text(j, i, f'{value:+.3f}', ha='center', va='center', fontsize=10,
                color='white' if abs(value) > limit*.65 else '#202a37')
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(heat, ax=ax, label='夏普变化', shrink=.8, pad=.04, fraction=.06)
    fig.suptitle('量价规则相对 CL120 的分段夏普变化', fontsize=16, fontweight='bold')
    ax.set_xlabel('各组参数的中位数 · 单边 20 bp · 同一路径分段统计', labelpad=11)
    fig.savefig(OUT / 'family_sharpe.png', dpi=165)
    plt.close(fig)


def execute(data: Data) -> None:
    before = protected()
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'experiment_plan.json', experiment_plan())
    coverage(data).to_csv(OUT / 'data_coverage.csv', encoding='utf-8-sig')
    study = Study(data)
    targets = {case.key: study.targets(case) for case in CASES}
    ledgers = {name: study.backtest(target) for name, target in targets.items()}
    performance = statistics_rows(ledgers)
    performance.to_csv(OUT / 'performance.csv', index=False, encoding='utf-8-sig')
    lead, choice = choose(performance)
    fixed_cases = list(dict.fromkeys([choice, lead, Case('floor', 20, 10.)]))
    prospective = {case.key: study.targets(case, after=SWITCH) for case in fixed_cases}
    validation = {name: study.backtest(target) for name, target in prospective.items()}
    validation['default'] = ledgers['default']
    prospective_metrics = statistics_rows(validation)
    prospective_metrics.to_csv(OUT / 'prospective_performance.csv', index=False, encoding='utf-8-sig')
    print(f'Completed {len(CASES)} fixed variants. Training leader {lead.key}; locked choice {choice.key}.', flush=True)

    base_target = targets['default']
    events = []
    for name, target in {**targets, **{f'prospective_{k}': v for k, v in prospective.items()}}.items():
        frame = changed_weeks(target, base_target, data.prices.index)
        frame.insert(0, 'case', name)
        events.append(frame)
    pd.concat(events, ignore_index=True).to_csv(OUT / 'changes_by_week.csv', index=False, encoding='utf-8-sig')
    concentration_results = [concentration(ledgers['default'], validation[case.key], case) for case in fixed_cases]
    write_json(OUT / 'selection.json', {'training_leader': lead.key, 'selected_through_2021': choice.key,
                                       'weekly_concentration': concentration_results})
    daily = pd.DataFrame({name: returns(ledger, 20.) for name, ledger in ledgers.items()})
    daily.to_csv(OUT / 'daily_returns_20bp.csv', encoding='utf-8-sig')
    family = {period: paired_bootstrap(daily.loc[left:right].to_numpy()) for period, (left, right) in PERIODS.items()
              if period in ('full', 'since2022')}
    write_json(OUT / 'bootstrap.json', family)
    checks = validate(study, lead, prospective[lead.key])
    write_json(OUT / 'checks.json', checks)
    print('Baseline, lag, and timing checks passed; evaluating incremental prediction and stress.', flush=True)
    summary, weekly = diagnostics(study)
    summary.to_csv(OUT / 'factor_diagnostics.csv', index=False, encoding='utf-8-sig')
    weekly.to_csv(OUT / 'weekly_ic.csv', index=False, encoding='utf-8-sig')
    diagnostics_stress(study, choice, lead).to_csv(OUT / 'stress.csv', index=False, encoding='utf-8-sig')
    price_only_controls(study).to_csv(OUT / 'price_only_controls.csv', index=False, encoding='utf-8-sig')
    plot_family_comparison(performance)
    if protected() != before:
        raise AssertionError('Default strategy inputs or live plan changed while this study ran')
    print(f'Results saved to {OUT}', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='prepare the isolated snapshot')
    args = parser.parse_args()
    if args.download:
        download()
    else:
        execute(load_data())


if __name__ == '__main__':
    main()
