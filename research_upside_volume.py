"""Test whether expanding volume on an up move adds tradable momentum to CL120."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from etf_rotation.backtest import run_backtest
from etf_rotation.etf_factors import relative_activity, upside_volume_momentum
from etf_rotation.extended_factors import short_move_z
from etf_rotation.factors import FactorSpec, compute_factor
from research_cl120_pool_expansion import A_BASE, protected
from research_joint_data import write_json
from research_pool_expansion import paired_bootstrap
from research_volume_cl120 import (COSTS, END, PERIODS, RISK, START, SWITCH, Case, Data, Study, load_data, returns,
                                   statistics_rows)

OUT = Path(__file__).resolve().parent / 'output/upside_volume_20261127'
NAMES = {'daily': '单日放量上涨', 'five': '五日放量上涨', 'cluster': '五日累积放量上涨',
         'a_share': '境内股票五日放量上涨', 'threshold': '五日放量超过1.5倍'}
HORIZONS = {'next_close': (0, 1), 'after_entry_1': (1, 2), 'after_entry_5': (1, 6), 'after_entry_20': (1, 21)}
PRIMARY_TRIGGER = 1.5
VOLUME_BAND = (.8, 1.2)
DEFAULT = Case('default')
CASES = [DEFAULT] + [Case(name, 1 if name in ('daily', 'cluster') else 5, weight)
                     for name in NAMES for weight in (.25, .50)]
FIXED_COMPARISON = Case('five', 5, .50)


def plan() -> dict:
    return {
        'cutoff': END, 'universe': RISK, 'periods': PERIODS, 'cases': [c.key for c in CASES],
        'event': 'Positive 1 or 5-session move. High activity >=1.5 of past normal; control 0.8 to 1.2.',
        'matching': ('Daily: same ETF, calendar year, own and market 40-session trend states, and move-size bin. '
                     'Eligible weekly: same ETF, research phase, market trend state, and wider move-size bin. '
                     'Same-signal-day comparison across eligible ETFs as a complementary control. '
                     'Stratum comparisons weighted by the number of high-activity events with controls.'),
        'labels': HORIZONS, 'primary': 'after_entry_5; 20 bp per side for event outcomes and weekly decision performance',
        'slippage_cost_bps_per_side': COSTS,
        'selection': ('Rank by training net decision win rate among alternatives changing at least 12 weekly targets, '
                      'then Sharpe. Require at least +1 pp win rate, no CAGR decline, Sharpe no more than 0.02 lower '
                      'and max drawdown no more than 0.5 pp worse. Hold the chosen rule fixed from 2022.'),
        'validation': ('Common portfolio and buffer through 2021. Compare also to price-only factor of equal training '
                       'amplitude. Stress amount vs lots, +1 execution day and 35 bp. Use only labels completed in each phase.'),
    }


def cleaned_lots(data: Data) -> pd.DataFrame:
    jumps = np.log(data.adjustment).diff().abs().gt(np.log(1.10))
    return data.lots.mask(jumps)


def inputs(core, activity) -> dict:
    daily = upside_volume_momentum(core, activity)
    five = upside_volume_momentum(core, activity, 5)
    domestic = five.copy()
    domestic.loc[:, domestic.columns.difference(A_BASE)] = 0.
    return {('daily', 1): daily, ('five', 5): five, ('cluster', 1): daily.rolling(5, min_periods=5).mean(),
            ('a_share', 5): domestic, ('threshold', 5): upside_volume_momentum(core, activity, 5, threshold_only=True)}


def event_panel(study: Study, activity: pd.DataFrame, window: int) -> pd.DataFrame:
    core = study.core
    ratio = relative_activity(activity, window)
    move = short_move_z(core, window)
    trend = compute_factor(core, FactorSpec('trend', 40)).gt(0)
    indexes = trend.index.to_series()
    weekly = indexes.isin(study.baseline.signals.index)
    phase = np.select([indexes.lt(SWITCH), indexes.lt('2025-01-01')], ['train', 'validation'], default='late')
    outcomes = {key: core.shift(-end) / core.shift(-begin) - 1 for key, (begin, end) in HORIZONS.items()}
    frames = []
    for symbol in RISK:
        frame = pd.DataFrame({'date': core.index, 'year': core.index.year, 'phase': phase, 'symbol': symbol,
                              'activity_ratio': ratio[symbol], 'price_move': move[symbol], 'own_uptrend': trend[symbol],
                              'market_uptrend': trend['510300'], 'weekly_eligible': weekly & study.eligible[symbol]},
                             index=core.index)
        for key, (_, end) in HORIZONS.items():
            frame[key] = outcomes[key][symbol]
            frame[key + '_market'] = outcomes[key]['510300']
            frame[key + '_end'] = indexes.shift(-end)
        frames.append(frame.loc[START:].query('price_move > 0 and activity_ratio.notna()'))
    return pd.concat(frames, ignore_index=True)


def estimates(group, high, values, weights, n_groups):
    membership = group + high.astype(int) * n_groups
    counts = np.bincount(membership, weights=weights, minlength=2*n_groups).reshape(2, n_groups)
    common = (counts > 0).all(axis=0)
    h = counts[1, common]
    if not h.size:
        return np.full((2, values.shape[1]), np.nan)
    means = []
    for column in values.T:
        totals = np.bincount(membership, weights=weights*column, minlength=2*n_groups).reshape(2, n_groups)
        means.append((totals[:, common] / counts[:, common]) @ (h / h.sum()))
    return np.column_stack(means)


def match_events(panel, calendar, scope, horizon, period, *, trigger=PRIMARY_TRIGGER, reps=0, block=20) -> dict:
    start, end = PERIODS[period]
    dates = calendar[(calendar >= start) & (calendar <= end)]
    mask = panel.date.ge(start) & panel[horizon + '_end'].le(end) & panel[horizon].notna()
    if scope in ('weekly', 'same_signal_day'):
        mask &= panel.weekly_eligible
    frame = panel.loc[mask].copy()
    frame['high'] = frame.activity_ratio.ge(trigger)
    frame = frame.loc[frame.high | frame.activity_ratio.between(*VOLUME_BAND)].copy()
    if scope in ('weekly', 'same_signal_day'):
        frame['move_bin'] = pd.cut(frame.price_move, [0, .5, 1., 1.6, 2.5, np.inf], labels=False)
        keys = ['date', 'move_bin'] if scope == 'same_signal_day' else ['symbol', 'phase', 'market_uptrend', 'move_bin']
        minimum = 1
    else:
        frame['move_bin'] = pd.cut(frame.price_move, [0, .4, .8, 1.2, 1.7, 2.4, 3.5, np.inf], labels=False)
        keys = ['symbol', 'year', 'own_uptrend', 'market_uptrend', 'move_bin']
        minimum = 2
    counts = frame.groupby(keys + ['high'])[horizon].transform('size')
    frame = frame.loc[counts.ge(minimum)].copy()
    frame['group'] = frame.groupby(keys).ngroup()
    common = frame.groupby('group').high.transform('nunique').eq(2)
    frame = frame.loc[common].copy()
    if frame.empty:
        return {'matched_high': 0, 'matched_normal': 0}
    group = pd.factorize(frame.group)[0]
    high = frame.high.to_numpy(dtype=bool)
    gross = frame[horizon].to_numpy(float)
    net = gross if horizon == 'next_close' else (1 + gross) * (.998**2) - 1
    values = np.column_stack([net > 0, net, net > frame[horizon + '_market'], frame.price_move])
    unit = np.ones(len(frame))
    means = estimates(group, high, values, unit, n_groups=int(group.max()) + 1)
    fields = ('win_rate', 'average_return', 'market_win_rate', 'price_move_z')
    result = {'matched_high': int(high.sum()), 'matched_normal': int((~high).sum()), 'strata': int(group.max()+1)}
    for j, field in enumerate(fields):
        result |= {f'normal_{field}': float(means[0, j]), f'high_{field}': float(means[1, j]),
                   f'delta_{field}': float(means[1, j] - means[0, j])}
    if reps:
        rng = np.random.default_rng(20261127)
        day_number = dates.get_indexer(frame.date)
        draws = []
        for _ in range(reps):
            starts = rng.integers(0, len(dates), size=int(np.ceil(len(dates)/block)))
            sampled = ((starts[:, None] + np.arange(block)) % len(dates)).ravel()[:len(dates)]
            weights = np.bincount(sampled, minlength=len(dates))[day_number]
            sample = estimates(group, high, values[:, :2], weights, int(group.max())+1)
            draws.append(sample[1] - sample[0])
        for j, field in enumerate(fields[:2]):
            lower, upper = np.nanquantile(np.asarray(draws)[:, j], [.025, .975])
            result |= {f'{field}_low': float(lower), f'{field}_high': float(upper)}
    return result


def event_results(study: Study) -> None:
    calendar = study.core.index
    amount = study.data.amount[study.core.columns]
    rows = []
    for window in (1, 5):
        panel = event_panel(study, amount, window)
        for scope in ('daily', 'weekly', 'same_signal_day'):
            for horizon in HORIZONS:
                for period in PERIODS:
                    reps = 1000 if horizon == 'after_entry_5' and period in ('full', 'since2022') else 0
                    rows.append({'scope': scope, 'window': window, 'horizon': horizon, 'period': period,
                                 **match_events(panel, calendar, scope, horizon, period, reps=reps)})
    pd.DataFrame(rows).to_csv(OUT / 'matched_events.csv', index=False, encoding='utf-8-sig')
    rows = []
    for field, activity in [('amount', amount), ('lots', cleaned_lots(study.data)[study.core.columns])]:
        for window in (1, 5):
            panel = event_panel(study, activity, window)
            for trigger in (1.25, 1.5, 2.):
                for scope in ('daily', 'weekly'):
                    rows.append({'measure': field, 'scope': scope, 'window': window, 'trigger': trigger,
                                 **match_events(panel, calendar, scope, 'after_entry_5', 'since2022', trigger=trigger)})
    pd.DataFrame(rows).to_csv(OUT / 'event_sensitivity.csv', index=False, encoding='utf-8-sig')


def execution_points(target, prices, dates, delay=0) -> pd.DataFrame:
    index = prices.index
    execution = index.searchsorted(target.index, side='right') + delay
    available = execution < len(index)
    actual = index[execution[available]]
    comparable = pd.DataFrame({'signal': target.index[available][:-1],
                               'execution': actual[:-1], 'next_execution': actual[1:]})
    return comparable.loc[comparable.execution.gt(dates[0])].reset_index(drop=True)


def decision_events(study: Study, target, ledger, base_target, base, cost, *, delay=0) -> pd.DataFrame:
    price = study.data.prices.ffill(limit=3)
    points = execution_points(target, price, ledger.dates, delay)
    idx = ledger.dates.get_indexer(points.execution)
    e = points.execution.to_list()
    past = ledger.dates[idx-1]
    move = price.loc[e].to_numpy() / price.loc[past].to_numpy()
    growth = price.loc[points.next_execution].to_numpy() / price.loc[e].to_numpy()-1
    prior = ledger.weights[idx-1]
    prior_default = base.weights[idx-1]
    held = ledger.weights[idx]
    default = base.weights[idx]
    exposed = ((prior + prior_default + held + default) > 0)
    if not np.isfinite(growth[exposed]).all() or not np.isfinite(move[(prior+prior_default)>0]).all():
        raise ValueError('Nonfinite growth on a held exposure in a decision comparison')
    growth = np.nan_to_num(growth, nan=0.)
    move = np.nan_to_num(move, nan=1.)
    before = prior * move / (1+ledger.gross[idx, None])
    default_before = prior_default * move / (1+base.gross[idx, None])
    missing = study.data.prices.loc[e].isna().to_numpy()
    to_trade = np.abs(target.loc[points.signal, price.columns].to_numpy() - before) > 1e-10
    default_to_trade = np.abs(base_target.loc[points.signal, price.columns].to_numpy() - default_before) > 1e-10
    common_to_trade = np.abs(held - default_before) > 1e-10
    comparable = ~np.any(missing & (to_trade | default_to_trade | common_to_trade), axis=1)
    keep = 1 + (before * growth).sum(axis=1)
    new = 1 + (held * growth).sum(axis=1)
    old_rule = 1 + (default * growth).sum(axis=1)
    cost_fraction = cost / 10_000
    actual_net = new * (1 - cost_fraction * ledger.turnover[idx])
    new_from_common = new * (1 - cost_fraction * np.abs(held-default_before).sum(axis=1))
    default_from_common = old_rule * (1 - cost_fraction * np.abs(default-default_before).sum(axis=1))
    entries = (held > 1e-8) & (before <= 1e-8)
    entries[:, ~price.columns.isin(RISK)] = False
    entry_net = (1 + growth) * (1 - cost_fraction)**2 - 1
    points['action_return'] = actual_net - keep
    points['target_return'] = actual_net - 1
    points['changed_vs_default'] = comparable & (np.abs(held-default).sum(axis=1) > 1e-8)
    points['different_risk_names'] = comparable & np.any((held[:, price.columns.isin(RISK)] > 1e-8) !=
                                                          (default[:, price.columns.isin(RISK)] > 1e-8), axis=1)
    points['valid_shared_counterfactual'] = comparable
    points['net_gain_vs_default'] = new_from_common-default_from_common
    points['traded'] = ledger.turnover[idx] > 1e-8
    points['entrants'] = entries.sum(axis=1)
    points['entrant_wins'] = (entries & (entry_net > 0)).sum(axis=1)
    return points


def trade_statistics(study, targets, ledgers, costs=COSTS, delay=0) -> tuple[pd.DataFrame, pd.DataFrame]:
    results, details = [], []
    for case, ledger in ledgers.items():
        for cost in costs:
            detail = decision_events(study, targets[case], ledger, targets['default'], ledgers['default'], cost, delay=delay)
            details.append(detail.assign(case=case, cost_bps=cost))
            for period, (start, end) in PERIODS.items():
                sub = detail.loc[detail.execution.ge(start) & detail.next_execution.le(end)]
                traded = sub.loc[sub.traded]
                changed = sub.loc[sub.changed_vs_default]
                entrants = int(sub.entrants.sum())
                results.append({'case': case, 'cost_bps': cost, 'period': period,
                                'rebalance_count': len(traded), 'net_rebalance_win': traded.action_return.gt(0).mean(),
                                'net_rebalance_mean': traded.action_return.mean(),
                                'entrant_count': entrants, 'entrant_win': sub.entrant_wins.sum()/entrants if entrants else np.nan,
                                'changed_count': len(changed), 'different_risk_names': int(sub.different_risk_names.sum()),
                                'changed_win': changed.net_gain_vs_default.gt(0).mean(),
                                'changed_mean_net': changed.net_gain_vs_default.mean(),
                                'changed_sum_net': changed.net_gain_vs_default.sum()})
    return statistics_rows(ledgers, costs=costs).merge(pd.DataFrame(results), on=['case', 'cost_bps', 'period']), pd.concat(details)


def pick(performance: pd.DataFrame) -> tuple[Case, Case]:
    training = performance.query("period == 'train' and cost_bps == 20").set_index('case')
    base = training.loc['default']
    candidates = training.drop(index='default').sort_values(['net_rebalance_win', 'sharpe'], ascending=False, kind='stable')
    sample = candidates.loc[candidates.changed_count.ge(12)]
    lead = (sample if len(sample) else candidates).index[0]
    admissible = sample.loc[sample.net_rebalance_win.ge(base.net_rebalance_win+.01) & sample.annual.ge(base.annual)
                            & sample.sharpe.ge(base.sharpe-.02) & sample.drawdown.ge(base.drawdown-.005)]
    case_by_key = {case.key: case for case in CASES}
    return case_by_key[lead], case_by_key[admissible.index[0]] if len(admissible) else DEFAULT


def matched_price_control(study, factors, case):
    key = case.family, case.window
    price = (short_move_z(study.core, case.window)/2).clip(0, 1)
    if case.family == 'cluster':
        price = price.rolling(5, min_periods=5).mean()
    if case.family == 'a_share':
        price.loc[:, price.columns.difference(A_BASE)] = 0.
    volume = factors[key]
    price = price.where(volume.notna())
    dates = study.baseline.signals.loc[START:'2021-12-31'].index
    eligible = study.eligible.loc[dates]
    activity_scale = volume.loc[dates, RISK].where(eligible).stack().mean()
    price_scale = price.loc[dates, RISK].where(eligible).stack().mean()
    if not np.isfinite(price_scale) or price_scale <= 0:
        raise ValueError('Cannot match price control on the training sample')
    return {key: price * (activity_scale / price_scale)}, float(activity_scale / price_scale)


def target_set(study, cases, factors, after=START):
    return {case.key: study.targets(case, after=after, alternate=factors) for case in cases}


def backtest(study, targets, delay=0):
    return {name: study.backtest(target, delay=delay) for name, target in targets.items()}


def validate(study, factors, targets, candidate):
    pd.testing.assert_frame_equal(targets['default'], study.baseline.signals, rtol=0., atol=1e-10)
    official = study.targets(candidate, after=SWITCH, alternate=factors, reference=True)
    pd.testing.assert_frame_equal(targets[candidate.key], official, rtol=0., atol=1e-10)
    cancelled = {}
    base_book = study.backtest(targets['default'])
    for name in ('default', candidate.key):
        target = targets[name]
        pd.testing.assert_frame_equal(target.loc[:'2021-12-31'], targets['default'].loc[:'2021-12-31'], rtol=0., atol=1e-10)
        exact = run_backtest(study.data.prices, target, pd.Timestamp(START).date(), END, fee_bps=0., slippage_bps=20.)
        numpy_result = study.backtest(target)
        np.testing.assert_allclose(exact.equity.daily_return, returns(numpy_result, 20.), rtol=0., atol=1e-10)
        if not exact.trades.execution_date.gt(exact.trades.signal_date).all():
            raise AssertionError('An execution precedes its signal')
        if exact.trades.signal_date.eq(study.data.prices.index[-1]).any():
            raise AssertionError('The final signal was counted before its next execution')
        cancelled[name] = int(exact.trades.status.eq('skipped_no_quote').sum())
        if cancelled[name] != numpy_result.skipped:
            raise AssertionError('Missing-quote outcomes differ from production')
        events = decision_events(study, target, numpy_result, targets['default'], base_book, 20.)
        begin = numpy_result.dates.get_indexer(events.execution)
        end = numpy_result.dates.get_indexer(events.next_execution)
        gross_path = np.log1p(numpy_result.gross).cumsum()
        expected = np.expm1(gross_path[end] - gross_path[begin] + np.log1p(-.002 * numpy_result.turnover[begin]))
        np.testing.assert_allclose(events.target_return, expected, rtol=0., atol=1e-10)
    cutoff = pd.Timestamp('2024-12-27')
    data = study.data
    truncated = Data(*(frame.loc[:cutoff] for frame in (data.prices, data.lots, data.amount, data.adjustment)))
    old = Study(truncated)
    before = inputs(old.core, truncated.amount[old.core.columns])
    changed_amount = data.amount.copy()
    changed_prices = study.core.copy()
    changed_amount.loc[changed_amount.index > cutoff] *= 7.
    changed_prices.loc[changed_prices.index > cutoff] *= np.linspace(.5, 2., changed_prices.shape[1])
    after = inputs(changed_prices, changed_amount[study.core.columns])
    for key, values in factors.items():
        pd.testing.assert_frame_equal(values.loc[:cutoff], before[key])
        pd.testing.assert_frame_equal(values.loc[:cutoff], after[key].loc[:cutoff])
    pd.testing.assert_frame_equal(targets[candidate.key].loc[:cutoff], old.targets(candidate, after=SWITCH, alternate=before),
                                  rtol=0., atol=1e-10)
    return {'production_target_and_pnl_match': True, 'shared_2021_holdings': True,
            'prefix_and_future_perturbation': True, 'decision_cycle_return_match': True,
            'cancelled_for_missing_quotes': cancelled}


def decision_intervals(details: pd.DataFrame) -> pd.DataFrame:
    source = details.loc[details.cost_bps.eq(20.)]
    base = source.loc[source.case.eq('default')].set_index('execution')
    rows = []
    for name, group in source.loc[source.case.ne('default')].groupby('case'):
        paired = group.set_index('execution').join(base[['action_return', 'traded']], rsuffix='_base')
        start, end = PERIODS['since2022']
        paired = paired.loc[start:].loc[lambda x: x.next_execution.le(end)]
        both = (paired.traded & paired.traded_base).to_numpy()
        both_delta = paired.action_return.gt(0).astype(int) - paired.action_return_base.gt(0).astype(int)
        changed = paired.changed_vs_default.to_numpy()
        case_won = paired.net_gain_vs_default.gt(0).to_numpy()
        values = np.column_stack([both_delta.where(both), np.where(changed, case_won, np.nan),
                                  paired.net_gain_vs_default.where(changed)])
        for block in (4, 8):
            rng = np.random.default_rng(20261127)
            starts = rng.integers(0, len(values), size=(2000, int(np.ceil(len(values)/block))))
            sample = ((starts[:, :, None] + np.arange(block)) % len(values)).reshape(2000, -1)[:, :len(values)]
            counts = np.isfinite(values[sample]).sum(axis=1)
            totals = np.nansum(values[sample], axis=1)
            means = np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)
            for column, label in enumerate(('paired_rebalance_win_delta', 'changed_weeks_win', 'changed_mean_return')):
                present = np.isfinite(values[:, column])
                if not present.any():
                    continue
                low, high = np.nanquantile(means[:, column], [.025, .975])
                rows.append({'case': name, 'metric': label, 'block_weeks': block, 'n': int(present.sum()),
                             'point': values[present, column].mean(), 'lower': low, 'upper': high})
    return pd.DataFrame(rows)


def plot_events(matched: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'DejaVu Sans'], 'axes.unicode_minus': False})
    sample = matched.query("scope == 'weekly' and period == 'since2022'")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout='constrained')
    names = ['成交前\n次日收盘', '执行后\n1 个交易日', '执行后\n5 个交易日', '执行后\n20 个交易日']
    x = np.arange(len(names))
    for ax, window in zip(axes, (1, 5)):
        rows = sample.query('window == @window').set_index('horizon').loc[list(HORIZONS)]
        ax.axvspan(-.48, .48, color='#eef3f9', zorder=0)
        for k, (field, label, color) in enumerate((('normal_win_rate', '正常量上涨', '#75839b'),
                                                  ('high_win_rate', '放量上涨', '#087e76'))):
            vals = rows[field].to_numpy()
            bars = ax.bar(x + (.17 if k else -.17), vals, .32, color=color, label=label, zorder=3)
            ax.bar_label(bars, labels=[f'{v:.1%}' for v in vals], padding=3, fontsize=8.8)
        ax.set_title('单日放量上涨' if window == 1 else '五日放量上涨', pad=9, fontweight='bold')
        ax.set_xticks(x, names)
        ax.set_ylim(0, .72)
        ax.yaxis.set_major_formatter(PercentFormatter(1.))
        ax.grid(axis='y', alpha=.24, zorder=0)
        ax.tick_params(length=0)
        for spine in ('top', 'right', 'left'):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel('后续正收益比例')
    axes[1].legend(loc='upper right', frameon=False, fontsize=9)
    fig.suptitle('放量上涨的延续发生在哪个阶段', fontsize=16, fontweight='bold')
    fig.supxlabel('2022 年至 2026-11-27 · CL120 合格 ETF · 执行后的正收益已计入买卖成本', fontsize=10)
    fig.savefig(OUT / 'event_winrates.png', dpi=170)
    plt.close(fig)


def execute() -> None:
    before = protected()
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'plan.json', plan())
    data = load_data()
    study = Study(data)
    factors = inputs(study.core, data.amount[study.core.columns])
    event_results(study)
    print('Matched up-move events and activity sensitivity saved.', flush=True)
    targets = target_set(study, CASES, factors)
    ledger = backtest(study, targets)
    performance, _ = trade_statistics(study, targets, ledger)
    performance.to_csv(OUT / 'all_variants.csv', index=False, encoding='utf-8-sig')
    lead, selected = pick(performance)
    cases = list(dict.fromkeys([DEFAULT, lead, selected, FIXED_COMPARISON]))
    live_like = target_set(study, cases, factors, SWITCH)
    control, scale = matched_price_control(study, factors, lead)
    live_like['price_only'] = study.targets(lead, after=SWITCH, alternate=control)
    prospect, details = trade_statistics(study, live_like, backtest(study, live_like))
    prospect.to_csv(OUT / 'prospective.csv', index=False, encoding='utf-8-sig')
    details.to_csv(OUT / 'decision_events.csv', index=False, encoding='utf-8-sig')
    decision_intervals(details).to_csv(OUT / 'decision_intervals.csv', index=False, encoding='utf-8-sig')
    plot_events(pd.read_csv(OUT / 'matched_events.csv'))
    print(f'Training leader {lead.key}; rules passing the training screen choose {selected.key}.', flush=True)
    checks = validate(study, factors, live_like, lead)
    write_json(OUT / 'checks.json', checks)
    activity_lots = inputs(study.core, cleaned_lots(data)[study.core.columns])
    stresses = []
    for name, stress_targets, delay in [('one_more_day', live_like, 1),
                                       ('trade_lots', target_set(study, cases, activity_lots, SWITCH), 0)]:
        stress, _ = trade_statistics(study, stress_targets, backtest(study, stress_targets, delay), costs=(20., 35.), delay=delay)
        stresses.append(stress.assign(stress=name))
    pd.concat(stresses).to_csv(OUT / 'execution_stress.csv', index=False, encoding='utf-8-sig')
    daily = pd.DataFrame({case: returns(book, 20.) for case, book in ledger.items()})
    tests = {label: paired_bootstrap(daily.loc[start:end].to_numpy()) for label, (start, end) in PERIODS.items()
             if label in ('full', 'since2022')}
    write_json(OUT / 'selection.json', {'training_lead': lead.key, 'training_choice': selected.key,
                                       'comparison': FIXED_COMPARISON.key, 'matched_price_amplitude': scale,
                                       'family_mean_test': tests})
    if protected() != before:
        raise AssertionError('Strategy files or live plan changed during the study')
    print(f'All results saved to {OUT}', flush=True)


if __name__ == '__main__':
    execute()
