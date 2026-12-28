"""Reproduce the CL120 exposure and category-removal comparisons offline."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from etf_rotation.config import PORTFOLIO_ETF_NAMES
from etf_rotation.mean_reversion import defensive_funding_targets
from research_dec14_data import (
    DIVERSIFICATION_COMMODITY as COMMODITY,
    DIVERSIFICATION_COMMODITY_LISTED,
    download as download_dec14,
    download_diversification_commodity,
)
from research_dec14_review import (
    BANK, BASE, BOND, CACHE, CONSUMER, FRIDAY, POOL, START, SWITCH, Expansion,
    PoolReview, RiskStudy, data_for_risk, read_quotes, simulate,
)
from research_overfitting_audit import statistics

OUT = Path(__file__).resolve().parent / 'output' / 'cl120_diversification_20261214'
SCENARIOS = {
    'default': (), '159611': ('159611',), '159938': ('159938',),
    '159996': ('159996',), '159870': ('159870',),
    'utilities_health': ('159611', '159938'),
    '159981': (COMMODITY,), 'utilities_commodity': ('159611', COMMODITY),
    'utilities_health_commodity': ('159611', '159938', COMMODITY),
}
SECTORS = {
    'banks': [BANK], 'staples': [CONSUMER], 'dividend': ['512890'], 'brokers': ['512880'],
    'a_share_broad': ['510300', '159915'], 'technology': ['159995', '515070', '562500'],
    'new_energy_equities': ['159875', '159326'], 'defense_equities': ['512660'],
    'us_equities': ['159941'], 'japan_equities': ['513520'], 'hk_equities': ['513180'],
    'gold': ['518880'], 'metals_futures': ['159980'], 'soymeal_futures': ['159985'],
    'energy_chemical_futures': [COMMODITY], 'oil_equities': ['561360'], 'utilities': ['159611'],
    'health': ['159938'], 'materials': ['159870'], 'appliances': ['159996'],
    'infrastructure': ['516970', '159662'],
}
PERIODS = {
    'since_2022': slice(SWITCH, None),
    '2022_2024': slice(SWITCH, '2024-12-31'),
    'since_2025': slice('2025-01-01', None),
}


def forward_replication(daily, candidate, incumbents):
    """Test the next 63 sessions after each fit, with fixed regularization."""
    daily = daily.loc[SWITCH:].dropna(subset=[candidate])
    fitted_error = baseline_error = 0.
    observations = 0
    for first in range(252, len(daily), 63):
        history = daily.iloc[first-252:first]
        usable = history[incumbents].dropna(axis=1).columns
        x = history[usable]
        spread = x.std()
        usable = spread.index[spread.gt(1e-12)]
        future = daily.iloc[first:first+63].dropna(subset=list(usable))
        if not len(usable) or len(future) < 21:
            continue
        mean = x[usable].mean()
        train = (x[usable] - mean) / spread[usable]
        y = history[candidate] - history[candidate].mean()
        beta = np.linalg.solve(train.T @ train / len(train) + .10 * np.eye(len(usable)),
                               train.T @ y / len(train))
        reference = future[candidate] - history[candidate].mean()
        error = reference - ((future[usable] - mean) / spread[usable]) @ beta
        fitted_error += float(error @ error)
        baseline_error += float(reference @ reference)
        observations += len(future)
    return (1 - fitted_error / baseline_error if baseline_error else np.nan), observations


def dependence(review):
    daily = review.prices.pct_change(fill_method=None).loc[:str(FRIDAY)]
    peers = list(PORTFOLIO_ETF_NAMES)
    risk_peers = [s for s in peers if s != BOND]
    rows = []
    for symbol in review.listing:
        history = daily.loc[review.listing[symbol]:]
        r2, n = forward_replication(history, symbol, peers)
        size = review.size[symbol].loc[:str(FRIDAY)].dropna().iloc[-1]
        for period, dates in dict(near_252=history.index[-252:],
                                  **{key: history.loc[value].index for key, value in PERIODS.items()}).items():
            sample = history.loc[dates]
            self_returns = sample[symbol]
            if self_returns.count() < 100:
                continue
            normal = sample[risk_peers].corrwith(self_returns)
            weak_market = sample.loc[sample['510300'].lt(0)]
            weak = weak_market[risk_peers].corrwith(weak_market[symbol])
            rows.append(dict(symbol=symbol, period=period, days=int(self_returns.count()),
                             down_days=int(weak_market[symbol].count()),
                             closest=normal.idxmax(), correlation=normal.max(),
                             closest_down=weak.idxmax(), down_correlation=weak.max(),
                             bank=normal[BANK], staples=normal[CONSUMER],
                             oil_equity=normal['561360'], metals_futures=normal['159980'],
                             soymeal=normal['159985'], bond=sample[BOND].corr(self_returns),
                             market_daily_replication_r2=r2, replication_days=n, size_rmb=size,
                             turnover_rmb=review.liquidity.loc[str(FRIDAY), symbol]))
    return pd.DataFrame(rows)


def exclude(study, baseline, symbols):
    if not symbols:
        return baseline
    ivol = baseline.ivol_filter
    mask = ivol.eligibility_mask.copy()
    mask.loc[SWITCH:, list(symbols)] = False
    core = study.engine.signals(BASE, eligibility_mask=mask, score_override=study.score)
    policy = study.rotation.dividend_policy
    signals = defensive_funding_targets(baseline.prices, core, baseline.satellite_states,
                                        policy.symbol, policy.max_weight)
    pd.testing.assert_frame_equal(signals.loc[:'2021-12-31'], baseline.signals.loc[:'2021-12-31'],
                                  check_exact=False, atol=1e-10, rtol=0)
    assert not signals.loc[SWITCH:, list(symbols)].any().any()
    return replace(baseline, core_signals=core, signals=signals, ivol_filter=replace(ivol, eligibility_mask=mask))


def exposure(book, columns, candidates, mode, label):
    holdings = pd.DataFrame(book.weights, index=book.dates, columns=columns)
    groups = {group: holdings.reindex(columns=symbols, fill_value=0.).sum(axis=1)
              for group, symbols in SECTORS.items()}
    groups = pd.DataFrame(groups)
    risk = groups.sum(axis=1)
    np.testing.assert_allclose(risk, holdings.drop(columns=BOND).sum(axis=1), atol=1e-12)
    risk_shares = groups.div(risk.where(risk.gt(1e-10)), axis=0)
    concentration = risk_shares.pow(2).sum(axis=1, min_count=1)
    cohort_weight = holdings.reindex(columns=candidates, fill_value=0.).sum(axis=1)
    observations = []
    for period, window in PERIODS.items():
        ret = book.series().loc[window]
        bc = risk_shares.loc[window, ['banks', 'staples']].sum(axis=1, min_count=1)
        observations.append(dict(
            case=mode, removed=label, period=period, **statistics(ret),
            bank_staples_risk_share=bc.mean(), bank_staples_over_half_days=int(bc.gt(.5).sum()),
            avg_risk=risk.loc[window].mean(), avg_modes=(1 / concentration.loc[window]).mean(),
            avg_candidate_weight=cohort_weight.loc[window].mean(),
            candidate_days=int(cohort_weight.loc[window].gt(1e-10).sum()),
            **{f'held_{s}': int(holdings[s].loc[window].gt(1e-10).sum()) for s in candidates},
        ))
    return observations


def compare(review, scenarios):
    positions = []
    baseline = review.base
    for label, dropped in (('none', ()), ('bank', (BANK,)), ('staples', (CONSUMER,)),
                           ('both', (BANK, CONSUMER))):
        review.base = exclude(review.study, baseline, dropped)
        for mode, candidates in scenarios.items():
            spec = Expansion(mode, candidates, guarded=True)
            target = review.targets(spec, after=SWITCH)
            assert not target.loc[:'2021-12-31', list(candidates)].any().any()
            assert target[list(candidates)].gt(1e-10).sum(axis=1).le(1).all()
            if dropped:
                assert not target.loc[SWITCH:, list(dropped)].any().any()
            book = simulate(review.prices, target, START, cost_bps=20.)
            positions.extend(exposure(book, review.prices.columns, list(candidates), mode, label))
    review.base = baseline
    return pd.DataFrame(positions)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='prepare the isolated Tushare snapshot')
    if parser.parse_args().download:
        download_dec14()
        download_diversification_commodity()
        return
    if not all((CACHE / f'{kind}_{COMMODITY}.csv').is_file() for kind in ('quotes', 'shares')):
        parser.error('supplemental snapshot missing; run again with --download')
    extra = {COMMODITY: pd.Timestamp(DIVERSIFICATION_COMMODITY_LISTED)}
    quotes = read_quotes([*PORTFOLIO_ETF_NAMES, *POOL, *extra])
    study = RiskStudy(data_for_risk(quotes, list(PORTFOLIO_ETF_NAMES)))
    for symbol in extra:
        if quotes[symbol].index[-1] < study.index[-1]:
            raise ValueError(f'{symbol} does not cover the common study cutoff')
    review = PoolReview(quotes, study, extra_listings=extra, ivol_exempt=extra)
    scenarios = {name: members for name, members in SCENARIOS.items() if set(members) <= review.listing.keys()}
    OUT.mkdir(parents=True, exist_ok=True)
    dependence(review).to_csv(OUT / 'dependence.csv', index=False, encoding='utf-8-sig')
    compare(review, scenarios).to_csv(OUT / 'category_removal.csv', index=False, encoding='utf-8-sig')
    recent_returns = review.prices.pct_change(10, fill_method=None)
    print('Final 10-session returns:', recent_returns[[BANK, '510300']].iloc[-1].to_dict())


if __name__ == '__main__':
    main()
