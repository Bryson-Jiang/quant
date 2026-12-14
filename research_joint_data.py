"""Isolated Tushare snapshot for the 2026-11-22 CL120 joint study."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from etf_rotation.data import _normalize_history, _normalize_table, _windows, tushare_code
from research_cl120_pool_expansion import A_BASE, CORE_NAMES, Client, SAT

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'data/joint_cl120_20261122'
OUT = ROOT / 'output/joint_cl120_20261122'
END = date(2026, 11, 20)
WARMUP = date(2010, 1, 1)
ANCILLARY_START = date(2017, 1, 1)
POOL = {
    '159938': '医药卫生', '159611': '电力公用事业', '159870': '化工', '510500': '中证500',
    '159920': '恒生宽基', '513030': '德国DAX', '513690': '港股高股息',
}
DOMESTIC = tuple(POOL)[:4]
FOREIGN = tuple(POOL)[4:]
DEFENSE = {'511010': '五年国债', '511360': '短融'}
NAMES = {**CORE_NAMES, SAT: '红利低波卫星', **POOL, **DEFENSE}
FLOW_SYMBOLS = (*A_BASE, *DOMESTIC)
NAV_SYMBOLS = ('159941', '513520', '513180', *FOREIGN)
SHARE_SYMBOLS = tuple(dict.fromkeys([*FLOW_SYMBOLS, *FOREIGN, *DEFENSE]))
PAST_SNAPSHOTS = {
    '159938': 'cl120_pool_expansion_20261109', '159611': 'cl120_pool_expansion_20261109',
    '159870': 'cl120_pool_expansion_20261109', '159920': 'overseas_expansion_20261031',
    '513030': 'overseas_expansion_20261031', '510500': 'audit_history', '511010': 'cache',
}


def write_json(path: Path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding='utf-8')


def read_csv(path: Path):
    return pd.read_csv(path, dtype={'trade_date': str, 'date': str, 'ann_date': str, 'nav_date': str})


def api_history(client, method, symbol, start, end, fields):
    """Cache each successful page so a retry does not repeat completed requests."""
    frames = []
    for left, right in _windows(start, end):
        path = CACHE / 'pages' / f'{method}_{symbol or "market"}_{left}_{right}.csv'
        if path.exists():
            frame = read_csv(path)
        else:
            params = {'start_date': left.strftime('%Y%m%d'), 'end_date': right.strftime('%Y%m%d')}
            if symbol:
                params['ts_code'] = tushare_code(symbol)
            frame = client().query(method, params, fields)
            if not set(fields.split(',')).issubset(frame.columns):
                raise ValueError(f'{method} {symbol}: missing columns in response')
            if len(frame) >= 2000:
                raise ValueError(f'{method} {symbol}: possible history truncation')
            path.parent.mkdir(exist_ok=True, parents=True)
            frame.to_csv(path, index=False, encoding='utf-8-sig')
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=fields.split(','))


def preferred_history(symbol):
    source = 'rsi_20261120' if symbol in [*CORE_NAMES, SAT] else PAST_SNAPSHOTS.get(symbol)
    if not source:
        return None
    path = ROOT / 'data' / source / f'tushare_{symbol}_hfq.csv'
    if path.exists():
        return _normalize_history(read_csv(path), symbol).loc[:pd.Timestamp(END)]
    return None


def daily_table(frame, symbol):
    index = pd.to_datetime(frame['trade_date'], format='%Y%m%d', errors='raise')
    out = frame[['close', 'amount']].astype(float).set_axis(pd.DatetimeIndex(index, name='date'))
    if out.index.has_duplicates or not np.isfinite(out.to_numpy()).all():
        raise ValueError(f'{symbol}: duplicate or invalid daily data')
    if out['close'].le(0).any() or out.amount.lt(0).any():
        raise ValueError(f'{symbol}: invalid close or amount')
    return out.sort_index()


def prepare_price(symbol, client):
    path = CACHE / f'quotes_{symbol}.csv'
    if path.exists():
        return
    frozen = preferred_history(symbol)
    source = PAST_SNAPSHOTS.get(symbol) if symbol not in [*CORE_NAMES, SAT] else 'factor_extensions_20261109'
    source_path = ROOT / 'data' / str(source) / f'daily_{symbol}.csv'
    known = daily_table(read_csv(source_path), symbol).loc[:pd.Timestamp(END)] if source_path.exists() else None
    start = WARMUP
    if known is not None and not known.empty:
        start = known.index[-1].date() + timedelta(days=1)
    fields = 'ts_code,trade_date,close,amount'
    extension = daily_table(api_history(client, 'fund_daily', symbol, start, END, fields), symbol)
    daily = pd.concat([known, extension]).sort_index() if known is not None else extension
    if daily.empty or daily.index.has_duplicates:
        raise ValueError(f'{symbol}: daily source is empty or overlaps')
    if frozen is None or frozen.empty:
        start_adj = WARMUP
        frozen_adj = pd.Series(dtype=float)
    else:
        overlap = daily.index.intersection(frozen.index)
        if not len(overlap) or not np.allclose(daily.loc[overlap, 'close'], frozen.loc[overlap, 'raw_close'], rtol=0, atol=1e-9):
            raise ValueError(f'{symbol}: frozen raw prices differ')
        start_adj = frozen.index[-1].date() + timedelta(days=1)
        frozen_adj = frozen.adj_factor
        # Full price projections must include every old observation in the analysis period.
        if not frozen.loc['2017':].index.isin(daily.index).all():
            raise ValueError(f'{symbol}: existing daily cache has a gap')
        if daily.loc['2017':frozen.index[-1]].index.difference(frozen.index).size:
            # Some earlier convenience caches begin in 2022. Fetch factors for the full span.
            start_adj, frozen_adj = WARMUP, pd.Series(dtype=float)
    factors = api_history(client, 'fund_adj', symbol, start_adj, END, 'ts_code,trade_date,adj_factor')
    added_adj = _normalize_table(factors, 'adj_factor', symbol)
    adj = pd.concat([frozen_adj, added_adj]).sort_index()
    if frozen is not None:
        overlap = frozen.index.intersection(adj.index)
        if not np.allclose(frozen.loc[overlap, 'adj_factor'], adj.loc[overlap], rtol=1e-9, atol=1e-9):
            raise ValueError(f'{symbol}: frozen adjustment history differs')
    adj = adj.reindex(daily.index)
    if adj.isna().any() and frozen is not None and start_adj != WARMUP:
        # If the older price cache begins after listing, fill only the earlier factors.
        prior = api_history(client, 'fund_adj', symbol, WARMUP, frozen.index[0].date() - timedelta(days=1),
                            'ts_code,trade_date,adj_factor')
        adj = adj.combine_first(_normalize_table(prior, 'adj_factor', symbol).reindex(daily.index))
    if adj.isna().any():
        raise ValueError(f'{symbol}: missing same-day adjustment factor')
    out = pd.DataFrame({'raw_close': daily['close'], 'adj_factor': adj,
                        'close': daily['close']*adj, 'amount_yuan': daily.amount*1000})
    out.index.name = 'date'
    out.to_csv(path, encoding='utf-8-sig')


def prepare():
    CACHE.mkdir(exist_ok=True, parents=True)
    connection = None

    def client():
        nonlocal connection
        if connection is None:
            connection = Client()
        return connection

    for symbol in NAMES:
        prepare_price(symbol, client)
        print(f'quotes {symbol} ready', flush=True)
    meta_path = CACHE / 'products.csv'
    if not meta_path.exists():
        prior = ROOT / 'data/cl120_pool_expansion_20261109/fund_basic_snapshot.csv'
        fields = 'ts_code,name,found_date,list_date,status,benchmark'
        meta = read_csv(prior) if prior.exists() else client().query('fund_basic', {'market': 'E', 'status': 'L'}, fields)
        codes = [tushare_code(s) for s in [*POOL, *DEFENSE]]
        meta = meta.loc[meta.ts_code.isin(codes) & meta.status.eq('L')].drop_duplicates('ts_code')
        if len(meta) != len(codes):
            raise ValueError('ETF listing metadata incomplete')
        meta.to_csv(meta_path, index=False, encoding='utf-8-sig')
    specs = [
        ('fund_share', SHARE_SYMBOLS, 'ts_code,trade_date,fd_share'),
        ('fund_nav', NAV_SYMBOLS, 'ts_code,ann_date,nav_date,unit_nav'),
        ('shibor', ('',), 'date,1m'),
    ]
    for method, members, fields in specs:
        for symbol in members:
            path = CACHE / f'{method}_{symbol or "market"}.csv'
            if not path.exists():
                frame = api_history(client, method, symbol, ANCILLARY_START, END, fields)
                frame.to_csv(path, index=False, encoding='utf-8-sig')
            print(f'{method} {symbol or "market"} ready', flush=True)
    data = read_snapshot()
    assert data.prices.index[-1] == pd.Timestamp(END), 'Snapshot does not reach the fixed cutoff'
    write_json(OUT / 'data_preparation.json', {'end': END, 'etfs': len(data.prices.columns),
                                              'share_series': len(data.shares.columns),
                                              'nav_series': len(data.nav), 'shibor_days': int(data.shibor.notna().sum())})


@dataclass
class Snapshot:
    prices: pd.DataFrame
    raw: pd.DataFrame
    adjustment: pd.DataFrame
    amount: pd.DataFrame
    shares: pd.DataFrame
    nav: dict[str, pd.DataFrame]
    shibor: pd.Series
    products: pd.DataFrame


def read_snapshot() -> Snapshot:
    metadata = read_csv(CACHE / 'products.csv').set_index('ts_code')
    for name in ('list_date', 'found_date'):
        metadata[name] = pd.to_numeric(metadata[name], errors='raise').astype('int64')
    frames = {}
    for symbol in NAMES:
        frame = read_csv(CACHE / f'quotes_{symbol}.csv')
        quote = _normalize_history(frame, symbol)
        amount = pd.Series(frame.amount_yuan.to_numpy(float), index=pd.to_datetime(frame.date)).sort_index()
        quote['amount_yuan'] = amount.reindex(quote.index)
        if symbol in [*POOL, *DEFENSE]:
            listed = pd.to_datetime(str(metadata.at[tushare_code(symbol), 'list_date']), format='%Y%m%d')
            quote = quote.loc[listed:]
        frames[symbol] = quote.loc[:pd.Timestamp(END)]
    calendar = frames['510300'].index
    if calendar[-1] != pd.Timestamp(END):
        raise ValueError('Reference calendar does not reach the study cutoff')

    def field(name):
        return pd.DataFrame({s: frame[name] for s, frame in frames.items()}, index=calendar)

    shares = {}
    for symbol in SHARE_SYMBOLS:
        frame = read_csv(CACHE / f'fund_share_{symbol}.csv')
        # The feed can emit zero or duplicate observations. Conflicting rows stay unavailable.
        frame = frame.drop_duplicates(['trade_date', 'fd_share'])
        frame = frame.loc[~frame.trade_date.duplicated(keep=False)]
        frame = frame.loc[pd.to_numeric(frame.fd_share, errors='coerce').gt(0)]
        shares[symbol] = _normalize_table(frame, 'fd_share', symbol)*10000
    nav = {s: read_csv(CACHE / f'fund_nav_{s}.csv') for s in NAV_SYMBOLS}
    rate = read_csv(CACHE / 'shibor_market.csv').drop_duplicates()
    rate_index = pd.to_datetime(rate.date, format='%Y%m%d', errors='raise')
    rate = pd.Series(pd.to_numeric(rate['1m'], errors='coerce').to_numpy(), index=rate_index).sort_index()
    if rate.index.has_duplicates:
        raise ValueError('Ambiguous Shibor dates')
    return Snapshot(field('close'), field('raw_close'), field('adj_factor'), field('amount_yuan'),
                    pd.DataFrame(shares, index=calendar), nav, rate.reindex(calendar), metadata)


if __name__ == '__main__':
    prepare()
