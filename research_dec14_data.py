"""Freeze an auditable Tushare snapshot for the December CL120 review."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from etf_rotation.config import PORTFOLIO_ETF_NAMES
from etf_rotation.data import _normalize_history, _normalize_table, _windows, tushare_code
from research_cl120_pool_expansion import Client
from research_joint_data import read_csv, write_json

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'data/dec14_review_20261214'
OUT = ROOT / 'output/dec14_review_20261214'
END = date(2026, 12, 14)
FRIDAY = date(2026, 12, 11)
BANK = '512800'
CONSUMER = '159928'
SAME_BANK_INDEX = '512820'
DIVERSIFICATION_COMMODITY = '159981'
DIVERSIFICATION_COMMODITY_LISTED = date(2020, 1, 17)
POOL = {
    '159938': '医药卫生', '159611': '电力公用事业', '159870': '化工', '516970': '基建',
    '159662': '交通运输', '159996': '家电', '159326': '电网设备', '562500': '机器人',
}


def fetch(client, method, symbol, start, fields, *, refresh=False):
    pages = []
    for left, right in _windows(start, END):
        file = CACHE / 'pages' / f'{method}_{symbol}_{left:%Y%m%d}_{right:%Y%m%d}.csv'
        if file.exists() and not (refresh and right == END):
            page = read_csv(file)
        else:
            params = {'ts_code': tushare_code(symbol), 'start_date': left.strftime('%Y%m%d'),
                      'end_date': right.strftime('%Y%m%d')}
            page = client.query(method, params, fields)
            if not set(fields.split(',')).issubset(page.columns) or len(page) >= 2000:
                raise ValueError(f'{symbol} {method}: invalid or potentially truncated data')
            file.parent.mkdir(exist_ok=True, parents=True)
            page.to_csv(file, index=False, encoding='utf-8-sig')
        pages.append(page)
    return pd.concat(pages, ignore_index=True)


def previous_snapshot(symbol):
    for directory in ('volume_cl120_20261127', 'joint_cl120_20261122'):
        file = ROOT / 'data' / directory / f'quotes_{symbol}.csv'
        if file.exists():
            table = read_csv(file)
            normalized = _normalize_history(table, symbol)
            volume = table.set_index(pd.to_datetime(table['date']))['amount_yuan']
            normalized['amount_yuan'] = volume.reindex(normalized.index)
            return normalized
    return None


def quote_data(client, symbol, start, *, refresh=False):
    old = previous_snapshot(symbol)
    start = max(start, old.index[-1].date()-timedelta(days=12)) if old is not None else start
    daily = fetch(client, 'fund_daily', symbol, start, 'ts_code,trade_date,close,amount', refresh=refresh)
    raw = _normalize_table(daily, 'close', symbol)
    adj = _normalize_table(fetch(client, 'fund_adj', symbol, start, 'ts_code,trade_date,adj_factor',
                                 refresh=refresh), 'adj_factor', symbol)
    amount = pd.to_numeric(daily.set_index(pd.to_datetime(daily.trade_date, format='%Y%m%d')).amount,
                           errors='raise').sort_index() * 1000.
    if not np.isfinite(amount.to_numpy()).all() or amount.lt(0).any():
        raise ValueError(f'{symbol}: invalid trading amounts')
    # A close is included only when the provider has also published its adjustment factor.
    raw = raw.loc[:adj.index[-1]]
    frame = pd.DataFrame({'raw_close': raw, 'adj_factor': adj.reindex(raw.index),
                          'close': raw*adj.reindex(raw.index), 'amount_yuan': amount.reindex(raw.index)})
    if old is not None:
        overlap = old.index.intersection(frame.index)
        if len(overlap) < 4:
            raise ValueError(f'{symbol}: insufficient overlap with frozen history')
        np.testing.assert_allclose(old.loc[overlap], frame.loc[overlap], rtol=1e-9, atol=1e-9,
                                   err_msg=f'{symbol}: existing snapshot differs')
        frame = pd.concat([old, frame.loc[frame.index > old.index[-1]]])
    local = ROOT / 'data/cache' / f'tushare_{symbol}_hfq.csv'
    if local.exists():
        live = _normalize_history(read_csv(local), symbol)
        overlap = live.index.intersection(frame.index)
        np.testing.assert_allclose(live.loc[overlap], frame.loc[overlap, live.columns], rtol=1e-9, atol=1e-9,
                                   err_msg=f'{symbol}: production quotes differ')
    if frame.empty or frame.isna().any().any() or frame.index[-1].date() < FRIDAY:
        raise ValueError(f'{symbol}: missing adjustment factors or December 11 close')
    return frame.rename_axis('date')


def download(*, refresh=False) -> None:
    CACHE.mkdir(exist_ok=True, parents=True)
    client = Client()
    metadata = CACHE / 'products.csv'
    symbols = [*PORTFOLIO_ETF_NAMES, *POOL, SAME_BANK_INDEX]
    if not metadata.exists():
        fields = 'ts_code,name,found_date,list_date,status,benchmark'
        data = client.query('fund_basic', {'market': 'E', 'status': 'L'}, fields)
        data = data.loc[data.ts_code.isin([tushare_code(s) for s in symbols])].drop_duplicates('ts_code')
        if not set(tushare_code(s) for s in POOL).issubset(data.ts_code):
            raise ValueError('Candidate listing metadata incomplete')
        data.to_csv(metadata, index=False, encoding='utf-8-sig')
    products = read_csv(metadata).set_index('ts_code')
    last_dates = {}
    for symbol in symbols:
        path = CACHE / f'quotes_{symbol}.csv'
        if path.exists() and not refresh:
            last_dates[symbol] = str(pd.read_csv(path, usecols=['date']).date.iloc[-1])
            continue
        ts = tushare_code(symbol)
        if symbol == SAME_BANK_INDEX:
            start = date(2026, 9, 1)
        elif ts in products.index and pd.notna(products.at[ts, 'found_date']):
            start = pd.to_datetime(str(int(products.at[ts, 'found_date'])), format='%Y%m%d').date()
        else:
            start = date(2010, 1, 1)
        frame = quote_data(client, symbol, start, refresh=refresh)
        frame.to_csv(path, encoding='utf-8-sig')
        last_dates[symbol] = str(frame.index[-1].date())
        print(f'{symbol}: {frame.index[-1].date()}', flush=True)
    for symbol in [*POOL, BANK, CONSUMER]:
        path = CACHE / f'shares_{symbol}.csv'
        if path.exists() and not refresh:
            continue
        ts = tushare_code(symbol)
        start = date(2026, 9, 1)
        if symbol in POOL:
            start = max(date(2017, 1, 1), pd.to_datetime(str(int(products.at[ts, 'found_date'])),
                                                         format='%Y%m%d').date())
        fetch(client, 'fund_share', symbol, start, 'ts_code,trade_date,fd_share', refresh=refresh).to_csv(
            path, index=False, encoding='utf-8-sig')
    for symbol in (BANK, CONSUMER):
        path = CACHE / f'nav_{symbol}.csv'
        if not path.exists() or refresh:
            fetch(client, 'fund_nav', symbol, date(2026, 9, 1), 'ts_code,ann_date,nav_date,unit_nav',
                  refresh=refresh).to_csv(path, index=False, encoding='utf-8-sig')
    write_json(OUT / 'snapshot.json', {'requested_cutoff': END, 'last_dates': last_dates,
                                      'common_core_cutoff': min(last_dates[s] for s in PORTFOLIO_ETF_NAMES),
                                      'common_study_cutoff': min(last_dates.values())})


def read_quotes(symbols):
    return {s: pd.read_csv(CACHE / f'quotes_{s}.csv', parse_dates=['date']).set_index('date').sort_index()
            for s in symbols}


def read_shares(symbol):
    table = read_csv(CACHE / f'shares_{symbol}.csv').drop_duplicates(['trade_date', 'fd_share'])
    table = table.loc[~table.trade_date.duplicated(keep=False) & pd.to_numeric(table.fd_share, errors='coerce').gt(0)]
    return _normalize_table(table, 'fd_share', symbol) * 10_000


def download_diversification_commodity():
    """Prepare the supplemental commodity candidate with the same review cutoff."""
    symbol = DIVERSIFICATION_COMMODITY
    prices = CACHE / f'quotes_{symbol}.csv'
    shares = CACHE / f'shares_{symbol}.csv'
    if prices.exists() and shares.exists():
        return
    client = Client()
    start = date(2019, 12, 13)
    if not prices.exists():
        quote_data(client, symbol, start).to_csv(prices, encoding='utf-8-sig')
    if not shares.exists():
        fetch(client, 'fund_share', symbol, start, 'ts_code,trade_date,fd_share').to_csv(
            shares, index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-latest', action='store_true')
    download(refresh=parser.parse_args().refresh_latest)
