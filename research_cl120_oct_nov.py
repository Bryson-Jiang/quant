"""Replay the adopted rules and attribute the October-November drawdown."""
from argparse import ArgumentParser
from dataclasses import replace
from datetime import date
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etf_rotation.backtest import run_backtest
from etf_rotation.config import BUFFERED_MOMENTUM_STRATEGY_NAME, ETF_NAMES, LEGACY_CORE_NAMES, PORTFOLIO_ETF_NAMES
from etf_rotation.data import load_symbol
from etf_rotation.portfolio_strategy import portfolio_signals
from etf_rotation.risk_strategy import RiskConfig, risk_controlled_signals
from etf_rotation.strategy_state import load_rotation_state

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'output' / 'oct_nov_20261127'
CACHE = ROOT / 'data' / 'oct_nov_20261127'
END = date(2026, 11, 27)
BASE_DATE = pd.Timestamp('2026-09-30')
OCT_END = pd.Timestamp('2026-10-30')
START_SIM = pd.Timestamp('2026-09-01')
EIGHT_FROM = pd.Timestamp('2026-10-16')
IVOL_EXECUTION = pd.Timestamp('2026-11-09')
BENCHMARKS = {'510300':'沪深300ETF', '510500':'中证500ETF', '159915':'创业板ETF',
              '511260':'十年国债ETF', '518880':'黄金ETF'}
PORTFOLIO = 'adopted_rules'
LABELS = {PORTFOLIO:'我们的策略（按启用顺序）', **BENCHMARKS}


def download_snapshot(path):
    symbols = dict.fromkeys([*PORTFOLIO_ETF_NAMES, *BENCHMARKS])
    history = {symbol: load_symbol(symbol, date(2019, 1, 1), END, CACHE) for symbol in symbols}
    prices = pd.DataFrame(history, index=history['510300'].index).loc[:str(END)]
    last_week = prices.loc['2026-11-23':]
    if len(last_week) != 5 or prices.index[-1] != pd.Timestamp(END) or last_week.isna().any().any():
        raise ValueError('The frozen November 27 review requires a complete final trading week')
    prices.to_csv(path, index_label='date')


def period_stats(nav):
    underwater = nav/nav.cummax()-1
    bottom = underwater.idxmin()
    top = nav.loc[:bottom].idxmax()
    return {'return':float(nav.iloc[-1]/nav.iloc[0]-1), 'max_drawdown':float(underwater.min()),
            'peak':str(top.date()), 'trough':str(bottom.date())}


def save_json(name, payload):
    (OUT/name).write_text(json.dumps(payload,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8')


def target_history(prices):
    core = prices.loc['2022':,list(ETF_NAMES)]
    div = prices.loc['2019':,['512890']]
    state = load_rotation_state(ROOT/'data/rotation_state.json')
    archived = load_rotation_state(ROOT/'data/rotation_state_20261006.json', expected_strategy=BUFFERED_MOMENTUM_STRATEGY_NAME)
    old_core = core[list(LEGACY_CORE_NAMES)]
    six = risk_controlled_signals(old_core,RiskConfig.previous_default())
    seven = risk_controlled_signals(old_core,RiskConfig.buffered_momentum(),**archived.signal_kwargs(old_core))
    seven_from = pd.Timestamp(archived.effective_signal_date)
    older = pd.concat([six.loc[six.index<seven_from], seven.loc[(seven.index>=seven_from)&(seven.index<EIGHT_FROM)]])

    def replay(rotation):
        return portfolio_signals(core,div,rotation,RiskConfig.current_default())

    current = replay(state)
    no_ivol = replay(replace(state,ivol_policy=None))
    no_satellite = current.core_signals

    def stitch(last):
        return pd.concat([older,last.loc[EIGHT_FROM:]]).reindex(columns=current.prices.columns,fill_value=0.).fillna(0.)

    return current, {'baseline':stitch(current.signals), 'without_ivol':stitch(no_ivol.signals),
                     'without_satellite':stitch(no_satellite), 'today_rule_through_october':current.signals}


def attribute(prices, strategy):
    prior = strategy.weights.shift(1).reindex(columns=prices.columns)
    daily_asset_return = prices.ffill(limit=3).pct_change(fill_method=None)
    held_returns = daily_asset_return.reindex(prior.index).where(prior.gt(0),0.)
    assert not held_returns.loc[prior.index[1:]].isna().any().any()
    contribution = prior.fillna(0.)*held_returns
    gross = contribution.sum(axis=1)
    np.testing.assert_allclose(gross,strategy.equity.gross_return,atol=1e-12)
    contribution['交易费用与滑点'] = -(1+gross)*strategy.equity.cost_fraction
    np.testing.assert_allclose(contribution.sum(axis=1),strategy.equity.daily_return,atol=1e-12)
    return contribution


def phases(nav, days):
    labels = [('10月',BASE_DATE,OCT_END),('11月至末日',OCT_END,days[-1]),('10月和11月合计',BASE_DATE,days[-1])]
    if pd.Timestamp('2026-11-26') in days:
        labels.append(('11月截至26日',OCT_END,pd.Timestamp('2026-11-26')))
    out = []
    for title,start,end in labels:
        stats = [dict(period=title,start=str(start.date()),end=str(end.date()),series=name,
                      days=len(nav.loc[start:end])-1,**period_stats(nav[name].loc[start:end])) for name in nav]
        out.extend(stats)
    return pd.DataFrame(out), labels


def chart(nav, end):
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'figure.facecolor':'white'})
    lines = [PORTFOLIO,'511260','510300','510500','159915']
    palette = {PORTFOLIO:'#173556','511260':'#257e75','510300':'#c46435','510500':'#8e6bb2','159915':'#b64358'}
    fig,(returns,underwater)=plt.subplots(2,1,figsize=(13.6,8.0),sharex=True)
    relative = nav.div(nav.iloc[0])-1
    drawdown = nav/nav.cummax()-1
    for name in lines:
        lw = 2.8 if name == PORTFOLIO else 1.45
        alpha = 1 if name in (PORTFOLIO,'511260') else .84
        returns.plot(relative.index,100*relative[name],lw=lw,alpha=alpha,color=palette[name],label=LABELS[name])
        underwater.plot(drawdown.index,100*drawdown[name],lw=lw,alpha=alpha,color=palette[name])
    for ax in (returns,underwater):
        ax.grid(color='#e5e7ea', linewidth=.65)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        ax.axvline(OCT_END,color='#b7bec8',lw=.8,ls=':')
        ax.axvline(IVOL_EXECUTION,color='#687a92',lw=.9,ls='--')
        ax.axhline(0,color='#b7bec8',lw=.65)
    returns.set_ylabel('累计收益（%）')
    underwater.set_ylabel('距区间内前高的回撤（%）')
    underwater.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO,interval=1))
    underwater.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    handles,labels = returns.get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.53,.883),ncols=5,frameon=False,fontsize=10)
    fig.suptitle('2026年10月至11月的策略表现',x=.065,y=.98,ha='left',fontsize=19,weight='bold',color='#172c45')
    fig.text(.065,.923,f'从 09-30 收盘复权净值起算，截止 {end:%m-%d} 收盘 · 策略含单边5 bp成本 · 11-09 虚线为CL120首次执行',color='#536071',fontsize=10)
    fig.subplots_adjust(left=.09,right=.98,bottom=.08,top=.795,hspace=.16)
    path = OUT/'oct_nov_performance.png'
    fig.savefig(path,dpi=155)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='prepare an isolated Tushare snapshot through November 27')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'prices.csv'
    if args.download:
        download_snapshot(path)
        return
    if not path.is_file():
        parser.error('price snapshot missing; run again with --download')
    prices = pd.read_csv(path, index_col='date', parse_dates=True)
    end = prices.index[-1]
    bundle, signals = target_history(prices)
    models = {name:run_backtest(bundle.prices,t,START_SIM.date(),end.date()) for name,t in signals.items()}
    strategy = models['baseline']
    stress = run_backtest(bundle.prices,signals['baseline'],START_SIM.date(),end.date(),fee_bps=0,slippage_bps=20)
    current = strategy.equity.loc[BASE_DATE:]
    assert all(current.index.isin(prices.index))
    nav = pd.DataFrame({PORTFOLIO:current.strategy_nav},index=current.index)
    for asset in BENCHMARKS:
        nav[asset] = prices.loc[nav.index,asset]
    nav = nav.div(nav.iloc[0])
    assert np.isfinite(nav.to_numpy()).all()
    summary, labels = phases(nav,nav.index)
    summary.to_csv(OUT/'performance.csv',index=False,encoding='utf-8-sig')
    nav.to_csv(OUT/'daily_nav.csv')
    contribution = attribute(bundle.prices,strategy)
    parts = []
    weights = strategy.weights.shift(1)
    for title,start,stop in labels:
        days = current.index[(current.index>start)&(current.index<=stop)]
        ratio = strategy.equity.strategy_nav.shift(1).loc[days]/strategy.equity.strategy_nav.at[start]
        actual = contribution.loc[days].mul(ratio, axis=0).sum()
        np.testing.assert_allclose(actual.sum(), nav.at[stop,PORTFOLIO]/nav.at[start,PORTFOLIO]-1,atol=1e-12)
        for asset in [*strategy.weights.columns,'交易费用与滑点']:
            avg = weights.loc[days,asset].mean() if asset in weights else 0.
            label = PORTFOLIO_ETF_NAMES.get(asset, '现金' if asset=='CASH' else asset)
            parts.append({'period':title,'symbol':asset,'asset':label,'contribution':float(actual.get(asset,0.)),
                          'average_exposure':avg})
    attr = pd.DataFrame(parts)
    attr.to_csv(OUT/'attribution.csv',index=False,encoding='utf-8-sig')
    counterfactual = []
    for title,start,stop in labels[:3]:
        for name,model in {**models,'stress_20bp':stress}.items():
            counterfactual.append({'period':title,'model':name,**period_stats(model.equity.strategy_nav.loc[start:stop])})
    pd.DataFrame(counterfactual).to_csv(OUT/'counterfactual.csv',index=False,encoding='utf-8-sig')
    trade = strategy.trades.loc[strategy.trades.execution_date>BASE_DATE].copy()
    assert (trade.execution_date>trade.signal_date).all()
    trade['target_detail'] = ['、'.join(f'{s} {w:.1%}' for s,w in strategy.weights.loc[d].items() if w>1e-8)
                              for d in trade.execution_date]
    trade['phase'] = np.select([trade.execution_date.ge(IVOL_EXECUTION),trade.execution_date.ge(pd.Timestamp('2026-10-19'))],
                               ['CL120','8%＋均线反转'],default='7%＋排名缓冲')
    trade.to_csv(OUT/'executed_allocations.csv',index=False,encoding='utf-8-sig')
    strategy.weights.loc[BASE_DATE:].to_csv(OUT/'daily_weights.csv')
    phase_nav = nav['510300']; dd = phase_nav/phase_nav.cummax()-1
    trough = dd.idxmin(); peak = phase_nav.loc[:trough].idxmax()
    on_check = signals['baseline'].loc['2026-11-06':end]
    off_check = signals['without_ivol'].loc[on_check.index]
    changed_ivol = on_check.sub(off_check).abs().max(axis=1).gt(1e-8)
    traded_signals = pd.Index(trade.signal_date)
    other = {'cutoff':str(end.date()),'latest_market_day':{n:float(x) for n,x in nav.pct_change().iloc[-1].items()},
             'benchmark_decline_peak':str(peak.date()),'benchmark_decline_trough':str(trough.date()),
             'benchmark_decline_same_window':{name:float(nav.at[trough,name]/nav.at[peak,name]-1) for name in nav},
             'strategy_same_window':period_stats(nav[PORTFOLIO].loc[peak:trough]),
             'ivol_executed_change_signals':[str(d.date()) for d in changed_ivol.index[changed_ivol & changed_ivol.index.isin(traded_signals)]],
             'baseline_weight_latest':{s:float(w) for s,w in strategy.weights.loc[end].items() if w>1e-8},
             'no_execution_cancellations':bool(trade.status.eq('executed').all())}
    save_json('details.json',other)
    chart(nav,end)
    print(summary.loc[summary.series.isin([PORTFOLIO,'510300','510500','159915','511260'])].round(6).to_string(index=False),flush=True)
    print(json.dumps(other,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
