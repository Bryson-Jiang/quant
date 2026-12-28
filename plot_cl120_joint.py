"""Plot the completed CL120 expansion and factor research from local results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from research_joint_cl120 import BASELINE, FACTOR_NAMES_ZH, FEATURES, STARTS, TUNE_END
from research_joint_data import END, OUT

ASSETS = Path(__file__).resolve().parent/'docs/assets'
CORE_COLOR = '#172f4a'
PALETTE = ['#007f77', '#ad6c24', '#775494', '#b34952']


def performance_figure(selection):
    names = list(dict.fromkeys([BASELINE, selection['full_history_best'], selection['recent_best'],
                               selection['frozen_pre2025_choice'], selection['best_by_group']['pool_and_factor']]))
    rows = pd.read_csv(OUT/'performance.csv').drop_duplicates('case').set_index('case')
    colors = dict(zip(names, [CORE_COLOR, *PALETTE]))
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.6), sharex='col')
    for col, start in enumerate(STARTS):
        returns = pd.read_csv(OUT/f'daily_{start}_5bp.csv', index_col='date', parse_dates=True)
        nav = (1+returns[names]).cumprod()
        relative = nav.div(nav[BASELINE], axis=0)-1
        dd = nav/nav.cummax().clip(lower=1.)-1
        for name in names:
            label = rows.at[name,'title'].replace(' | ', ' · ')
            lw = 2.0 if name == BASELINE else 1.25
            axes[0,col].plot(dd.index, 100*dd[name], color=colors[name], lw=lw, label=label)
            axes[1,col].plot(relative.index, 100*relative[name], color=colors[name], lw=lw)
        axes[0,col].set_title(f'{start[:4]} 从现金开始')
        for ax in axes[:,col]:
            ax.axvline(pd.Timestamp(TUNE_END), color='#9b9fa3', lw=.9, ls='--')
            ax.grid(True, color='#e5e7e9', linewidth=.65)
            ax.set_axisbelow(True)
            ax.spines[['right','top']].set_visible(False)
        axes[1,col].axhline(0, color='#8b8b8b', linewidth=.65)
        axes[1,col].xaxis.set_major_locator(mdates.YearLocator(1))
        axes[1,col].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[0,0].set_ylabel('距历史高点的回撤（%）')
    axes[1,0].set_ylabel('累计净值相对 CL120（%）')
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5,.915), ncols=3, frameon=False, fontsize=10)
    fig.suptitle('CL120 扩池和因子组合的代表方案', x=.07, y=.985, ha='left', fontsize=18, weight='bold')
    fig.text(.07,.936,f'同一交易日历和周度节奏 · 单边5 bp · 截至 {END} · 虚线分隔开发期和后段观察', fontsize=10, color='#4f5c67')
    fig.subplots_adjust(left=.08,right=.98,top=.80,bottom=.08,wspace=.18,hspace=.16)
    fig.savefig(ASSETS/'cl120_joint_drawdowns_20261122.png', dpi=155)
    plt.close(fig)


def score_matrix():
    frame = pd.read_csv(OUT/'performance.csv')
    groups = ['core', 'domestic', 'foreign', 'all']
    labels = ['原18只','条件扩A股','条件扩跨境及港股','条件扩全部候选']
    columns = list(FEATURES)
    displays = [FACTOR_NAMES_ZH[s].replace('＋','+').replace('价+量+申赎反转+溢价','四因子组合') for s in columns]
    panels = []
    for start in STARTS:
        table = frame.loc[(frame.start == start) & (frame.cost == 20.)].set_index('case')
        reference = table.at[BASELINE,'sharpe']
        panels.append(np.asarray([[table.at[f'{g}_{f}_{0 if f == "base" else .25:g}','sharpe']-reference
                                   for f in columns] for g in groups]))
    minimum = min(np.min(x) for x in panels)
    maximum = max(np.max(x) for x in panels)
    norm = TwoSlopeNorm(vcenter=0., vmin=min(-.1,minimum), vmax=max(.1,maximum))
    fig, axes = plt.subplots(2, 1, figsize=(14.6, 7.2), sharex=True)
    for ix, (ax, values) in enumerate(zip(axes,panels)):
        im = ax.imshow(values, cmap='RdBu', norm=norm, aspect='auto')
        ax.set_yticks(range(len(groups)), labels)
        ax.set_title(f'{STARTS[ix][:4]} 从现金开始', loc='left', fontsize=12, weight='bold')
        ax.set_xticks(range(len(columns)), displays, rotation=24, ha='right')
        for y, row in enumerate(values):
            for x, value in enumerate(row):
                col = 'white' if norm(value) < .24 or norm(value) > .80 else '#172638'
                display = f'{value:+.2f}' if abs(value) >= .005 else '0.00'
                ax.text(x, y, display, va='center', ha='center', color=col, fontsize=10)
    fig.subplots_adjust(left=.15,right=.91,top=.80,bottom=.21,hspace=.37)
    bar=fig.colorbar(im, cax=fig.add_axes([.93,.24,.014,.54]))
    bar.set_label('相对 CL120 的夏普差')
    fig.suptitle('扩池与评分叠加的配对对照', x=.08, y=.965, ha='left', fontsize=18, weight='bold')
    fig.text(.08,.898,'单边20 bp · 非基准列的叠加强度均为0.25 · 蓝色为夏普提高 · 红色为夏普下降', fontsize=11, color='#4f5c67')
    fig.savefig(ASSETS/'cl120_joint_factor_grid_20261122.png', dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    plt.rcParams.update({'font.family':'Microsoft YaHei', 'axes.unicode_minus':False,
                         'figure.facecolor':'white', 'axes.titlecolor':CORE_COLOR})
    ASSETS.mkdir(exist_ok=True, parents=True)
    selection = json.loads((OUT/'selection.json').read_text(encoding='utf-8'))
    performance_figure(selection)
    score_matrix()
