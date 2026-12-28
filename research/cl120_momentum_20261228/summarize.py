"""Read the frozen momentum grid and summarize robustness without re-selecting the live model."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .scan import BASE, OUT, REFERENCE


def regions(cases):
    normal = cases["ma_strength"].eq(.5)
    pair = normal & cases.method.eq("pair")
    groups = {}
    pair_centers = [
        ("10/20", [8, 10, 12], [18, 20, 22]),
        ("15/30", [13, 15, 17], [27, 30, 33]),
        ("20/40", [17, 20, 23], [35, 40, 45]),
    ]
    for label, shorts, longs in pair_centers:
        window = pair & cases.short.isin(shorts) & cases.long.isin(longs)
        groups[label + "｜门槛跟随"] = cases.loc[window & cases.gate.eq(cases.long), "case"]
        groups[label + "｜固定40日"] = cases.loc[window & cases.gate.eq(40), "case"]
    for method, names in (("raw", "三周期原始收益"), ("scaled", "三周期按周期缩放"),
                          ("blocks", "三段对数收益"), ("acceleration", "短线加速度")):
        groups[names] = cases.loc[normal & cases.method.eq(method), "case"]
    return groups


def regional_metrics(metrics, groups):
    rows = []
    for (period, cost), frame in metrics.groupby(["period", "cost_bps"]):
        default = frame.loc[BASE.key]
        for label, members in groups.items():
            grid = frame.loc[members]
            depth = -grid.drawdown
            rows.append({"period": period, "cost_bps": cost, "region": label, "cases": len(grid),
                         "annual_median": grid.annual.median(), "annual_min": grid.annual.min(),
                         "annual_max": grid.annual.max(), "sharpe_median": grid.sharpe.median(),
                         "sharpe_min": grid.sharpe.min(), "sharpe_max": grid.sharpe.max(),
                         "drawdown_median": depth.median(), "drawdown_worst": depth.max(),
                         "sharpe_above_default": int(grid.sharpe.gt(default.sharpe + 1e-10).sum()),
                         "sharpe_within_0_1": int(grid.sharpe.ge(default.sharpe - .1).sum()),
                         "drawdown_max_5pct": int(depth.le(.05).sum()),
                         "joint_improvement": int((grid.sharpe.gt(default.sharpe + 1e-10)
                                                   & grid.annual.gt(default.annual + 1e-10)
                                                   & depth.le(-default.drawdown + 1e-10)).sum())})
    return pd.DataFrame(rows)


def time_ordered(metrics, cases, groups):
    grid = metrics[metrics.cost_bps.eq(5)].reset_index()
    matrix = grid.pivot(index="case", columns="period", values="sharpe")
    groups = {**groups, "全部参数": cases.case, "预先指定的十组": [case.key for case in REFERENCE]}
    rows = []
    for label, members in groups.items():
        subset = matrix.loc[members]
        for training, next_periods in (("2018–21", ("2022–24", "2025+")), ("2022–24", ("2025+",))):
            chosen = subset[training].idxmax()
            for test in next_periods:
                rho = subset[training].rank().corr(subset[test].rank())
                rows.append({"region": label, "chosen": chosen, "training": training, "test": test,
                             "training_sharpe": subset.at[chosen, training], "test_sharpe": subset.at[chosen, test],
                             "default_test_sharpe": matrix.at[BASE.key, test],
                             "train_test_spearman": rho})
    return pd.DataFrame(rows)


def paired_bootstrap(returns, cases):
    """Paired circular blocks. Test the maximum mean outperformance over the scanned family."""
    rng = np.random.default_rng(513120)
    fixed = [c.key for c in REFERENCE]
    reference = cases.loc[cases.ma_strength.eq(.5), "case"].tolist()
    rows, multiplicity = [], []
    draws = 2000
    for period, left in (("2018+", "2018"), ("2022+", "2022")):
        frame = returns.loc[left:, reference]
        n = len(frame)
        log_growth = np.log1p(frame.to_numpy())
        active = log_growth - log_growth[:, [reference.index(BASE.key)]]
        sample = active.mean(axis=0)
        for block in (20, 60, 120):
            starts = rng.integers(n, size=(draws, int(np.ceil(n / block)), 1))
            indices = ((starts + np.arange(block)) % n).reshape(draws, -1)[:, :n]
            counts = np.stack([np.bincount(row, minlength=n) for row in indices]).astype(float)
            reference_growth = np.exp(counts @ log_growth[:, reference.index(BASE.key)] * 252 / n)
            sampled_delta = counts @ active * 252 / n
            for key in fixed:
                i = reference.index(key)
                simulated = reference_growth * np.expm1(sampled_delta[:, i])
                lo, mid, hi = np.quantile(simulated, [.025, .5, .975])
                rows.append({"period": period, "block": block, "case": key, "low": lo, "median": mid, "high": hi})
            observed = 252 * sample.max()
            centered = sampled_delta - 252 * sample
            multiplicity.append({"period": period, "block": block, "cases": len(reference),
                                 "best": reference[sample.argmax()], "annual_log_return_delta": observed,
                                 "family_p": (1 + (centered.max(axis=1) >= observed).sum()) / (1 + draws)})
    return pd.DataFrame(rows), pd.DataFrame(multiplicity)


def chart_grid(data):
    from matplotlib.colors import TwoSlopeNorm

    norm = TwoSlopeNorm(vmin=-.85, vcenter=0, vmax=.35)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), layout="constrained",
                             gridspec_kw={"height_ratios": [1.5, 1]})
    fig.suptitle("CL120 短周期动量的参数稳健性", x=.04, ha="left", fontsize=18, fontweight="bold")
    full = data[(data.period == "2022+") & (data.cost_bps == 5) & (data.ma_strength == .5)]
    default = float(full.loc[full.case.eq(BASE.key), "sharpe"].iloc[0])
    for ax, dynamic, title in zip(axes[0], (True, False), ("门槛随长动量缩短", "动量资格保持 40 日")):
        frame = full[full.method.eq("pair") & (full.gate.eq(full.long) if dynamic else full.gate.eq(40))]
        matrix = frame.pivot(index="long", columns="short", values="sharpe")
        draw_panel(ax, matrix, title, "短动量（日）", "长动量（日）", norm, default, bounds=(20, 40))
    for ax, method, title in zip(axes[1], ("raw", "scaled"), ("三周期原始收益", "三周期按周期缩放")):
        frame = full[full.method.eq(method)]
        # Median across the nine combinations of medium/long lookbacks.
        matrix = frame.pivot_table(index="fast_weight", columns="short", values="sharpe", aggfunc="median")
        view = draw_panel(ax, matrix, title + " · 中慢窗组合的中位数", "快动量（日）", "快项权重",
                          norm, default, percentage=True)
    fig.colorbar(view, ax=axes.ravel().tolist(), fraction=.025, pad=.03, extend="both",
                 label="相对默认夏普的差值｜2022 年起，单边 5 bp，截止 2026-12-25")
    fig.savefig(OUT / "robustness.png", dpi=155)
    plt.close(fig)


def draw_panel(ax, values, title, xlabel, ylabel, norm, baseline, *, percentage=False, bounds=None):
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#f4f6f8")
    delta = values.to_numpy() - baseline
    view = ax.imshow(delta, cmap=cmap, norm=norm, origin="lower", aspect="auto")
    for i, j in np.ndindex(values.shape):
        if np.isfinite(delta[i, j]):
            color = "white" if delta[i, j] < -.43 or delta[i, j] > .24 else "#1c2b3b"
            ax.text(j, i, f"{values.iloc[i, j]:.2f}", ha="center", va="center", color=color, fontsize=8.5)
    if bounds is not None:
        x, y = bounds
        ax.add_patch(plt.Rectangle((values.columns.get_loc(x) - .5, values.index.get_loc(y) - .5), 1, 1,
                                   fill=False, edgecolor="#1a202c", linewidth=2))
    ax.set_xticks(range(len(values.columns)), [str(x) for x in values.columns])
    ax.set_yticks(range(len(values.index)), [f"{x:.0%}" if percentage else str(x) for x in values.index])
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=12)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    return view


def chart_replay(returns):
    from .scan import Case

    labels = {
        BASE: REFERENCE[BASE],
        Case("pair", (10, 20), 20): "10/20 · 同步缩门槛",
        Case("pair", (10, 20)): "10/20 · 保持 40 日门槛",
        Case("pair", (15, 30), 30): "15/30 · 同步缩门槛",
        Case("raw", (5, 20, 40), fast_weight=.2): "5/20/40 · 原始收益",
        Case("scaled", (5, 20, 40), fast_weight=.2): "5/20/40 · 按周期缩放",
    }
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.8), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": [1.8, 1]})
    palette = ["#252e37", "#425fc1", "#148caa", "#4a9677", "#e29853", "#9565a4"]
    for (case, label), color in zip(labels.items(), palette):
        nav = (1 + returns[case.key]).cumprod()
        dd = nav / nav.cummax().clip(lower=1) - 1
        width = 2.15 if case == BASE else 1.1
        style = "--" if case == Case("pair", (10, 20)) else "-"
        axes[0].plot(nav.index, (nav - 1) * 100, color=color, lw=width, ls=style, label=label)
        axes[1].plot(dd.index, dd * 100, color=color, lw=width, ls=style)
    axes[0].set_title("CL120 短周期动量对照｜2018 至 2026-12-25", loc="left", fontweight="bold", fontsize=17)
    axes[0].legend(loc="upper left", ncol=2, frameon=False, fontsize=10.5)
    axes[0].set_ylabel("累计收益（%）")
    axes[1].set_ylabel("收盘回撤（%）")
    axes[1].set_xlabel("统一沿用当前标的池与规则。单边 5 bp。")
    for ax in axes:
        ax.grid(alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlim(returns.index[0], returns.index[-1] + pd.Timedelta(days=5))
    fig.savefig(OUT / "replay.png", dpi=155)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False})
    cases = pd.read_csv(OUT / "cases.csv")
    data = pd.read_csv(OUT / "metrics.csv").merge(cases, on="case", validate="many_to_one")
    metrics = data.set_index("case")
    groups = regions(cases)
    regional_metrics(metrics, groups).to_csv(OUT / "neighborhoods.csv", index=False, encoding="utf-8-sig")
    time_ordered(metrics, cases, groups).to_csv(OUT / "time_ordered.csv", index=False, encoding="utf-8-sig")
    returns = pd.read_csv(OUT / "returns_5bps.csv", index_col="date", parse_dates=True)
    intervals, family = paired_bootstrap(returns, cases)
    intervals.to_csv(OUT / "paired_intervals.csv", index=False)
    family.to_csv(OUT / "selection_bias.csv", index=False)
    chart_grid(data)
    chart_replay(returns)


if __name__ == "__main__":
    main()
