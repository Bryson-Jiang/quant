"""Summaries, stress diagnostics and figures for the adaptive momentum replay."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .run import ACCEL, BASE, EITHER, FADE, FIXED_50, OUT, RAMP, REBOUND, REFERENCES


def model_summary(cases, metrics, daily):
    rows = []
    for (period, cost), frame in metrics.groupby(["period", "cost_bps"]):
        base = frame.loc[frame.case.eq(BASE.key)].iloc[0]
        p = frame.merge(cases, on="case", validate="one_to_one")
        p = p.loc[p.family.ne("fixed")]
        for name, subset in [("all_dynamic", p), *p.groupby("family")]:
            sharpe_up = subset.sharpe.gt(base.sharpe + 1e-10)
            dd_better = subset.drawdown.gt(base.drawdown + 1e-10)
            turnover_down = subset.annual_turnover.lt(base.annual_turnover - 1e-10)
            full_edge = (sharpe_up & subset.annual.gt(base.annual + 1e-10) &
                         subset.drawdown.ge(base.drawdown - 1e-10) &
                         subset.annual_turnover.le(base.annual_turnover + 1e-10))
            rows.append({"period": period, "cost_bps": cost, "family": name,
                         "cases": len(subset), "unique_weight_paths": subset.weight_path.nunique(),
                         "sharpe_p10": subset.sharpe.quantile(.1), "sharpe_median": subset.sharpe.median(),
                         "sharpe_p90": subset.sharpe.quantile(.9), "sharpe_above_default": sharpe_up.sum(),
                         "drawdown_median": subset.drawdown.median(), "drawdown_improved": dd_better.sum(),
                         "annual_turnover_median": subset.annual_turnover.median(), "turnover_lower": turnover_down.sum(),
                         "num_mdd_under_five": subset.drawdown.ge(-.05).sum(),
                         "annual_median": subset.annual.median(), "joint_improvement": full_edge.sum()})
    group = pd.DataFrame(rows)
    group.to_csv(OUT / "neighborhoods.csv", index=False)

    # Count distinct trades implied by prices, not just distinct parameter or regime schedules.
    segments = (("2018+", "2018", "2026"), ("2018–21", "2018", "2021"), ("2022–24", "2022", "2024"),
                ("2025+", "2025", "2026"))
    dynamic = cases[cases.family.ne("fixed")]
    effective_paths = []
    for period, left, right in segments:
        for name, subset in [("all_dynamic", dynamic), *dynamic.groupby("family")]:
            block = daily.loc[left:right, list(subset.weight_path.unique())]
            distinct = len(block.T.round(12).drop_duplicates())
            equal_default = int(block.sub(daily.loc[block.index, cases.loc[cases.case.eq(BASE.key),
                                            "weight_path"].iloc[0]], axis=0).abs().le(1e-12).all().sum())
            effective_paths.append({"period": period, "family": name, "dynamic_cases": len(subset),
                                    "unique_weight_paths": block.shape[1], "unique_daily_returns": distinct,
                                    "paths_equal_default": equal_default})
    pd.DataFrame(effective_paths).to_csv(OUT / "distinct_paths.csv", index=False)

    # Examine rank reuse across strictly disjoint market samples.
    ranking = metrics.loc[metrics.cost_bps.eq(10)].pivot(index="case", columns="period", values="sharpe")
    rows = []
    for family, subset in [("all_dynamic", dynamic), *dynamic.groupby("family")]:
        ranked = ranking.loc[subset.case, ["2018–21", "2022–24", "2025+"]].rank()
        def correlation(left, right):
            a, b = ranked[left], ranked[right]
            return a.corr(b) if a.nunique() > 1 and b.nunique() > 1 else np.nan
        rows.append({"family": family, "early_to_mid": correlation("2018–21", "2022–24"),
                     "early_to_late": correlation("2018–21", "2025+"),
                     "mid_to_late": correlation("2022–24", "2025+")})
    pd.DataFrame(rows).to_csv(OUT / "period_rank_stability.csv", index=False)

    tests = metrics[metrics.period.isin(["2018–21", "2022–24", "2025+"]) & metrics.cost_bps.isin([5, 20])]
    measures = tests.pivot(index="case", columns=["period", "cost_bps"], values="sharpe")
    measures = measures.loc[dynamic.case]
    default_comparison = tests.loc[tests.case.eq(BASE.key)].set_index(["period", "cost_bps"]).sharpe
    beats = measures.gt(default_comparison + 1e-10, axis=1)
    pd.DataFrame({"case": beats.index, "period_cost_pairs_above_default": beats.sum(axis=1),
                  "comparisons": beats.shape[1]}).to_csv(OUT / "cross_period_consistency.csv", index=False)


def timing_and_market(events):
    rows = []
    for period, left, right in (("2018+", "2018", "2026"), ("2022+", "2022", "2026"),
                                ("2018–21", "2018", "2021"), ("2022–24", "2022", "2024"), ("2025+", "2025", "2026")):
        sub = events.loc[left:right]
        market = sub.loc[sub.case.eq(BASE.key), "market_return"]
        top, low = market.quantile(.8), market.quantile(.2)
        for key, group in sub.groupby("case"):
            counts = {"全部": group, "已开启快权重": group[group.fast_weight.gt(0)],
                      "快权重关闭": group[group.fast_weight.eq(0)],
                      "市场最强20%周": group[group.market_return.ge(top)],
                      "市场最弱20%周": group[group.market_return.le(low)]}
            for name, r in counts.items():
                if r.empty:
                    continue
                rows.append({"period": period, "case": key, "scope": name, "weeks": len(r),
                             "portfolio_return_mean": r.net_return.mean(), "default_return_mean": r.default_return.mean(),
                             "mean_weekly_return_delta": r.delta.mean(), "median_delta": r.delta.median(),
                             "positive_delta_pct": r.delta.gt(1e-10).mean(),
                             "mean_portfolio_turnover": r.turnover.mean(), "mean_default_turnover": r.default_turnover.mean()})
    pd.DataFrame(rows).to_csv(OUT / "market_capture.csv", index=False, encoding="utf-8-sig")


def paired_bootstrap(weight_paths, reference_daily, cases):
    rng = np.random.default_rng(104040)
    observations = 1600
    out, selected = [], []
    family = cases.loc[cases.family.ne("fixed"), "weight_path"].unique().tolist()
    baseline_path = cases.loc[cases.case.eq(BASE.key), "weight_path"].iloc[0]
    for period, left in (("2018+", "2018"), ("2022+", "2022")):
        refs = reference_daily.loc[left:, [k.key for k in REFERENCES]].to_numpy()
        base = refs[:, 0]
        n = len(refs)
        growth = np.log1p(refs)
        measured = weight_paths.loc[left:]
        excess = np.log1p(measured[family].to_numpy()) - np.log1p(measured[baseline_path].to_numpy())[:, None]
        actual = excess.mean(axis=0) * 252
        for block in (20, 60, 120):
            starts = rng.integers(n, size=(observations, int(np.ceil(n / block)), 1))
            draws = ((starts + np.arange(block)) % n).reshape(observations, -1)[:, :n]
            counts = np.stack([np.bincount(row, minlength=n) for row in draws]).astype(float)
            count_weights = counts / n
            annual = np.expm1(252 * (count_weights @ growth))
            avg = count_weights @ refs
            variance = ((count_weights @ refs ** 2) - avg ** 2) * n / (n - 1)
            sharpe = np.sqrt(252) * avg / np.sqrt(variance.clip(min=1e-15))
            for i, rule in enumerate(REFERENCES):
                ar = np.quantile(annual[:, i] - annual[:, 0], [.025, .5, .975])
                sr = np.quantile(sharpe[:, i] - sharpe[:, 0], [.025, .5, .975])
                out.append({"period": period, "case": rule.key, "block": block,
                            "annual_edge_low": ar[0], "annual_edge_median": ar[1], "annual_edge_high": ar[2],
                            "sharpe_edge_low": sr[0], "sharpe_edge_median": sr[1], "sharpe_edge_high": sr[2]})
            maximum = (252 * (count_weights @ excess) - actual).max(axis=1)
            selected.append({"period": period, "block": block, "unique_dynamic_weight_paths": len(family),
                             "largest_annual_log_return_edge": actual.max(),
                             "conditional_p_of_scan_max": (1 + (maximum >= actual.max()).sum()) / (observations + 1)})
    pd.DataFrame(out).to_csv(OUT / "paired_intervals.csv", index=False)
    pd.DataFrame(selected).to_csv(OUT / "multiple_comparisons.csv", index=False)


def plot_paths(daily):
    select = [BASE, FIXED_50, REBOUND, ACCEL, EITHER, RAMP]
    colors = ["#273246", "#9964a5", "#4181ad", "#ce8d3b", "#ce4f58", "#429b79"]
    frame = daily.loc["2022":, [k.key for k in select]]
    labels = {k.key: REFERENCES[k] for k in select}
    detail_path = OUT / "2018_full_grid_high_daily_excess.csv"
    if detail_path.exists():
        excess = pd.read_csv(detail_path, index_col="date", parse_dates=True).iloc[:, 0].reindex(frame.index)
        assert excess.notna().all()
        frame["rebound_75"] = (1 + excess) * (1 + frame[BASE.key]) - 1
        labels["rebound_75"] = "3日反弹 · 快项 75%"
        colors.append("#007cc3")
    nav = (1 + frame).cumprod()
    figures, axes = plt.subplots(2, 1, figsize=(12, 7.3), layout="constrained", sharex=True)
    for (key, label), color in zip(labels.items(), colors):
        ar = (nav[key] / nav[BASE.key] - 1) * 100
        dd = (nav[key] / nav[key].cummax().clip(lower=1) - 1) * 100
        lw = 2.1 if key in (BASE.key, "rebound_75") else 1.25
        style = "--" if key == "rebound_75" else "-"
        axes[0].plot(ar.index, ar, color=color, lw=lw, ls=style, label=label)
        axes[1].plot(dd.index, dd, color=color, lw=lw, ls=style)
    axes[0].set_title("CL120 按市场状态提速｜2022 至 2026-12-25", loc="left", fontweight="bold", fontsize=17)
    axes[0].set_ylabel("相对默认的累计超额（%）")
    axes[0].legend(loc="best", ncol=3, frameon=False)
    axes[1].set_ylabel("收盘回撤（%）")
    axes[1].set_xlabel("单边成本 5 bp。各方案在区间首日承接各自持仓。")
    for ax in axes:
        ax.grid(alpha=.23)
        ax.spines[["top", "right"]].set_visible(False)
    figures.savefig(OUT / "replay.png", dpi=150)
    plt.close(figures)


def plot_robustness(cases, metrics):
    from matplotlib.colors import TwoSlopeNorm

    norm = TwoSlopeNorm(vmin=-.23, vcenter=0, vmax=.23)
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.3), layout="constrained")
    fig.suptitle("默认附近的市场状态门槛｜夏普相对默认的变化", fontsize=17, fontweight="bold", x=.035, ha="left")
    data = metrics.loc[metrics.cost_bps.eq(5)].merge(cases, on="case")
    for col, period in enumerate(("2018–21", "2022–24", "2025+")):
        frame = data[data.period.eq(period)]
        base = frame.loc[frame.case.eq(BASE.key), "sharpe"].iloc[0]
        definitions = (
            (frame[frame.family.eq("rebound") & frame.trigger_days.eq(5) & frame.weight.eq(.5)],
             "prior_drawdown", "rebound", "反弹 · 5 日 · 快项 50%", "回撤门槛", "反弹门槛"),
            (frame[frame.family.eq("accel") & frame.weight.eq(.5)],
             "trigger_days", "z", "趋势加速 · 快项 50%", "加速窗口（日）", "加速强度门槛")
        )
        for row, (f, x, y, title, xlabel, ylabel) in enumerate(definitions):
            matrix = f.pivot(index=y, columns=x, values="sharpe")
            delta = matrix.to_numpy() - base
            ax = axes[row, col]
            view = ax.imshow(delta, cmap="RdBu_r", norm=norm, origin="lower", aspect="auto")
            for i, j in np.ndindex(delta.shape):
                value = 0. if abs(delta[i, j]) < .005 else delta[i, j]
                ax.text(j, i, f"{value:+.2f}", ha="center", va="center",
                        color="white" if abs(value) >= .13 else "#223047", fontsize=12)
            ax.set_xticks(range(len(matrix.columns)), [f"{v:.0%}" for v in matrix.columns] if row == 0 else matrix.columns)
            ax.set_yticks(range(len(matrix.index)), [f"{v:.0%}" for v in matrix.index] if row == 0 else matrix.index)
            ax.set(xlabel=xlabel, ylabel=ylabel)
            ax.set_title(f"{period}｜{title}", loc="left", fontweight="bold", fontsize=11)
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
    fig.colorbar(view, ax=axes.ravel(), fraction=.022, pad=.033, extend="both", label="夏普差（单边 5 bp）")
    fig.savefig(OUT / "robustness.png", dpi=150)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False})
    definitions = pd.read_csv(OUT / "cases.csv").rename(columns={"days": "trigger_days"})
    metrics = pd.read_csv(OUT / "metrics.csv")
    paths = pd.read_csv(OUT / "path_daily.csv", index_col="date", parse_dates=True)
    daily = pd.read_csv(OUT / "reference_daily.csv", index_col="date", parse_dates=True)
    events = pd.read_csv(OUT / "weekly_events.csv", index_col="signal", parse_dates=True).sort_index()
    model_summary(definitions, metrics, paths)
    timing_and_market(events)
    paired_bootstrap(paths, daily, definitions)
    plot_paths(daily)
    plot_robustness(definitions, metrics)


if __name__ == "__main__":
    main()
