"""Post-scan perturbations of the rebound branches and contribution checks."""
import argparse
from dataclasses import asdict
from itertools import product

import numpy as np
import pandas as pd

from .run import BASE, OUT, ROOT, BlendStudy, Rule, activation_stats, load_rotation_state, metrics, read_prices, target_observations


def schedules():
    # Check neighbors of the three-day training winner, the original center and the ten-day region.
    for label, center, days, drawdowns, moves in (
        ("three_day", 3, (2, 3, 4), (.025, .03, .035), (.0075, .01, .0125)),
        ("five_day", 5, (4, 5, 6), (.04, .05, .06), (.015, .02, .025)),
        ("ten_day", 10, (9, 10, 11), (.04, .05, .06), (.025, .03, .035)),
    ):
        for n, drawdown, move, weight in product(days, drawdowns, moves, (.625, .75, .875)):
            yield label, center, Rule("rebound", n, drawdown, move, weight=weight)


def test_cases():
    return {
        "2018_full_grid_high": Rule("rebound", 3, .03, .01, weight=.75),
        "five_day_75pct": Rule("rebound", 5, .05, .02, weight=.75),
        "ten_day_75pct": Rule("rebound", 10, .05, .03, weight=.75),
    }


def common_start_checks():
    study = BlendStudy(read_prices(), load_rotation_state(ROOT / "data" / "rotation_state.json"))
    cases = [BASE, *test_cases().values()]
    costs_and_delays, timely_returns = [], {}
    for delay in (0, 1):
        for case in cases:
            targets, ledger = study.run(study.triggers.weights(case, active_from="2022-01-01"), delay=delay)
            if case == BASE:
                baseline_targets = targets.loc[:"2021-12-31"]
            pd.testing.assert_frame_equal(targets.loc[:"2021-12-31"], baseline_targets)
            costs_and_delays.extend(row for row in metrics(ledger, case.key, delay=delay)
                                    if row["period"] in ("2022+", "2022–24", "2025+"))
            if delay == 0:
                timely_returns[case] = ledger.series().loc["2022":]
    pd.DataFrame(costs_and_delays).to_csv(OUT / "rebound_common_start_delay.csv", index=False)

    baseline = timely_returns[BASE]
    size, block = len(baseline), 60
    rng = np.random.default_rng(21375)
    starts = rng.integers(size, size=(2500, int(np.ceil(size / block)), 1))
    index = ((starts + np.arange(block)) % size).reshape(2500, -1)[:, :size]

    def indices(returns):
        draws = returns.to_numpy()[index]
        cagr = np.expm1(np.log1p(draws).mean(axis=1) * 252)
        sharpe = draws.mean(axis=1) / draws.std(axis=1, ddof=1) * np.sqrt(252)
        return cagr, sharpe

    base_cagr, base_sharpe = indices(baseline)
    base_annual = np.expm1(np.log1p(baseline).mean() * 252)
    rows = []
    for case in cases[1:]:
        returns = timely_returns[case]
        cagr, sharpe = indices(returns)
        annual_ci = np.quantile(cagr - base_cagr, [.025, .975])
        sharpe_ci = np.quantile(sharpe - base_sharpe, [.025, .975])
        months = returns.index.to_period("M")
        monthly = (np.log1p(returns) - np.log1p(baseline)).groupby(months).sum()
        best = monthly.idxmax()
        control = returns.where(months != best, baseline)
        rows.append({"case": case.key, "condition": "common_start_2022_cost5", "CI_block_days": block,
                     "cagr_delta_lower": annual_ci[0], "cagr_delta_upper": annual_ci[1],
                     "sharpe_delta_lower": sharpe_ci[0], "sharpe_delta_upper": sharpe_ci[1],
                     "months_with_difference": int(monthly.abs().gt(1e-10).sum()),
                     "largest_delta_month": str(best), "largest_delta_month_return": np.expm1(monthly[best]),
                     "cagr_delta_excluding_best_month": np.expm1(np.log1p(control).mean() * 252) - base_annual})
    pd.DataFrame(rows).to_csv(OUT / "rebound_increment_checks.csv", index=False)


def main():
    prices = read_prices()
    study = BlendStudy(prices, load_rotation_state(ROOT / "data" / "rotation_state.json"))
    baseline_targets, base = study.run(study.triggers.weights(BASE))
    raw = pd.read_csv(OUT / "metrics.csv")
    values, act = [], []
    for label, center, rule in schedules():
        w = study.triggers.weights(rule)
        targets, ledger = study.run(w)
        center_drawdown, center_move = {3: (.03, .01), 5: (.05, .02), 10: (.05, .03)}[center]
        selected = (rule.days == center and rule.prior_drawdown == center_drawdown and rule.weight == .75
                    and rule.rebound == center_move)
        rows = metrics(ledger, rule.key)
        if selected:
            expected = raw.loc[raw.case.eq(rule.key), ["annual", "sharpe", "drawdown", "annual_turnover"]]
            actual = pd.DataFrame(rows)[expected.columns]
            np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=0)
        values.extend({"neighborhood": label, **asdict(rule), **row} for row in rows)
        obs = target_observations(w, targets, baseline_targets, prices.index)
        act.extend({"neighborhood": label, **asdict(rule), **row} for row in activation_stats(obs, rule.key))
    frame = pd.DataFrame(values)
    frame.to_csv(OUT / "rebound_fine.csv", index=False)
    pd.DataFrame(act).to_csv(OUT / "rebound_fine_activation.csv", index=False)
    details = []
    for label, rule in test_cases().items():
        weights = study.triggers.weights(rule)
        t, r = study.run(weights)
        trials = target_observations(weights, t, baseline_targets, prices.index)
        for row in trials.loc["2018":].itertuples():
            if not row.holdings_changed:
                continue
            s = study.study.risk
            added = t.loc[row.Index, s].gt(1e-10) & ~baseline_targets.loc[row.Index, s].gt(1e-10)
            removed = baseline_targets.loc[row.Index, s].gt(1e-10) & ~t.loc[row.Index, s].gt(1e-10)
            details.append({"label": label, "case": rule.key, "signal_date": row.Index, "execution_date": row.execution_date,
                            "fast_weight": row.fast_weight, "added": ",".join(s[added]), "removed": ",".join(s[removed])})
        differences = (1 + r.series()).div(1 + base.series()) - 1
        differences.rename(label).to_csv(OUT / f"{label}_daily_excess.csv", index_label="date")
    pd.DataFrame(details).to_csv(OUT / "rebound_75pct_changed_holds.csv", index=False)
    common_start_checks()
    print(f"{len(frame) // 18} neighborhood configurations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics-only", action="store_true")
    if parser.parse_args().diagnostics_only:
        common_start_checks()
    else:
        main()
