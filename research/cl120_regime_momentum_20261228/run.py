"""Replay a market-conditioned 10/20 and 20/40 momentum blend with the original 40-day gate."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from itertools import product

import numpy as np
import pandas as pd

from etf_rotation.backtest import run_backtest
from etf_rotation.mean_reversion import defensive_funding_targets
from etf_rotation.risk_strategy import risk_controlled_signals, risk_score_components
from research_overfitting_audit import simulate

from research.cl120_momentum_20261228.scan import (
    BASE as MOM_BASE, BOND, DEFAULT, END, PERIODS, ROOT, SAT, START, Study, load_rotation_state, metrics, read_prices,
)


OUT = ROOT / "output" / "cl120_regime_momentum_20261228"
PERIOD_BOUNDS = {
    **PERIODS, "2018": ("2018", "2018"), "2020": ("2020", "2020"), "2022": ("2022", "2022"),
    "2024-09反弹": ("2024-09-23", "2024-10-11"), "2026-02初": ("2026-01-29", "2026-02-06"),
}


@dataclass(frozen=True)
class Rule:
    family: str
    days: int = 5
    prior_drawdown: float = .05
    rebound: float = .02
    z: float = .5
    weight: float = .5

    @property
    def key(self):
        if self.family == "fixed":
            return f"fixed_{self.weight:.6g}"
        labels = [self.family, str(self.days)]
        if self.family != "accel":
            labels += [f"dd{100 * self.prior_drawdown:g}", f"r{100 * self.rebound:g}"]
        if self.family != "rebound":
            labels += [f"z{self.z:g}"]
        return "_".join([*labels, f"w{self.weight:g}"])


BASE = Rule("fixed", weight=0.)
FIXED_25 = Rule("fixed", weight=.25)
FIXED_50 = Rule("fixed", weight=.5)
FAST = Rule("fixed", weight=1.)
REBOUND = Rule("rebound")
ACCEL = Rule("accel")
EITHER = Rule("either")
FADE = Rule("fade")
RAMP = Rule("ramp")
BOTH = Rule("both")
REFERENCES = {
    BASE: "默认 20/40",
    FIXED_25: "固定快项 25%",
    FIXED_50: "固定快项 50%",
    FAST: "固定 10/20，40日门槛",
    REBOUND: "反弹时快项 50%",
    ACCEL: "加速时快项 50%",
    EITHER: "任一触发时快项 50%",
    FADE: "任一触发，退一周半权",
    RAMP: "随强度渐进加权",
    BOTH: "两条件同时触发",
}


def rule_grid():
    rules = dict.fromkeys(REFERENCES)
    for n, dd, rebound, weight in product((3, 5, 10), (.03, .05, .08), (.01, .02, .03), (.25, .5, .75)):
        rules.setdefault(Rule("rebound", n, dd, rebound, weight=weight))
    for n, z, weight in product((3, 5, 10), (.25, .5, 1.), (.25, .5, .75)):
        rules.setdefault(Rule("accel", n, z=z, weight=weight))
    pairs = ((.03, .01), (.05, .02), (.08, .03))
    for n, (dd, rebound), z, weight in product((3, 5, 10), pairs, (.25, .5, 1.), (.25, .5, .75)):
        rules.setdefault(Rule("either", n, dd, rebound, z, weight))
    for family, n, weight in product(("fade", "ramp", "both"), (3, 5, 10), (.25, .5, .75)):
        rules.setdefault(Rule(family, n, weight=weight))
    return list(rules)


class Triggers:
    def __init__(self, close, signal_days):
        self.days = signal_days
        self.close = close
        self.prior_high = close.rolling(40, min_periods=40).max()
        self.above10 = close.gt(close.rolling(10).mean())
        self.uptrend = close.gt(close.rolling(40).mean()) & close.gt(close.shift(20))
        self.daily_vol = np.log(close / close.shift()).rolling(60).std()
        self.features = {}

    def feature_table(self, k):
        if k not in self.features:
            older = self.close.shift(k)
            rebound = self.close / older - 1
            prior_dd = 1 - older / self.prior_high.shift(k)
            past = np.log(older / self.close.shift(20))
            acceleration = np.log1p(rebound) - past * k / (20 - k)
            scale = self.daily_vol.shift(k) * np.sqrt(k + k * k / (20 - k))
            z = acceleration / scale.where(scale > 1e-12)
            self.features[k] = pd.DataFrame({"rebound": rebound, "prior_dd": prior_dd, "accel_z": z,
                                             "above10": self.above10, "uptrend": self.uptrend}).loc[self.days]
        return self.features[k]

    def components(self, rule):
        f = self.feature_table(rule.days)
        recovery = np.minimum(f.prior_dd / rule.prior_drawdown, f.rebound / rule.rebound)
        recovery = recovery.where(f.above10, 0.).fillna(0.)
        acceleration = (f.accel_z / rule.z).where(f.uptrend & f.rebound.gt(0), 0.).fillna(0.)
        return recovery, acceleration

    def weights(self, rule, *, active_from=None):
        if rule.family == "fixed":
            weight = pd.Series(rule.weight, index=self.days, name="fast_weight")
            return weight if active_from is None else weight.where(weight.index >= pd.Timestamp(active_from), 0.)
        recovery, acceleration = self.components(rule)
        rebound = recovery.ge(1.)
        accel = acceleration.ge(1.)
        if rule.family == "rebound":
            scale = rebound
        elif rule.family == "accel":
            scale = accel
        elif rule.family == "both":
            scale = rebound & accel
        elif rule.family == "ramp":
            scale = (np.maximum(recovery, acceleration) - .5).clip(0, 1)
        else:
            scale = (rebound | accel).astype(float)
        if active_from is not None:
            scale = scale.where(scale.index >= pd.Timestamp(active_from), 0.)
        if rule.family == "fade":
            scale = np.maximum(scale, .5 * scale.shift(fill_value=0.))
        return (rule.weight * scale).rename("fast_weight")


class BlendStudy:
    def __init__(self, prices, state):
        self.study = Study(prices, state)
        s = self.study
        self.triggers = Triggers(prices["510300"], s.decisions)
        self.slow = .5 * s.momentum(20) + .5 * s.momentum(40)
        fast = (.5 * s.momentum(10) + .5 * s.momentum(20)).where(s.momentum(40).notna())
        self.difference = fast.fillna(self.slow) - self.slow

    def score(self, weight):
        w = weight.reindex(self.study.core.index, fill_value=0)
        mixed = self.slow + self.difference.mul(w, axis=0)
        s = self.study
        return risk_score_components(mixed, mixed, s.vol, DEFAULT, s.reversion)["score"]

    def run(self, weight, delay=0):
        s = self.study
        assert weight.index.equals(s.decisions) and weight.between(0, 1).all()
        score = self.score(weight)
        core = s.engine.signals(DEFAULT, eligibility_mask=s.ivol, score_override=score)
        active = core[s.risk].gt(1e-10)
        gate = s.momentum(40).loc[core.index, s.risk].gt(0)
        assert not (active & ~gate).to_numpy().any()
        full = core.copy()
        cash = (1 - full.sum(axis=1)).clip(lower=0)
        sleeve = (cash + full[BOND]).clip(upper=s.satellite_weight).where(s.satellite.loc[full.index, "active"], 0.)
        full[BOND] -= (sleeve - cash).clip(lower=0)
        full[SAT] = sleeve
        return full, simulate(s.prices, full, START, extra_delay=delay)

    def validate(self, references):
        s = self.study
        base = references[BASE]
        s.validate(*base)
        expected = pd.read_csv(ROOT / "research" / "cl120_momentum_20261228" / "default_returns.csv",
                               index_col="date", parse_dates=True).base
        np.testing.assert_allclose(base[1].series(), expected, rtol=0, atol=2e-14)
        default_score = s.score(MOM_BASE, DEFAULT)
        for rule in (REBOUND, ACCEL, EITHER, FADE, RAMP):
            weight = self.triggers.weights(rule)
            overlay = self.score(weight) - default_score
            core = risk_controlled_signals(s.core, DEFAULT, score_overlay=overlay, eligibility_mask=s.ivol)
            full = defensive_funding_targets(s.prices, core, s.satellite, SAT, s.satellite_weight)
            expected_full, ledger = references[rule]
            pd.testing.assert_frame_equal(full, expected_full, atol=2e-14, rtol=0)
            replay = run_backtest(s.prices, full, START, END)
            np.testing.assert_allclose(ledger.returns, replay.equity.daily_return, atol=2e-14, rtol=0)
        cut = "2024-12-27"
        early = BlendStudy(s.prices.loc[:cut], s.state)
        modified = s.prices.copy()
        future = modified.index > pd.Timestamp(cut)
        shocks = np.random.default_rng(123).lognormal(0., .03, size=(future.sum(), modified.shape[1]))
        modified.loc[future] *= shocks
        perturbed = BlendStudy(modified, s.state)
        for rule in (REBOUND, ACCEL, EITHER, FADE, RAMP):
            weight = self.triggers.weights(rule)
            for comparison in (early, perturbed):
                a = comparison.triggers.weights(rule)
                pd.testing.assert_series_equal(a.loc[:cut], weight.loc[:cut])
                full, ledger = comparison.run(a)
                targets, expected_ledger = references[rule]
                pd.testing.assert_frame_equal(full.loc[:cut], targets.loc[:cut])
                np.testing.assert_allclose(ledger.series().loc[:cut], expected_ledger.series().loc[:cut], atol=2e-14)


def target_observations(weight, full, base, civil_days):
    next_dates = civil_days.searchsorted(weight.index, side="right")
    executable = next_dates < len(civil_days)
    target_delta = (full - base).abs()
    risk = full.columns.drop([BOND, SAT])
    risk_changed = full[risk].gt(1e-10).ne(base[risk].gt(1e-10)).any(axis=1)
    # Group the realized next-close executions using the signal date for all cases.
    return pd.DataFrame({"execution_date": civil_days[next_dates[executable]], "fast_weight": weight[executable],
                         "holdings_changed": risk_changed[executable],
                         "weights_changed": target_delta.sum(axis=1)[executable].gt(1e-9)})


def activation_stats(obs, key):
    rows = []
    for period, (left, right) in PERIODS.items():
        cut = obs.loc[left:right]
        a = cut.fast_weight.gt(0)
        rows.append({"case": key, "period": period, "signals": len(cut), "active_signals": int(a.sum()),
                     "activation_share": a.mean(), "fast_weight_mean": cut.fast_weight.mean(),
                     "changed_sets": int(cut.holdings_changed.sum()),
                     "activated_changed_sets": int((a & cut.holdings_changed).sum()),
                     "after_active_changed_sets": int((~a & cut.holdings_changed).sum()),
                     "weights_changed": int(cut.weights_changed.sum())})
    return rows


def event_replay(references, observations, prices):
    all_events, all_risk = [], []
    base_t, base = references[BASE]
    market = prices["510300"]
    base_returns = base.series()
    for rule, (target, ledger) in references.items():
        trial = observations[rule]
        returns = ledger.series()
        records = list(trial.loc[trial.execution_date.isin(ledger.dates)].itertuples())
        commodity = pd.DataFrame(ledger.weights, index=ledger.dates,
                                 columns=prices.columns)[["518880", "159980", "159985"]].sum(axis=1)
        for left, right in zip(records, records[1:]):
            execute = left.execution_date
            following = right.execution_date
            # Intraperiod performance from execution close to next execution close.
            # Include fees on its own execution date and include market P&L (but not the next trade's fee) on the next one.
            opening = ledger.dates.get_loc(execute)
            ending = ledger.dates.get_loc(following)
            own_pnl = ((1 - ledger.turnover[opening] * .0005) *
                       (1 + ledger.gross[opening + 1:ending + 1]).prod() - 1)
            base_pnl = ((1 - base.turnover[opening] * .0005) *
                        (1 + base.gross[opening + 1:ending + 1]).prod() - 1)
            risk = target.columns.drop([SAT, BOND])
            new = list(risk[target.loc[left.Index, risk].gt(1e-10) & ~base_t.loc[left.Index, risk].gt(1e-10)])
            old = list(risk[~target.loc[left.Index, risk].gt(1e-10) & base_t.loc[left.Index, risk].gt(1e-10)])
            all_events.append({"case": rule.key, "signal": left.Index, "execution": execute, "next_execution": following,
                               "fast_weight": left.fast_weight, "net_return": own_pnl,
                               "default_return": base_pnl, "delta": own_pnl - base_pnl,
                               "market_return": market.at[following] / market.at[execute] - 1,
                               "turnover": ledger.turnover[opening], "default_turnover": base.turnover[opening],
                               "added": ",".join(new), "replaced": ",".join(old)})
        for period, (left, right) in PERIOD_BOUNDS.items():
            net = returns.loc[left:right]
            nav = (1 + net).cumprod()
            mdd = (nav / nav.cummax().clip(lower=1.) - 1).min()
            es = net[net.le(net.quantile(.05))].mean()
            all_risk.append({"case": rule.key, "period": period, "days": len(net),
                             "total_return": nav.iloc[-1] - 1, "max_drawdown": mdd, "tail_mean": es,
                             "worst_day": net.min(), "worst_day_date": net.idxmin(),
                             "turnover_sum": ledger.turnover[ledger.dates.isin(net.index)].sum(),
                             "base_return": (1 + base_returns.loc[net.index]).prod() - 1,
                             "mean_commodity_weight": commodity.loc[net.index].mean()})
    return pd.DataFrame(all_events), pd.DataFrame(all_risk)


def same_start_validation(blend, rules, summary, base):
    trial = summary[summary.cost_bps.eq(10)].set_index(["period", "case"])
    by_key = {rule.key: rule for rule in rules}
    checks, selections = [], []
    for train, active_from, checks_on in (("2018–21", "2022-01-01", ("2022–24", "2025+")),
                                           ("2022–24", "2025-01-01", ("2025+",))):
        stats = trial.xs(train)
        default = stats.loc[BASE.key]
        for family in ("rebound", "accel", "either", "fade", "ramp", "all_dynamic"):
            candidates = [r.key for r in rules if r.family != "fixed" and (family == "all_dynamic" or r.family == family)]
            frame = stats.loc[candidates]
            for method in ("sharpe", "sharpe_risk_turnover"):
                q = frame
                if method == "sharpe_risk_turnover":
                    q = q[q.drawdown.ge(default.drawdown - .005) &
                          q.annual_turnover.le(default.annual_turnover * 1.05)]
                chosen = q.sharpe.idxmax() if len(q) else BASE.key
                selected = by_key[chosen]
                weight = blend.triggers.weights(selected, active_from=active_from)
                full, ledger = blend.run(weight)
                # Until a qualifying post-cutoff signal can execute, all paths must share the same real holdings.
                np.testing.assert_allclose(base[1].weights[ledger.dates < pd.Timestamp(active_from)],
                                           ledger.weights[ledger.dates < pd.Timestamp(active_from)], atol=2e-14)
                pd.testing.assert_frame_equal(base[0].loc[base[0].index < pd.Timestamp(active_from)],
                                              full.loc[full.index < pd.Timestamp(active_from)])
                chosen_stats = stats.loc[chosen]
                selections.append({"training": train, "family": family, "criterion": method, "case": chosen,
                                   "active_from": active_from, "chosen_sharpe": chosen_stats.sharpe,
                                   "default_sharpe": default.sharpe, "chosen_drawdown": chosen_stats.drawdown,
                                   "default_drawdown": default.drawdown,
                                   "turnover": chosen_stats.annual_turnover, "default_turnover": default.annual_turnover})
                for row in metrics(ledger, chosen):
                    if row["period"] in checks_on:
                        checks.append({"training": train, "family": family, "criterion": method, "active_from": active_from, **row})
    return pd.DataFrame(selections), pd.DataFrame(checks)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = read_prices()
    state = load_rotation_state(ROOT / "data" / "rotation_state.json")
    blend = BlendStudy(source, state)
    rules = rule_grid()
    targets_base, ledger_base = blend.run(blend.triggers.weights(BASE))
    validation = {BASE: (targets_base, ledger_base)}
    observations, population, activations, references, ranges = {}, [], [], {}, {}
    ledgers = {}
    for idx, rule in enumerate(rules, 1):
        weight = blend.triggers.weights(rule)
        fingerprint = hashlib.sha256(weight.to_numpy().tobytes()).hexdigest()[:16]
        if fingerprint not in ledgers:
            ledgers[fingerprint] = blend.run(weight)
        full, ledger = ledgers[fingerprint]
        obs = target_observations(weight, full, targets_base, source.index)
        population.extend(metrics(ledger, rule.key))
        activations.extend(activation_stats(obs, rule.key))
        ranges[rule.key] = fingerprint
        if rule in REFERENCES:
            references[rule] = full, ledger
            observations[rule] = obs
        if idx % 60 == 0 or idx == len(rules):
            print(f"{idx}/{len(rules)} cases", flush=True)
    validation.update({case: references[case] for case in (REBOUND, ACCEL, EITHER, FADE, RAMP)})
    blend.validate(validation)

    # A static reference fitted only to the average fast weight in the first training block.
    controls, timing, sensitivity, matched_comparisons = [], {}, [], []
    for rule, (full, ledger) in references.copy().items():
        if rule.family != "fixed":
            avg = observations[rule].loc["2018":"2021", "fast_weight"].mean()
            match = Rule("fixed", weight=avg)
            match_weight = blend.triggers.weights(match)
            matched_targets, matched = blend.run(match_weight)
            population.extend(metrics(matched, match.key))
            controls.append({"dynamic": rule.key, "matched": match.key, "fit_period": "2018–21", "weight": avg})
            timing[match] = matched_targets, matched
            # Evaluate timing against a fixed exposure learned before the comparison starts,
            # with both portfolios adopting after 2022 and sharing the previous holdings.
            active_from = "2022-01-01"
            for candidate, mode in ((rule, "dynamic"), (match, "fixed"), (BASE, "default")):
                switched, account = blend.run(blend.triggers.weights(candidate, active_from=active_from))
                before = switched.index < pd.Timestamp(active_from)
                pd.testing.assert_frame_equal(switched.loc[before], targets_base.loc[before])
                matched_comparisons.extend({"family_case": rule.key, "mode": mode, **row}
                                           for row in metrics(account, candidate.key)
                                           if row["period"] in {"2022+", "2022–24", "2025+"})
        if rule in {BASE, FIXED_25, REBOUND, ACCEL, EITHER, FADE, RAMP}:
            _, stress = blend.run(blend.triggers.weights(rule), delay=1)
            sensitivity.extend(metrics(stress, rule.key, delay=1))
    references.update(timing)

    case_rows = [{**asdict(r), "case": r.key, "label": REFERENCES.get(r, ""), "weight_path": ranges[r.key]}
                 for r in rules]
    case_rows.extend({**asdict(r), "case": r.key, "label": "训期等平均快权重", "weight_path": ""} for r in timing)
    definitions = pd.DataFrame(case_rows).drop_duplicates("case", keep="first")
    summary = pd.DataFrame(population).drop_duplicates(["case", "period", "cost_bps"], keep="first")
    summary.to_csv(OUT / "metrics.csv", index=False)
    definitions.to_csv(OUT / "cases.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(activations).to_csv(OUT / "activation.csv", index=False)
    pd.DataFrame(controls).to_csv(OUT / "matched_weight.csv", index=False)
    pd.DataFrame(matched_comparisons).to_csv(OUT / "matched_time_test.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(OUT / "delayed_execution.csv", index=False)
    daily = pd.DataFrame({r.key: v[1].series() for r, v in references.items()})
    daily.to_csv(OUT / "reference_daily.csv", index_label="date")
    # Retain one series per fixed full-history path for paired inference over the grid.
    all_returns = {digest: state[1].returns for digest, state in ledgers.items()}
    pd.DataFrame(all_returns, index=ledger_base.dates).to_csv(OUT / "path_daily.csv", index_label="date")
    exec_and_risk = {r: v for r, v in references.items() if r in observations}
    events, tails = event_replay(exec_and_risk, observations, source)
    events.to_csv(OUT / "weekly_events.csv", index=False)
    tails.to_csv(OUT / "stress_periods.csv", index=False)
    stages, tests = same_start_validation(blend, rules, summary, validation[BASE])
    stages.to_csv(OUT / "time_selections.csv", index=False)
    tests.to_csv(OUT / "time_test.csv", index=False)
    manifest = {"end": END.isoformat(), "start": START.isoformat(), "symbol": "510300",
                "risk_config": asdict(DEFAULT), "cases_before_matches": len(rules), "unique_weight_paths": len(ledgers),
                "periods": PERIODS, "time_screen_cost_bps": 10, "unchanged_gate": "positive_40d_momentum",
                "rebound": {"prior_drawdown_high_days": 40, "confirmation_ma": 10},
                "accel": {"prior_annualization_not_used": True, "momentum": 20, "trend": 40,
                          "prior_volatility_window": 60, "normalize_by_prior_daily_volatility": True},
                "validation": "production targets and daily proceeds, cutoff replay, future shocks and common starting positions"}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Verified {len(rules)} cases, {len(ledgers)} distinct signal-weight paths", flush=True)


if __name__ == "__main__":
    main()
