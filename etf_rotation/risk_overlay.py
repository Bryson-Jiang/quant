"""Close-based risk models for research on the CL120 portfolio."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .risk_strategy import BOND


COMMODITIES = frozenset({'518880', '159980', '159985'})


@dataclass(frozen=True)
class ExitRule:
    kind: str
    threshold: float
    fraction: float = .50
    activation_gain: float = 0.
    minimum_pullback: float = 0.

    def trigger_ratio(self, close, entry, high, prior_daily_vol):
        """A ratio crossing 1.0 triggers at the close, for an order on a later date."""
        gain = close / entry - 1
        if self.kind == 'loss':
            return -gain / self.threshold
        if self.kind == 'profit':
            return gain / self.threshold
        drawdown = 1 - close / high
        if self.kind == 'profit_giveback':
            peak_gain = high / entry - 1
            eligible = (peak_gain > 0) & (peak_gain >= self.activation_gain) & (drawdown >= self.minimum_pullback)
            giveback = np.divide(peak_gain-gain, peak_gain, out=np.full_like(peak_gain, np.nan, dtype=float),
                                 where=eligible)
            return giveback / self.threshold
        if self.kind == 'vol_trail':
            limit = np.clip(self.threshold * prior_daily_vol * np.sqrt(5), .025, .12)
            return drawdown / limit
        if self.kind in ('trail', 'lock_gain'):
            armed = high / entry - 1 >= self.activation_gain
            return np.where(armed, drawdown / self.threshold, np.nan)
        raise ValueError(f'Unknown exit rule {self.kind}')


@dataclass(frozen=True)
class StyleRule:
    equity_weight: float = 1.
    commodity_weight: float = 1.
    equity_vol: float | None = None
    commodity_vol: float | None = None
    bond_vol: float | None = None
    equity_slots: int | None = None
    use_qualified_commodity: bool = False
    fast_account_vol: float | None = None


class RiskForecast:
    """Sample covariance on jointly observed returns known through the decision close."""

    def __init__(self, prices: pd.DataFrame, window: int = 60):
        self.columns = prices.columns
        self.window = window
        self.bond = prices.columns.get_loc(BOND)
        self.commodity = prices.columns.isin(COMMODITIES)
        self.equity = ~self.commodity & (prices.columns != BOND)
        self.risky = self.commodity | self.equity
        self.daily_returns = prices.pct_change(fill_method=None).to_numpy(dtype=float)
        self.matrices: dict[tuple, np.ndarray | None] = {}

    def covariance(self, day: int, active: np.ndarray, window: int | None = None):
        window = self.window if window is None else window
        indices = tuple(np.flatnonzero(active))
        key = day, indices, window
        if key not in self.matrices:
            history = self.daily_returns[max(0, day-window+1):day+1, indices]
            usable = history[np.isfinite(history).all(axis=1)]
            self.matrices[key] = (np.atleast_2d(np.cov(usable, rowvar=False, ddof=1)) * 252
                                  if len(usable) >= max(12, 2*window//3) and indices else None)
        return self.matrices[key]

    def volatility(self, day: int, weights: np.ndarray, window: int | None = None):
        active = weights > 0
        if not active.any():
            return 0.
        covariance = self.covariance(day, active, window)
        if covariance is None:
            return np.nan
        w = weights[active]
        return float(np.sqrt(max(w @ covariance @ w, 0.)))

    def allocation_risk(self, day: int, weights: np.ndarray) -> np.ndarray:
        """Euler shares of portfolio variance, signed and indexed by the portfolio columns."""
        active = weights > 0
        total = np.zeros_like(weights)
        if active.any():
            covariance = self.covariance(day, active)
            if covariance is None:
                return np.full_like(weights, np.nan)
            w = weights[active]
            variance = float(w @ covariance @ w)
            if variance > 1e-16:
                total[active] = w * (covariance @ w) / variance
        return total

    def bond_ceiling(self, day: int, budget: float | None) -> float:
        if budget is None:
            return 1.
        standalone = np.zeros(len(self.columns))
        standalone[self.bond] = 1.
        sigma = self.volatility(day, standalone)
        return min(1., budget / sigma) if sigma > 0 else 1.


def fund_defense(weights, released: float, bond: int, bond_allowed: bool, bond_ceiling: float = 1.) -> None:
    if bond_allowed:
        weights[bond] += max(0., min(released, bond_ceiling-weights[bond]))


def apply_style_limits(weights: np.ndarray, day: int, forecast: RiskForecast, rule: StyleRule,
                       bond_allowed: bool, *, fraction: float = 1.) -> np.ndarray:
    """Scale sleeves down to their capital and standalone-risk budgets."""
    target = weights.copy()
    limit = forecast.bond_ceiling(day, rule.bond_vol)
    target[forecast.bond] = min(target[forecast.bond], limit)
    released = 0.
    for mask, w_cap, vol_cap in ((forecast.equity, rule.equity_weight, rule.equity_vol),
                                  (forecast.commodity, rule.commodity_weight, rule.commodity_vol)):
        group = np.where(mask, target, 0.)
        weight = group.sum()
        if weight <= 0:
            continue
        scale = min(fraction, w_cap/weight)
        if vol_cap is not None:
            sigma = forecast.volatility(day, group)
            if sigma > 0:
                scale = min(scale, vol_cap/sigma)
        released += weight * (1 - scale)
        target[mask] *= scale
    fund_defense(target, released, forecast.bond, bond_allowed, limit)
    if rule.fast_account_vol is not None:
        sigma = forecast.volatility(day, target, window=20)
        if sigma > rule.fast_account_vol:
            target *= rule.fast_account_vol / sigma
    return target
