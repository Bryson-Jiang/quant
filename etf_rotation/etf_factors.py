"""ETF research factors with explicit price, unit-count and disclosure timing."""
from __future__ import annotations

from math import ceil

import numpy as np
import pandas as pd

from .extended_factors import short_move_z


def trend_consistency(prices: pd.DataFrame, window: int = 40) -> pd.DataFrame:
    """Fraction of up days minus down days over a complete return window."""
    direction = np.sign(prices.pct_change(fill_method=None))
    return direction.rolling(window, min_periods=window).mean()


def volume_confirmation(prices: pd.DataFrame, amount: pd.DataFrame,
                        window: int = 20, reference: int = 60) -> pd.DataFrame:
    """Volume-weighted direction minus equal-weighted direction on the same days."""
    direction = np.sign(prices.pct_change(fill_method=None))
    return _activity_weighted_spread(direction, amount, window, reference)


def _activity_weighted_spread(values: pd.DataFrame, amount: pd.DataFrame,
                              window: int, reference: int) -> pd.DataFrame:
    if not amount.index.equals(values.index) or not amount.columns.equals(values.columns):
        raise ValueError('Trading amounts must align with prices')
    amount = amount.where(amount.gt(0))
    normal = amount.rolling(reference, min_periods=reference).median().shift(1)
    weight = (amount / normal).clip(upper=3).where(values.notna())
    weighted = (values * weight).rolling(window, min_periods=window).sum()
    denominator = weight.rolling(window, min_periods=window).sum()
    return weighted / denominator.where(denominator.gt(0)) - values.rolling(window, min_periods=window).mean()


def activity_weighted_return_spread(prices: pd.DataFrame, amount: pd.DataFrame,
                                    window: int = 20, reference: int = 60) -> pd.DataFrame:
    """Extra return strength after weighting risk-scaled moves by abnormal trading activity."""
    returns = prices.pct_change(fill_method=None)
    scale = returns.rolling(reference, min_periods=reference).std().shift(1)
    values = (returns / scale.where(scale.gt(1e-12))).clip(-3, 3)
    return _activity_weighted_spread(values, amount, window, reference)


def relative_amihud(prices: pd.DataFrame, amount: pd.DataFrame,
                    window: int = 20, reference: int = 120) -> pd.DataFrame:
    """Lower recent absolute return per RMB traded scores higher vs each ETF's own past."""
    if not amount.index.equals(prices.index) or not amount.columns.equals(prices.columns):
        raise ValueError('Trading amounts must align with prices')
    impact = prices.pct_change(fill_method=None).abs() / (amount.where(amount.gt(0)) / 1e6)
    recent = impact.rolling(window, min_periods=window).median()
    past = impact.shift(window).rolling(reference, min_periods=reference).median()
    ratio = past.where(past.gt(0)) / recent.where(recent.gt(0))
    return (np.log(ratio) / np.log(3)).clip(-1, 1)


def relative_activity(activity: pd.DataFrame, window: int = 1, reference: int = 60) -> pd.DataFrame:
    """Compare current average activity to past averages ending before the current window."""
    if min(window, reference) < 1:
        raise ValueError('Activity windows must be positive')
    current = activity.where(activity.gt(0)).rolling(window, min_periods=window).mean()
    past = current.shift(window).rolling(reference, min_periods=reference).median()
    return current / past.where(past.gt(0))


def upside_volume_momentum(prices: pd.DataFrame, activity: pd.DataFrame, window: int = 1,
                           *, smooth: int = 1, threshold_only: bool = False) -> pd.DataFrame:
    """Reward positive volatility-scaled moves only to the extent that activity expands."""
    if not activity.index.equals(prices.index) or not activity.columns.equals(prices.columns):
        raise ValueError('Trading activity must align with prices')
    if smooth < 1:
        raise ValueError('Smoothing window must be positive')
    move = (short_move_z(prices, window) / 2).clip(0, 1)
    ratio = relative_activity(activity, window)
    if threshold_only:
        volume = ratio.ge(1.5).astype(float).where(ratio.notna())
    else:
        volume = (np.log(ratio) / np.log(1.5)).clip(0, 1)
    return (move * volume).rolling(smooth, min_periods=smooth).mean()


def lagged_share_growth(shares: pd.DataFrame, adjustment: pd.DataFrame,
                        window: int = 20, lag: int = 2) -> pd.DataFrame:
    """Log change in ETF shares, with data-availability and structural-break guards.

    The source gives effective dates without historical delivery timestamps. A lag
    is an assumption and should be varied. Missing observation counts are checked
    before short forward carry, and large unit/factor jumps invalidate the window.
    """
    if window < 2 or lag < 1:
        raise ValueError('Share growth requires a multi-day window and positive lag')
    if not shares.index.equals(adjustment.index) or not shares.columns.equals(adjustment.columns):
        raise ValueError('Share counts must align with their fund-adjustment factors')
    shares = shares.where(shares.gt(0) & adjustment.notna())
    recent = shares.ffill(limit=2)
    log_change = np.log(recent).diff()
    adj_change = np.log(adjustment).diff()
    breaks = log_change.abs().ge(np.log(1.4)) | adj_change.abs().ge(np.log(1.1))
    clean = breaks.rolling(window, min_periods=window).sum().eq(0)
    count = shares.notna().rolling(window + 1, min_periods=window + 1).sum()
    value = np.log(recent / recent.shift(window)).where(clean & count.ge(ceil(.8*(window + 1))))
    return value.shift(lag).where(adjustment.notna())


def announced_premium(raw_price: pd.Series, nav: pd.DataFrame, max_age: int = 5) -> pd.DataFrame:
    """Latest released same-valuation-date price/NAV observation as of each signal.

    A release with a date but no time enters on the first trading day strictly
    after that date. A later amendment can affect only signals after its release.
    Price and NAV are from the same old date, not a real-time fair-value estimate.
    """
    if max_age < 1 or not raw_price.index.is_monotonic_increasing or raw_price.index.has_duplicates:
        raise ValueError('Premium requires a sorted trading calendar and positive max age')
    index = raw_price.index
    events = nav[['ann_date', 'nav_date', 'unit_nav']].copy()
    for name in ('ann_date', 'nav_date'):
        events[name] = pd.to_datetime(events[name].astype(str), format='%Y%m%d', errors='coerce')
    events['unit_nav'] = pd.to_numeric(events.unit_nav, errors='coerce')
    valid = events.nav_date.le(events.ann_date) & events.unit_nav.gt(0) & np.isfinite(events.unit_nav)
    events = events.loc[valid].drop_duplicates()
    events = events.loc[~events.duplicated(['nav_date', 'ann_date'], keep=False)]
    events['close'] = events.nav_date.map(raw_price)
    events = events.loc[events['close'].gt(0)].sort_values(['ann_date', 'nav_date'])
    # If a newer valuation is already available, a correction to an older one does not replace it.
    events = events.loc[events.nav_date.eq(events.nav_date.cummax())]
    release_position = index.searchsorted(events.ann_date, side='right')
    events = events.assign(available=release_position)
    events = events.loc[events.available.lt(len(index))].drop_duplicates('available', keep='last')
    events['premium'] = events['close'] / events.unit_nav - 1
    events['quote_position'] = index.get_indexer(events.nav_date)
    known = events.set_index('available')[['premium', 'nav_date', 'ann_date', 'quote_position']]
    known = known.reindex(pd.RangeIndex(len(index))).ffill().set_axis(index)
    age = pd.Series(np.arange(len(index)), index=index) - known.pop('quote_position')
    known['age_sessions'] = age
    known['premium'] = known.premium.where(age.le(max_age) & raw_price.notna())
    return known


def premium_penalty(premium: pd.Series) -> pd.Series:
    typical = premium.rolling(60, min_periods=35).median().shift(1).clip(lower=.02)
    return -((premium - typical) / .06).clip(0, 1)


def funding_change(rate_percent: pd.Series, window: int = 20, lag: int = 1) -> pd.Series:
    """Past change in one-month funding rate in percentage points."""
    if window < 1 or lag < 1:
        raise ValueError('Funding changes need a positive window and observation lag')
    return rate_percent.diff(window).shift(lag)
