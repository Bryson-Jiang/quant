"""Cases where availability or corporate actions can change the research signal."""
import unittest

import numpy as np
import pandas as pd

from etf_rotation.etf_factors import (announced_premium, funding_change, lagged_share_growth,
                                      trend_consistency, volume_confirmation)


class ResearchFactorsTests(unittest.TestCase):
    def test_disclosed_nav_is_delayed_and_tied_to_valuation_date(self):
        days = pd.bdate_range('2024-01-01', periods=9)
        price = pd.Series([1., 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8], index=days)
        nav = pd.DataFrame({'nav_date':['20240102','20240102','20240101','20240105'],
                            'ann_date':['20240103','20240105','20240104','20240105'],
                            'unit_nav':[1., .9, .4, 1.4]})
        result = announced_premium(price, nav, max_age=3)
        self.assertTrue(result.premium.iloc[:3].isna().all())
        self.assertAlmostEqual(result.premium.iloc[3], .10)
        self.assertAlmostEqual(result.premium.iloc[4], .10)
        self.assertAlmostEqual(result.premium.iloc[5], 0.)
        self.assertEqual(result.nav_date.iloc[5], days[4])
        self.assertTrue(pd.isna(result.premium.iloc[8]))

    def test_revision_enters_only_after_disclosure(self):
        days = pd.bdate_range('2024-01-01', periods=8)
        price = pd.Series(1.1, index=days)
        nav = pd.DataFrame({'nav_date':['20240102','20240102'], 'ann_date':['20240103','20240105'],
                            'unit_nav':[1., 1.1]})
        result = announced_premium(price, nav)
        prefix = announced_premium(price.iloc[:5], nav.iloc[:1])
        pd.testing.assert_frame_equal(result.iloc[:5], prefix)
        self.assertAlmostEqual(result.premium.iloc[5], 0.)
        self.assertEqual(result.ann_date.iloc[5], days[4])

    def test_share_window_lags_and_drops_a_unit_break(self):
        days = pd.bdate_range('2024-01-01', periods=40)
        shares = pd.DataFrame({'A':1000*np.exp(.01*np.arange(len(days)))}, index=days)
        adj = pd.DataFrame(1., index=days, columns=shares.columns)
        shares.loc[days[16]:] *= 2
        adj.loc[days[16]:] *= 2
        result = lagged_share_growth(shares, adj, window=5, lag=2).A
        self.assertAlmostEqual(result.iloc[7], .05)
        self.assertAlmostEqual(result.iloc[17], .05)
        self.assertTrue(result.iloc[18:23].isna().all())
        self.assertAlmostEqual(result.iloc[23], .05)
        changed = shares.copy()
        changed.iloc[28:] *= 4
        pd.testing.assert_series_equal(result.iloc[:30], lagged_share_growth(changed, adj, 5, 2).A.iloc[:30])

    def test_amount_imbalance_controls_for_direction_and_missing_quotes(self):
        days = pd.bdate_range('2024-01-01', periods=8)
        price = pd.DataFrame({'A':[10.,11.,12.,13.,12.,13.,12.,13.]}, index=days)
        amount = pd.DataFrame({'A':[1.,1.,1.,1.,1.,3.,1.,3.]}, index=days)
        result = volume_confirmation(price, amount, window=2, reference=3)
        self.assertAlmostEqual(trend_consistency(price, 2).iloc[5, 0], 0.)
        self.assertAlmostEqual(result.iloc[5, 0], .5)
        price.iloc[5] = np.nan
        self.assertTrue(pd.isna(volume_confirmation(price, amount, 2, 3).iloc[6, 0]))

    def test_funding_change_excludes_same_session(self):
        rate = pd.Series([2., 2., 2.1, 2.4, 2.3])
        observed = funding_change(rate, window=2, lag=1)
        self.assertAlmostEqual(observed.iloc[3], .10)
        self.assertAlmostEqual(observed.iloc[4], .40)


if __name__ == '__main__':
    unittest.main()
