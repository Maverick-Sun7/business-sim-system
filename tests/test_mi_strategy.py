import unittest

from sim.bot_mi_strategy import (
    leader_mi_preference, mi_city_pressure_bids, mi_expansion_bids,
    prefer_leading_mi, realized_mi_capture,
)
from sim.bot_market_forecast import forecast_market_sales


class MIStrategyTests(unittest.TestCase):
    def test_city_contribution_keeps_50m_and_100m_pressure_bids(self):
        cities = {0: dict(unit_margin=20000, target_units=20000, agents=7,
                          rival_peak=0, rival_total=0, marketing=0)}
        amounts = [bid[0] for bid in mi_city_pressure_bids(cities, 300_000_000)]
        self.assertIn(50_000_000, amounts)
        self.assertIn(100_000_000, amounts)
        self.assertIn(200_000_000, amounts)

    def test_live_rival_funding_and_agents_change_overbid_amount(self):
        def bids(agents, total):
            return mi_city_pressure_bids({0: dict(unit_margin=1, target_units=1,
                agents=agents, rival_peak=100_000_000, rival_total=total)}, 1_000_000_000)
        first = bids(1, 200_000_000)
        self.assertTrue(any(abs(bid[0] - 200_000_000 * 1.20 / 1.1) < .01 for bid in first))
        self.assertGreater(max(b[0] for b in bids(1, 400_000_000)), max(b[0] for b in first))
        self.assertLess(max(b[0] for b in bids(7, 200_000_000)), max(b[0] for b in first))

    def test_city_pressure_is_affordable_and_supports_multiple_cities(self):
        cities = {i: dict(unit_margin=10000*(i+1), target_units=20000,
                          agents=2, rival_peak=100_000_000, rival_total=200_000_000)
                  for i in range(3)}
        bids = mi_city_pressure_bids(cities, 75_000_000)
        self.assertTrue(any(len(bid) == 2 for bid in bids))
        self.assertTrue(all(sum(bid.values()) <= 75_000_000.01 for bid in bids))
        self.assertEqual({next(iter(b)) for b in bids if len(b) == 1}, {0, 1, 2})
        self.assertEqual(mi_city_pressure_bids(cities, 0), [])
        self.assertEqual(mi_city_pressure_bids({0: dict(unit_margin=-1, target_units=1000, agents=1)}, 10000), [])

    def test_real_cpi_keeps_rewarding_mi_far_above_legacy_cap(self):
        def cpi(marketing, agents=1):
            return forecast_market_sales(
                players=[dict(company_id=i, available=1_000_000, ma_index=0, qi_index=0,
                              cities={'A': dict(agents=agents if i == 1 else 1,
                                                marketing=marketing if i == 1 else 4_000_000,
                                                price=4500)}) for i in (1, 2)],
                markets=[dict(city='A', market_size=100_000, max_price=5000, base_average_price=4500)],
                ma_large_threshold=800, price_power=8,
            )['companies'][1]['breakdown']['A']['mi_cpi']
        self.assertGreater(cpi(100_000_000), cpi(10_000_000))
        self.assertGreater(cpi(100_000_000, agents=7), cpi(100_000_000, agents=1))

    def test_search_has_no_fixed_multiple_or_cash_percentage_limit(self):
        for strength in (0., 1.):
            bids = mi_expansion_bids({0: 1000., 1: 2000.}, {}, 1_000_000., strength)
            for focus in ((0, 1), (0,), (1,)):
                amounts = [ratio * sum({0: 1000., 1: 2000.}[i] for i in cities)
                           for ratio, cities in bids if cities == focus]
                self.assertAlmostEqual(max(amounts), 1_000_000.)
            self.assertTrue(any(ratio > 48 for ratio, _ in bids))
            self.assertTrue(all(ratio * sum({0: 1000., 1: 2000.}[i] for i in focus)
                                <= 1_000_000.001 for ratio, focus in bids))

    def test_budget_and_kds_changes_scale_bids_without_capping(self):
        for scale in (1., 100., 10_000.):
            bids = mi_expansion_bids({0: 1000. * scale}, {0: 100.}, 200_000. * scale)
            self.assertIn((108., (0,)), bids)
            self.assertAlmostEqual(max(r for r, _ in bids), 200.)
        self.assertEqual(mi_expansion_bids({0: 0}, {}, 1000), [])
        self.assertEqual(mi_expansion_bids({0: 100}, {}, 0), [])

    def test_leader_preference_uses_true_rank_and_material_advantage(self):
        rows = [dict(id=3, net_assets=200), dict(id=8, net_assets=180), dict(id=1, net_assets=100)]
        self.assertEqual(leader_mi_preference(3, rows, 100, 200), 1.)
        self.assertGreater(leader_mi_preference(8, rows, 100, 180), 0.)
        self.assertEqual(leader_mi_preference(1, rows, 100, 1000), 0.)
        self.assertEqual(leader_mi_preference(3, rows, 100, 110), 0.)
        self.assertEqual(leader_mi_preference(3, [], 100, 200), 0.)

    def test_mi_preference_preserves_profit_and_survival(self):
        selected = dict(predicted_profit=100, risk_profit=80, mi_capture=10, first_place_gap=50)
        efficient = dict(predicted_profit=99, risk_profit=70, mi_capture=30, first_place_gap=49)
        ruinous = dict(predicted_profit=97, risk_profit=10, mi_capture=500, first_place_gap=47)
        risky = dict(predicted_profit=100, risk_profit=-1, mi_capture=1000, first_place_gap=50)
        self.assertIs(prefer_leading_mi(selected, [ruinous, risky, efficient], 1), efficient)
        self.assertIs(prefer_leading_mi(selected, [efficient], 0), selected)
        self.assertIs(prefer_leading_mi(selected, [efficient], .1), selected)
        loss = dict(predicted_profit=-100, risk_profit=-100, mi_capture=0)
        self.assertIs(prefer_leading_mi(loss, [efficient], 1), loss)

    def test_cannot_sacrifice_first_place_to_mi_bias(self):
        selected = dict(predicted_profit=100, risk_profit=80, mi_capture=10, first_place_gap=1)
        overtaken = dict(predicted_profit=99, risk_profit=80, mi_capture=100, first_place_gap=-.1)
        self.assertIs(prefer_leading_mi(selected, [overtaken], 1), selected)

    def test_capture_counts_shipped_investment_sales_not_excess_cpi_or_price_sales(self):
        forecast = dict(
            breakdown={'A': dict(mi_cpi=20, ma_cpi=10, qi_cpi=10, total_cpi=50)},
            primary={'A': 100}, secondary_by_category={'A': dict(investment=100, price=10000)},
            sold_units={'A': 200},
        )
        self.assertEqual(realized_mi_capture(forecast), 90)
        forecast['sold_units']['A'] = 3
        self.assertEqual(realized_mi_capture(forecast), 3)
        forecast['breakdown']['A']['mi_cpi'] = 0
        self.assertEqual(realized_mi_capture(forecast), 0)


if __name__ == '__main__':
    unittest.main()
