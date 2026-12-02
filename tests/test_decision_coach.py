import copy
import unittest

from sim.bot_decision_coach import (
    future_material_exposure, marginal_mi_amounts, rival_response_fields,
    select_response_resilient,
)
from sim.bot_market_forecast import forecast_market_sales
from sim.bots import _profitable_patent_budget


class DecisionCoachTests(unittest.TestCase):
    def test_marginal_mi_has_no_currency_cap_and_narrows_both_sides(self):
        self.assertEqual(marginal_mi_amounts(100_000_000, 500_000_000, 100),
                         [60_000_000, 140_000_000])
        self.assertEqual(marginal_mi_amounts(100_000_000, 500_000_000, 100, 1),
                         [82_000_000, 118_000_000])
        self.assertEqual(marginal_mi_amounts(0, 300, 1000), [300])
        self.assertEqual(marginal_mi_amounts(0, 0, 1000), [])

    def test_counterfactuals_preserve_funding_inventory_and_original_decisions(self):
        rivals = [dict(company_id=i, available=10000, ma_index=1000, qi_index=100,
                       cities={'A': dict(agents=2, price=4900, marketing=1_000_000),
                               'B': dict(agents=1, price=4800, marketing=3_000_000)}) for i in (1, 2, 3)]
        original = copy.deepcopy(rivals)
        own = {'A': dict(agents=1, price=4000, marketing=2_000_000),
               'B': dict(agents=1, price=3500, marketing=0)}
        scenarios = rival_response_fields(rivals, own, {'A': 9000, 'B': 1000}, 1000)
        self.assertEqual([name for name, _ in scenarios], ['follow_price', 'concentrate_mi'])
        self.assertEqual(rivals, original)
        for name, rows in scenarios:
            changed = 0
            for before, after in zip(original, rows):
                changed += before != after
                for key in ('available', 'ma_index', 'qi_index'):
                    self.assertEqual(after[key], before[key])
                self.assertEqual(sum(r['marketing'] for r in before['cities'].values()),
                                 sum(r['marketing'] for r in after['cities'].values()))
                self.assertTrue(all(r['marketing'] >= 0 and r['price'] >= 1000 for r in after['cities'].values()))
                self.assertEqual([r['agents'] for r in before['cities'].values()],
                                 [r['agents'] for r in after['cities'].values()])
            self.assertEqual(changed, 2)

    def test_no_rival_response_in_unopened_cities_or_without_stock(self):
        rivals = [dict(company_id=1, available=0, cities={'A': dict(agents=1, price=4900, marketing=100)}),
                  dict(company_id=2, available=100, cities={'A': dict(agents=0, price=4900, marketing=100)})]
        self.assertEqual(rival_response_fields(rivals, {'A': dict(price=2000)}, {'A': 100}, 1000), [])

    def test_exact_responses_reallocate_demand_and_share_company_stock(self):
        markets = [dict(city=city, market_size=100_000, max_price=5000, base_average_price=4500)
                   for city in ('A', 'B')]
        own_routes = {city: dict(agents=2, price=2500, marketing=1_000_000) for city in ('A', 'B')}
        own = dict(company_id=9, available=60000, ma_index=1000, qi_index=100, cities=own_routes)
        rivals = [dict(company_id=1, available=100000, ma_index=1000, qi_index=100,
                       cities={city: dict(agents=2, price=4900, marketing=1_000_000) for city in ('A', 'B')})]
        params = dict(markets=markets, ma_large_threshold=800, price_power=8)
        baseline = forecast_market_sales(players=[*rivals, own], **params)
        responses = rival_response_fields(rivals, own_routes, {'A': 30000, 'B': 30000}, 1000)
        for name, field in responses:
            result = forecast_market_sales(players=[*field, own], **params)
            for row in result['companies'].values():
                self.assertLessEqual(sum(row['sold_units'].values()), 100000 if row is result['companies'][1] else 60000)
            for city in ('A', 'B'):
                self.assertLessEqual(sum(row['sold_units'][city] for row in result['companies'].values()), 100000)
            if name == 'follow_price':
                self.assertLess(result['companies'][9]['price']['A'], baseline['companies'][9]['price']['A'])

    def test_stability_only_trades_two_percent_profit_and_preserves_first_place(self):
        fragile = dict(predicted_profit=100, response_profit=-40, first_place_gap=10)
        robust = dict(predicted_profit=99, response_profit=80, first_place_gap=1)
        passive = dict(predicted_profit=97, response_profit=97, first_place_gap=1)
        overtaken = dict(predicted_profit=100, response_profit=100, first_place_gap=-1)
        untested = dict(predicted_profit=101)
        self.assertIs(select_response_resilient(fragile, [fragile, robust, passive, overtaken, untested]), robust)
        self.assertIs(select_response_resilient(untested, [robust]), untested)
        self.assertEqual(select_response_resilient(dict(predicted_profit=-100, response_profit=-200), [robust])['predicted_profit'], -100)

    def test_research_does_not_discount_already_produced_inventory(self):
        inputs = dict(sold=100, unit_material_cost=50, remaining_rounds=2, market_growth=1, discount=1)
        self.assertEqual(future_material_exposure(ending_stock=0, **inputs), 10000)
        self.assertEqual(future_material_exposure(ending_stock=150, **inputs), 2500)
        self.assertEqual(future_material_exposure(ending_stock=200, **inputs), 0)
        self.assertEqual(future_material_exposure(ending_stock=0, **{**inputs, 'remaining_rounds': 0}), 0)

    def test_research_cost_follows_current_kds_patents_and_growth(self):
        result = future_material_exposure(sold=100, ending_stock=50, unit_material_cost=70,
                                          remaining_rounds=2, market_growth=1.1, discount=1)
        self.assertAlmostEqual(result, (60 + 121) * 70)

    def test_research_excludes_material_already_bought_as_components(self):
        result = future_material_exposure(sold=100, ending_stock=0, unit_material_cost=50,
            remaining_rounds=2, market_growth=1, discount=1, component_stock=300,
            components_per_product=2, component_unit_cost=20)
        # First 100 products use 200 old parts; the next 100 use the last
        # 100 old parts plus 100 purchased parts. Product material still costs.
        self.assertEqual(result, 10000 - 300 * 20)

    def test_research_payback_uses_explicit_future_purchases_not_current_spend(self):
        args = dict(balance=0, remaining_rounds=2, material_spend=100_000_000, sold=100,
                    available=100, projected_cash=100_000_000, reserve=0, risk_profit=100_000_000,
                    amount_25=1_500_000, amount_75=6_000_000, hidden_cap=.43,
                    hidden_multiplier=4/3, buffer=150000, patent_factor=.7, tax_rate=.25)
        self.assertEqual(_profitable_patent_budget(**args, future_material_spend=0), 0)
        funded = _profitable_patent_budget(**{**args, 'material_spend': 0},
                                           future_material_spend=200_000_000)
        self.assertGreaterEqual(funded, 8_000_000)
        self.assertEqual(_profitable_patent_budget(**{**args, 'remaining_rounds': 0},
                                                   future_material_spend=200_000_000), 0)


if __name__ == '__main__':
    unittest.main()
