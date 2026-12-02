import copy
import os
import random
import unittest
from unittest.mock import patch

from sim import bots
from sim.bot_market_forecast import forecast_market_sales


def field(count=100, city_count=10, seed=637):
    rng = random.Random(seed)
    markets = [dict(city=str(i), market_size=100_000 + i * 20_000,
                    max_price=5000, base_average_price=4200) for i in range(city_count)]
    players = [dict(
        company_id=i, available=rng.randint(500, 100_000),
        ma_index=rng.uniform(0, 30000), qi_index=rng.uniform(0, 2000),
        cities={m['city']: dict(agents=rng.randint(0, 9), marketing=rng.uniform(0, 30_000_000),
                                price=rng.uniform(1500, 5000)) for m in markets},
    ) for i in range(count)]
    return dict(players=players, markets=markets, ma_large_threshold=800, price_power=20)


class ExactForecastTests(unittest.TestCase):
    def test_full_output_matches_original_on_continuous_sparse_and_boundary_inputs(self):
        rng = random.Random(734)
        for case in range(200):
            args = field(rng.randint(1, 24), rng.randint(1, 5), seed=case)
            args['ma_large_threshold'] = rng.choice([0, 800, 1300])
            args['price_power'] = rng.choice([1, 8, 20, 40])
            for m in args['markets']:
                m['max_price'] = rng.choice([0, 2000, 5000, 25000])
                m['market_size'] = rng.choice([0, 1000, 1_660_000])
                m['base_average_price'] = rng.choice([0, 1500, 4999])
            for player in args['players']:
                if rng.random() < .4:
                    player['ma_index'] = rng.choice([0, 1, 400, 800, 8000])
                    player['qi_index'] = rng.choice([0, 1, 50, 100, 1000])
                    for route in player['cities'].values():
                        route['marketing'] = rng.choice([0, 1, 20_000])
                        route['price'] = rng.choice([0, 1500, 2000, 4999])
            original_input = copy.deepcopy(args)
            with self.subTest(case=case):
                self.assertEqual(forecast_market_sales(**args),
                                 forecast_market_sales(**args, _use_prepared=False))
                self.assertEqual(args, original_input)

    def test_compact_candidates_keep_all_sales_and_cpi_totals(self):
        args = field(20, 4)
        full = forecast_market_sales(**args)
        compact = forecast_market_sales(**args, include_breakdown=False)
        for cid, company in full['companies'].items():
            lean = compact['companies'][cid]
            for key, value in company.items():
                if key != 'breakdown':
                    self.assertEqual(value, lean[key], key)
            for city, allocation in company['breakdown'].items():
                for key, value in lean['breakdown'][city].items():
                    self.assertEqual(value, allocation[key], (city, key))

    def test_parallel_batch_is_exact_ordered_and_deduplicates_without_aliasing(self):
        args = field(70, 5)
        payloads = []
        for i in range(64):
            own = copy.deepcopy(args['players'][-1])
            own['cities']['0']['price'] += i * .013
            payloads.append({**args, 'players': [*args['players'][:-1], own]})
        payloads += [payloads[0], payloads[5]]
        with patch.dict(os.environ, SUPER_BOT_PARALLEL_WORKERS='1'):
            serial = bots._forecast_candidates(payloads)
        try:
            with patch.dict(os.environ, SUPER_BOT_PARALLEL_WORKERS='3'):
                parallel = bots._forecast_candidates(payloads)
            self.assertIsNotNone(bots._FORECAST_POOL, 'Parallel computation unexpectedly fell back')
            self.assertEqual(serial, parallel)
            self.assertIsNot(parallel[0], parallel[-2])
            parallel[-2]['companies'].clear()
            self.assertTrue(parallel[0]['companies'])
        finally:
            if bots._FORECAST_POOL is not None:
                bots._FORECAST_POOL.shutdown()
                bots._FORECAST_POOL = None


class SaturatedSecondaryTests(unittest.TestCase):
    market = [dict(city='A', market_size=1000, max_price=5000)]
    forecast = dict(sold_units={'A': 1000}, primary={'A': 1}, secondary={'A': 999},
                    price={'A': 0}, visible_total=1, secondary_total=999)
    routes = {'A': dict(price=5000, agents=7, marketing=0)}

    def policy(self, candidate=None, forecast=None, routes=None, saturated=True):
        return bots._saturated_secondary_confidences(
            candidate or dict(ma=1, qi=1), forecast or self.forecast,
            routes or self.routes, self.market, {'A'} if saturated else set(), 800)

    def score(self, candidate, cost, saturated):
        return bots._apply_super_settlement_forecast(
            candidate, self.forecast, self.routes, candidate_available=1000, home_city='A',
            transportation_cost=0, committed_cost=cost, interest_cost=0, tax_rate=.2,
            starting_assets=10_000_000,
            secondary_confidence_by_city=self.policy(candidate, saturated=saturated))

    def test_unsaturated_free_secondary_remains_a_valid_profitable_choice(self):
        free = self.score(dict(ma=1, qi=1), 1000, False)
        invested = self.score(dict(ma=800, qi=1), 900_000, False)
        self.assertGreater(free['predicted_profit'], invested['predicted_profit'])
        self.assertEqual(free['predicted_sold'], 1000)

    def test_after_saturation_backed_strategy_beats_top_price_free_riding(self):
        free = self.score(dict(ma=1, qi=1), 1000, True)
        invested = self.score(dict(ma=800, qi=1), 900_000, True)
        self.assertGreater(invested['predicted_profit'], free['predicted_profit'])
        self.assertIs(bots._select_empirical_super_candidate(
            [free, invested], 0, tactical_price_allowed=True), invested)
        self.assertEqual(invested['predicted_sold'], 1000)
        self.assertEqual(self.forecast['sold_units']['A'], 1000)

    def test_price_competition_and_agent_adjusted_mi_are_not_penalized(self):
        self.assertEqual(self.policy(forecast={**self.forecast, 'price': {'A': 20}}), {})
        self.assertEqual(self.policy(routes={'A': {**self.routes['A'], 'marketing': 2000}}), {})
        self.assertEqual(self.policy(candidate=dict(ma=400, qi=0)), {})

    def test_policy_is_city_local_and_move_order_independent(self):
        markets = self.market + [dict(city='B', market_size=1000, max_price=5000)]
        own = {key: ({**value, 'B': value['A']} if isinstance(value, dict) and 'A' in value
                     else value) for key, value in self.forecast.items()}
        routes = {**self.routes, 'B': dict(self.routes['A'])}
        result = bots._saturated_secondary_confidences(
            dict(ma=1, qi=1), own, routes, markets, {'A'}, 800)
        self.assertEqual(result, {'A': .10})
        scores = []
        for unresolved_confidence in (.5, 1.):
            scores.append(bots._apply_super_settlement_forecast(
                {}, self.forecast, self.routes, candidate_available=1000, home_city='A',
                transportation_cost=0, committed_cost=0, interest_cost=0, tax_rate=0,
                starting_assets=1000, secondary_confidence=unresolved_confidence,
                secondary_confidence_by_city=result)['predicted_profit'])
        self.assertEqual(scores[0], scores[1])


if __name__ == '__main__':
    unittest.main()
