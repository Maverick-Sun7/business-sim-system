import copy
import random
import unittest

from sim.market_allocation import redistribute_secondary_sales


class CrossSecondaryTests(unittest.TestCase):
    def allocate(self, available, primary, capacities, sizes):
        return redistribute_secondary_sales(
            company_available=available, city_primary_sales=primary,
            city_category_capacities=capacities, city_order=list(sizes),
            market_sizes=sizes,
        )

    def test_investment_can_use_twenty_unused_price_points_without_changing_cpi(self):
        capacities = {1: {'A': {'price': 40, 'investment': 0}},
                      2: {'A': {'price': 0, 'investment': 60}}}
        before = copy.deepcopy(capacities)
        sales, secondary = self.allocate({1: 5, 2: 100}, {1: {'A': 5}, 2: {'A': 60}}, capacities, {'A': 100})
        self.assertEqual(sales, {1: {'A': 5}, 2: {'A': 80}})
        self.assertEqual(secondary[2]['A']['cross_price'], 20)
        self.assertEqual(capacities, before)

    def test_only_price_quota_left_after_normal_secondary_can_cross(self):
        sales, secondary = self.allocate(
            {1: 30, 2: 100}, {1: {'A': 20}, 2: {'A': 60}},
            {1: {'A': {'price': 40, 'investment': 0}},
             2: {'A': {'price': 0, 'investment': 60}}}, {'A': 100})
        self.assertEqual(sales[1]['A'], 30)
        self.assertEqual(secondary[1]['A']['price'], 10)
        self.assertEqual(sales[2]['A'], 70)
        self.assertEqual(secondary[2]['A']['cross_price'], 10)

    def test_saturated_city_has_no_cross_allocation(self):
        sales, secondary = self.allocate(
            {1: 100, 2: 100}, {1: {'A': 40}, 2: {'A': 60}},
            {1: {'A': {'price': 40, 'investment': 0}},
             2: {'A': {'price': 0, 'investment': 60}}}, {'A': 100})
        self.assertEqual(sum(row['A'] for row in sales.values()), 100)
        self.assertTrue(all(row['A']['cross_price'] == 0 for row in secondary.values()))

    def test_no_price_bidders_still_leave_price_quota_but_no_investment_means_no_transfer(self):
        sales, secondary = self.allocate(
            {1: 100}, {1: {'A': 60}}, {1: {'A': {'price': 0, 'investment': 60}}}, {'A': 100})
        self.assertEqual(sales[1]['A'], 80)
        self.assertEqual(secondary[1]['A']['cross_price'], 20)
        sales, secondary = self.allocate(
            {1: 100}, {1: {'A': 0}}, {1: {'A': {'price': 0, 'investment': 0}}}, {'A': 100})
        self.assertEqual(sales[1]['A'], 0)

    def test_cross_quota_is_shared_by_investment_capacity_and_respects_stock(self):
        sales, secondary = self.allocate(
            {1: 100, 2: 100}, {1: {'A': 20}, 2: {'A': 40}},
            {1: {'A': {'price': 0, 'investment': 20}},
             2: {'A': {'price': 0, 'investment': 40}}}, {'A': 100})
        self.assertAlmostEqual(secondary[2]['A']['cross_price'], 2 * secondary[1]['A']['cross_price'])
        sales, secondary = self.allocate(
            {1: 23, 2: 100}, {1: {'A': 20}, 2: {'A': 40}},
            {1: {'A': {'price': 0, 'investment': 20}},
             2: {'A': {'price': 0, 'investment': 40}}}, {'A': 100})
        self.assertAlmostEqual(sales[1]['A'], 23)
        self.assertAlmostEqual(sales[2]['A'], 57)

    def test_multicity_inventory_and_city_quota_conservation(self):
        rng = random.Random(442)
        for _ in range(60):
            available = {i: rng.randrange(0, 160) for i in range(5)}
            capacities = {i: {} for i in available}
            for city in ('A', 'B'):
                pw = [rng.random() for _ in available]; iw = [rng.random() for _ in available]
                for i in available:
                    capacities[i][city] = {'price': 40 * pw[i] / sum(pw),
                                           'investment': 60 * iw[i] / sum(iw)}
            primary = {i: {city: sum(capacities[i][city].values()) * min(
                1., available[i] / sum(sum(c.values()) for c in capacities[i].values()))
                for city in ('A', 'B')} for i in available}
            sales, secondary = self.allocate(available, primary, capacities, {'A': 100, 'B': 100})
            for i in available:
                self.assertLessEqual(sum(sales[i].values()), available[i] + 1e-8)
            for city in ('A', 'B'):
                self.assertLessEqual(sum(sales[i][city] for i in available), 100 + 1e-8)
                self.assertLessEqual(sum(secondary[i][city]['cross_price'] for i in available), 20 + 1e-8)
                investment_used = sum(primary[i][city] * capacities[i][city]['investment'] /
                    sum(capacities[i][city].values()) + secondary[i][city]['investment'] +
                    secondary[i][city]['cross_price'] for i in available)
                self.assertLessEqual(investment_used, 80 + 1e-8)


if __name__ == '__main__':
    unittest.main()
