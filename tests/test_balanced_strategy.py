import copy
import unittest
from sim.bot_balanced_strategy import (price_pool_share,price_investment_profiles,retain_adaptive_candidates,
                                      response_fields,select_balanced_candidate,tactical_neighbors)
from sim.bot_market_forecast import forecast_market_sales
from sim import bots

class BalancedStrategyTests(unittest.TestCase):
    def test_single_investment_and_cheap_secondary_routes_are_not_forced_to_buy_three(self):
        rows=self.profiles()
        for dimension in ('ma','qi'):
            choices=[r for r in rows if r['strategy_family']=='single-'+dimension]
            self.assertTrue(choices)
            self.assertTrue(all(r[dimension]>0 and r['qi' if dimension=='ma' else 'ma']==0
                                and not any(r['marketing'].values()) for r in choices))
            self.assertLess(min(r[dimension] for r in choices), 3 if dimension=='ma' else 1)
            self.assertTrue(any(r[dimension]>(9000 if dimension=='ma' else 1000) for r in choices))
        self.assertTrue(any(r['ma']==r['qi']==0 and any(r['marketing'].values())
                            for r in rows if r['strategy_family']=='single-mi'))

    def test_profitable_adaptive_bid_survives_template_seeding(self):
        adaptive=dict(ma=2345.,qi=0.,marketing={0:0.},price_ratio=.97,predicted_profit=90.)
        fixed=dict(ma=1495.,qi=575.,marketing={0:1000.},price_ratio=.95,predicted_profit=80.)
        self.assertIn(adaptive,retain_adaptive_candidates([fixed,adaptive],limit=2))

    def test_opening_cheap_quality_can_sell_out_through_secondary_without_ma_or_mi(self):
        # A real funded rival opens investment demand but has little stock.
        # Forecast primary CPI alone would miss this profitable opening route.
        from sim.market_allocation import redistribute_secondary_sales
        cheap=dict(company_id=1,available=100,ma_index=0,qi_index=.088,
                   cities={'A':dict(agents=1,marketing=0,price=1990)})
        rival=dict(company_id=2,available=50,ma_index=2600,qi_index=80,
                   cities={'A':dict(agents=1,marketing=500000,price=1800)})
        from unittest.mock import patch
        import sim.bot_market_forecast as module
        # Verify this is an existing secondary opportunity, independent of the
        # new cross-price quota; otherwise a bot fix could hide behind a rule change.
        def legacy(**kwargs):
            kwargs.pop('market_sizes',None)
            return redistribute_secondary_sales(**kwargs)
        with patch.object(module,'redistribute_secondary_sales',legacy):
            result=forecast_market_sales(players=[rival,cheap],markets=[dict(city='A',
                market_size=10000,max_price=2000,base_average_price=1000)],
                ma_large_threshold=1300,price_power=8)
        own=result['companies'][1]
        self.assertEqual(own['sold_total'],100)
        self.assertLess(own['visible_total'],100)

    def test_unsaturated_market_maximizes_own_profit_without_denial_bonus(self):
        discount=dict(predicted_profit=10e6,response_profit=10e6,strongest_rival_profit=-100e6)
        higher=dict(predicted_profit=12e6,response_profit=9e6,strongest_rival_profit=30e6)
        self.assertIs(select_balanced_candidate([discount,higher],competition=False),higher)
        # A discount is still allowed if it is actually more profitable.
        discount['predicted_profit']=13e6
        self.assertIs(select_balanced_candidate([discount,higher],competition=False),discount)

    def test_tactical_search_can_contest_low_price_and_price_other_cities_high(self):
        cities={i:dict(city=city,average=1000.,cap=2000.,minimum=320.,unit_cost=400.,size=90000.,mi_line=300000.)
                for i,city in enumerate(('A','B'))}
        seed=dict(ma=100.,qi=20.,marketing={0:1000.,1:1000.},groups=100,
                  resolved_city_prices={'A':1000.,'B':1000.},forecast_city_sold={'A':100,'B':100})
        rows=tactical_neighbors(seed,cities,{0:[dict(price=600.,mi=5000.)],1:[]},price_power=8,
                                ma_bids=[500.],qi_bids=[100.])
        self.assertTrue(any(r['forecast_prices']['A']<600 and r['forecast_prices']['B']==1000 for r in rows))
        self.assertTrue(any(r['forecast_prices']['B']==1990 and r['forecast_prices']['A']==1000 for r in rows))
        self.assertTrue(any(r['ma']>500 and r['qi']==20 for r in rows))
        self.assertTrue(any(r['marketing'][0]>5000 and r['marketing'][1]==1000 for r in rows))
    def test_three_equal_low_prices_share_only_one_third_of_price_pool(self):
        self.assertAlmostEqual(price_pool_share(1000,900,[900,900],8),1/3)
        self.assertAlmostEqual(price_pool_share(1000,900,[900,900,1100,1200],20),1/3)
        players=[dict(company_id=i,available=1000000,ma_index=0,qi_index=0,
                      cities={'A':dict(agents=1,marketing=0,price=900)}) for i in range(3)]
        result=forecast_market_sales(players=players,markets=[dict(city='A',market_size=90000,
            max_price=2000,base_average_price=1000)],ma_large_threshold=1300,price_power=8)
        for row in result['companies'].values():
            self.assertAlmostEqual(row['sold_total'],12000,delta=1)

    def test_different_low_quotes_use_price_weights_instead_of_flat_thirds(self):
        own=price_pool_share(1000,800,[900,900],8)
        self.assertGreater(own,.99)
        self.assertEqual(price_pool_share(1000,1000,[900,900],8),0)

    def profiles(self):
        return price_investment_profiles({0:dict(cap=2000,minimum=320,average=1000,
            unit_cost=400,size=90000,mi_line=300000)},ma_line=1300,qi_line=40,
            rival_marketing={0:6000000},rival_ma=9000,rival_qi=1000,rival_prices={0:[600,800]})

    def test_middle_prices_follow_observed_average_with_all_three_investments(self):
        middle=[r for r in self.profiles() if r['strategy_family']=='middle']
        self.assertTrue(middle)
        for row in middle:
            self.assertLessEqual(abs(row['forecast_prices'][0]/1000-1),.026)
            self.assertGreater(row['ma'],0);self.assertGreater(row['qi'],0)
            self.assertGreater(row['marketing'][0],0)
        low=[r for r in self.profiles() if r['strategy_family']=='low' and r['ma']>0]
        self.assertTrue(low)
        self.assertTrue(all(r['forecast_prices'][0]<1000 and r['marketing'][0]>0 for r in low))

    def test_low_price_can_contest_a_deep_discount_and_add_investment(self):
        peers=[r for r in self.profiles() if r['strategy_family']=='low-peer']
        self.assertTrue(peers)
        for row in peers:
            self.assertLess(row['forecast_prices'][0],600)
            self.assertGreater(row['forecast_prices'][0],400)
            self.assertGreater(row['ma'],0)
            self.assertGreater(row['marketing'][0],0)

    def test_visible_investment_overbids_are_not_capped_at_small_threshold_multiple(self):
        pressure=[r for r in self.profiles() if r['strategy_family'].endswith('pressure')]
        self.assertTrue(any(r['ma']>9000 and r['qi']>1000 and r['marketing'][0]>6000000 for r in pressure))

    def test_profitable_middle_beats_unstable_low_price_monopoly(self):
        low=dict(strategy_family='low',predicted_profit=20e6,response_profit=-10e6,strongest_rival_profit=0)
        middle=dict(strategy_family='middle',predicted_profit=12e6,response_profit=8e6,strongest_rival_profit=15e6)
        self.assertIs(select_balanced_candidate([low,middle]),middle)

    def test_profitable_low_investment_can_beat_more_expensive_middle(self):
        low=dict(predicted_profit=12e6,response_profit=10e6,strongest_rival_profit=8e6)
        middle=dict(predicted_profit=10e6,response_profit=8e6,strongest_rival_profit=15e6)
        self.assertIs(select_balanced_candidate([low,middle]),low)

    def test_damage_cannot_pay_for_a_deliberate_own_loss(self):
        loss=dict(predicted_profit=-100e6,response_profit=-100e6,strongest_rival_profit=-200e6)
        alive=dict(predicted_profit=1e6,response_profit=1e6,strongest_rival_profit=20e6)
        self.assertIs(select_balanced_candidate([loss,alive]),alive)
        self.assertEqual(select_balanced_candidate([loss,{**loss,'predicted_profit':-1e6}])['predicted_profit'],-1e6)

    def test_response_uses_only_funded_spare_stock_and_does_not_mutate_rival(self):
        rivals=[dict(company_id=1,available=100,ma_index=0,qi_index=0,
                     cities={'A':dict(agents=1,marketing=100,price=1100)})]
        before=copy.deepcopy(rivals)
        fields=response_fields(rivals,{'A':dict(price=900)},{'A':150},320,spare_capacity={1:25})
        follower=next(rows[0] for label,rows in fields if label=='follow_price')
        self.assertEqual(follower['available'],125);self.assertEqual(rivals,before)
        fields=response_fields(rivals,{'A':dict(price=900)},{'A':110},320,spare_capacity={1:10000})
        follower=next(rows[0] for label,rows in fields if label=='follow_price')
        self.assertEqual(follower['available'],110)

    def test_joint_recheck_rejects_suicide_and_can_accept_a_measured_profitable_denial(self):
        before={1:dict(net_profit=10e6,net_assets=100e6),2:dict(net_profit=20e6)}
        loss={1:dict(net_profit=-1e6,net_assets=89e6),2:dict(net_profit=-40e6)}
        trade={1:dict(net_profit=9e6,net_assets=99e6),2:dict(net_profit=5e6)}
        self.assertLess(bots._checked_competitive_gain(before,loss,1),0)
        self.assertGreater(bots._checked_competitive_gain(before,trade,1),0)

    def test_investment_response_pays_for_every_extra_bid_from_idle_cash(self):
        rivals=[dict(company_id=1,available=100,ma_index=10.,qi_index=2.,
                     cities={'A':dict(agents=1,marketing=100.,price=1100.)})]
        before=copy.deepcopy(rivals)
        operation={1:dict(workers=10,engineers=10,old_products=50,produced=50,cash_pre_sales=1000.)}
        fields=response_fields(rivals,{'A':dict(price=1000.,marketing=5000.)},{'A':150},320,
                               operating=operation,own_ma=100.,own_qi=20.)
        row=next(rows[0] for label,rows in fields if label=='follow_investments')
        extra=(row['ma_index']-10.)*20+(row['qi_index']-2.)*110+row['cities']['A']['marketing']-100.
        self.assertAlmostEqual(extra,800.)
        self.assertEqual(row['available'],100)
        self.assertEqual(rivals,before)
        operation[1]['cash_pre_sales']=0.
        self.assertFalse(any(label=='follow_investments' for label,_ in response_fields(
            rivals,{'A':dict(price=1000.,marketing=5000.)},{'A':150},320,
            operating=operation,own_ma=100.,own_qi=20.)))

    def test_crowded_price_response_counts_all_observed_low_bidders(self):
        rivals=[dict(company_id=i,available=100,ma_index=0.,qi_index=0.,
                     cities={'A':dict(agents=1,marketing=0.,price=900. if i<5 else 1100.)})
                for i in range(1,6)]
        before=copy.deepcopy(rivals)
        fields=response_fields(rivals,{'A':dict(price=850.)},{'A':100},320,averages={'A':1000.})
        row=next(rows for label,rows in fields if label=='crowded_price')
        self.assertEqual([r['cities']['A']['price'] for r in row],[841.5]*4+[1100.])
        self.assertEqual(rivals,before)

if __name__=='__main__':unittest.main()
