"""Profitable price/investment portfolios and bounded competitive decisions."""
import math


def price_pool_share(average, price, rival_prices, power):
    """Equal quotes split the price pool equally, independent of stock size."""
    gaps = [max(0., float(average)-float(price)),
            *(max(0., float(average)-float(p)) for p in rival_prices)]
    scale = max(gaps, default=0.)
    if not scale:
        return 0.
    weights = [(gap/scale)**int(power) for gap in gaps]
    return weights[0]/sum(weights)


def tactical_neighbors(seed, cities, rivals, *, price_power, ma_bids=(), qi_bids=()):
    """Economic coordinate proposals, independent of bot ID or a forced style.

    Bid to the next observable rival, test each input's marginal return and
    price each city separately. The caller funds and exactly settles every
    proposal; none of these instructions is blindly applied to a decision.
    """
    proposals=[]
    def add(action, *, ma=None, qi=None, marketing=None, prices=None, groups=None):
        row={**seed,'ma':seed['ma'] if ma is None else ma,'qi':seed['qi'] if qi is None else qi,
             'marketing':dict(seed['marketing']) if marketing is None else marketing,
             'forecast_prices':dict(seed['resolved_city_prices']) if prices is None else prices,
             'groups':seed['groups'] if groups is None else groups,
             'tactical_action':action,'response_profits':{}}
        proposals.append(row)
    for dimension,bids in (('ma',ma_bids),('qi',qi_bids)):
        current=float(seed[dimension])
        above=sorted(float(v) for v in bids if float(v)>current)
        targets={0.,current*.55,current*1.5}
        if above:
            targets.add(above[0]*1.025)
        for amount in sorted(targets):
            if abs(amount-current)>.01:
                add('bid-'+dimension,**{dimension:amount})
    # Prioritize the three markets where this plan can actually earn revenue.
    focus=sorted(cities,key=lambda i:(-float(seed.get('forecast_city_sold',{}).get(cities[i]['city'],0.))
                                     *float(seed['resolved_city_prices'][cities[i]['city']]),-cities[i]['size']))[:3]
    for i in focus:
        city=cities[i]['city']; current=float(seed['marketing'].get(i,0.))
        above=sorted(float(r['mi']) for r in rivals.get(i,()) if float(r['mi'])>current)
        targets={0.,current*.55,max(current*1.5,cities[i]['mi_line']*.15)}
        if above:
            targets.add(above[0]*1.025)
        for amount in sorted(targets):
            if abs(amount-current)>.01:
                marketing=dict(seed['marketing']);marketing[i]=amount
                add('bid-mi',marketing=marketing)
        average=float(cities[i]['average'])
        deepest=max((max(0.,average-float(r['price'])) for r in rivals.get(i,())),default=0.)
        targets={average*1.005,cities[i]['cap']*.995}
        for weight in (1.5,4.):
            targets.add(average-deepest*weight**(1/max(1,int(price_power))) if deepest else average*.95)
        for quote in sorted(targets):
            quote=min(cities[i]['cap'],max(cities[i]['minimum'],cities[i]['unit_cost']*1.08,quote))
            if abs(quote-float(seed['resolved_city_prices'][city]))>.01:
                prices=dict(seed['resolved_city_prices']);prices[city]=quote
                add('price-city',prices=prices)
    for factor in (.8,1.3):
        groups=max(0,int(round(float(seed['groups'])*factor)))
        if groups!=seed['groups']:
            add('volume',groups=groups)
    return proposals


def price_investment_profiles(cities, *, ma_line, qi_line, rival_marketing, rival_ma=0., rival_qi=0., rival_prices=None):
    """Keep explicit low+investment, three-investment middle and premium routes.

    Quotes use each city's observed average, never a common fraction of the
    KDS ceiling. Small bids remain available alongside threshold-level bids.
    """
    profiles=[]
    def add(family, ratio, strength, *, premium=False, focus=None):
        prices={i: min(c['cap'], max(c['minimum'], c['unit_cost']*1.08,
                         c['cap']*ratio if premium else c['average']*ratio))
                for i,c in cities.items()}
        marketing={i: c['mi_line']*strength if focus is None or i in focus else 0.
                   for i,c in cities.items()}
        profiles.append(dict(strategy_family=family,ma=ma_line*strength,
                             qi=qi_line*strength,marketing=marketing,forecast_prices=prices))
    for ratio in (.91,.975):
        for strength in (.08,.45):
            add('low',ratio,strength)
    for ratio in (.975,1.,1.025):
        for strength in (.55,1.15):
            add('middle',ratio,strength)
    for strength in (.02,.55,1.15):
        add('premium',.995,strength,premium=True)
    # A cheap route with no investment remains a genuine alternative.
    add('low',.94,0.)
    # A funded overbid is a proposal, not an instruction to spend cash.
    focus=sorted(cities,key=lambda i: cities[i]['size'],reverse=True)[:2]
    for ratio in (1.,):
        add('middle-mi',ratio,.55,focus=set(focus))
        for i in focus:
            profiles[-1]['marketing'][i]=max(profiles[-1]['marketing'][i],
                                             float(rival_marketing.get(i,0.))*1.08)
    # Also contest already deep-discounted rivals. A fixed 9% discount
    # from average cannot compete with a funded player quoting 40% below it.
    for strength in (.08,.45):
        add('low-peer',.94,strength)
        row=profiles[-1]
        for i,c in cities.items():
            quotes=[float(q) for q in (rival_prices or {}).get(i,()) if float(q)<c['average']]
            if quotes:
                row['forecast_prices'][i]=min(c['cap'],max(c['minimum'],c['unit_cost']*1.08,min(quotes)*.99))
    add('premium-lean',.995,.02,premium=True)
    profiles[-1]['qi']=0.
    profiles[-1]['marketing']={i:0. for i in cities}
    # Both index and MI overbids scale with visible rival investment. There
    # is no fixed threshold-multiple ceiling; the caller budgets real costs.
    for premium in (False, True):
        add('premium-pressure' if premium else 'middle-pressure',
            .995 if premium else .985, .55, premium=premium)
        row=profiles[-1]
        row['ma']=max(ma_line*.55,float(rival_ma)*1.08)
        row['qi']=max(qi_line*.55,float(rival_qi)*1.08)
        row['marketing']={i:max(row['marketing'][i],float(rival_marketing.get(i,0.))*1.08)
                          for i in cities}
    # Spending in three pools is optional. A threshold bundle is not a
    # substitute for comparing the return on MA, QI and local MI independently.
    # Test cheap secondary access, a threshold bid and a real rival overbid.
    for dimension, line, rival in (('ma', ma_line, rival_ma), ('qi', qi_line, rival_qi)):
        for bid in sorted({line / 500. * 1.1, line * 1.05, max(line * 1.05, rival * 1.08)}):
            for premium in (False, True):
                add('single-' + dimension, .995 if premium else 1., 0., premium=premium)
                profiles[-1][dimension] = bid
    # MI can lead at home or in a contested city without paying global index
    # bids as well. Focus changes with actual market size and rival spending.
    for i in focus:
        for bid in sorted({cities[i]['mi_line'] * .05,
                           max(cities[i]['mi_line'], float(rival_marketing.get(i, 0.)) * 1.08)}):
            add('single-mi', 1., 0.)
            profiles[-1]['marketing'][i] = bid
    return profiles


def retain_adaptive_candidates(rows, limit=8):
    """Keep economically distinct searched bids when adding template seeds.

    The old caller threw these away, leaving only fixed common MA/QI ratios.
    Bound exact forecasts by retaining the best profit and coverage per bid
    shape. This changes the search space, never forces a player's strategy.
    """
    valid = [row for row in rows if math.isfinite(float(row.get('predicted_profit', -math.inf)))]
    ordered = sorted(valid, key=lambda r: float(r['predicted_profit']), reverse=True)
    selected, shapes = [], set()
    for row in ordered:
        shape = (row['ma'] > 1., row['qi'] > 1.,
                 sum(float(v) > 0. for v in row['marketing'].values()),
                 float(row.get('price_ratio', 1.)) >= .75)
        if shape not in shapes:
            selected.append(row)
            shapes.add(shape)
        if len(selected) >= limit:
            break
    for row in ordered:
        if len(selected) >= limit:
            break
        if not any(row is kept for kept in selected):
            selected.append(row)
    return selected


def response_fields(rivals, own_cities, city_sold, price_min, *, spare_capacity=None,
                    operating=None, own_ma=0., own_qi=0., averages=None):
    """Two overlapping rivals can follow price or redirect already funded MI.

    A follower may add stock only within cash left after its existing costs;
    the optional capacity is calculated by the caller from that funded cash.
    These scenarios do not change saved decisions or actual settlement.
    """
    from .bot_decision_coach import rival_response_fields
    fields=rival_response_fields(rivals,own_cities,city_sold,price_min)
    if averages:
        import copy
        crowded=copy.deepcopy(rivals)
        changed=False
        for city,own in own_cities.items():
            average=float(averages.get(city,0.))
            if float(own['price'])>=average:
                continue
            bidders=[r for r in crowded if city in r['cities']
                     and int(r['cities'][city].get('agents',0))>0
                     and float(r['cities'][city]['price'])<average]
            # Count the observed low-price bidders. With six already in the
            # pool it is unsafe to model only two possible price followers.
            if len(bidders)<=2:
                continue
            for row in bidders:
                route=row['cities'][city]
                quote=min(float(route['price']),max(float(price_min),float(own['price'])*.99))
                changed |= quote<float(route['price'])-.01
                route['price']=quote
        if changed:
            fields.append(('crowded_price',crowded))
    for label,field in fields:
        if label in ('follow_price','crowded_price'):
            for player in field:
                cid=int(player['company_id'])
                original=next((r for r in rivals if int(r['company_id'])==cid),None)
                if original and player['cities']!=original['cities']:
                    current=float(player.get('available',0.))
                    # A responder expands toward the sales it is contesting,
                    # rather than spending every spare dollar on unsaleable stock.
                    target=sum(max(0.,float(city_sold.get(city,0.)))
                               for city,route in player['cities'].items()
                               if city in own_cities and int(route.get('agents',0))>0)
                    extra=min(max(0.,target-current),max(0.,float((spare_capacity or {}).get(cid,0.))))
                    player['available']=current+extra
    if operating:
        import copy
        auction=copy.deepcopy(rivals)
        targets=sorted(auction,key=lambda r:sum(float(city_sold.get(city,0.))
            for city,route in r['cities'].items() if int(route.get('agents',0))>0),reverse=True)[:2]
        changed=False
        for player in targets:
            op=operating.get(int(player['company_id']))
            if not op or float(player.get('available',0.))<=0:
                continue
            headcount=max(1.,float(op.get('workers',0.))+float(op.get('engineers',0.)))
            quality_base=max(1.,float(op.get('old_products',0.))*1.2+float(op['produced']))
            ma=max(float(player['ma_index']),float(own_ma)*1.08)
            qi=max(float(player['qi_index']),float(own_qi)*1.08)
            mi={city:max(float(route.get('marketing',0.)),float(own_cities[city].get('marketing',0.))*1.08)
                for city,route in player['cities'].items() if city in own_cities and int(route.get('agents',0))>0}
            extra=(ma-float(player['ma_index']))*headcount+(qi-float(player['qi_index']))*quality_base
            extra+=sum(amount-float(player['cities'][city].get('marketing',0.)) for city,amount in mi.items())
            # Keep payroll, stock and existing bids funded. Only genuinely
            # spare cash can finance this hypothetical auction response.
            scale=min(1.,max(0.,float(op['cash_pre_sales']))*.8/max(.01,extra))
            if scale<=0 or extra<=.01:
                continue
            player['ma_index']+=(ma-float(player['ma_index']))*scale
            player['qi_index']+=(qi-float(player['qi_index']))*scale
            for city,amount in mi.items():
                before=float(player['cities'][city].get('marketing',0.))
                player['cities'][city]['marketing']=before+(amount-before)*scale
            changed=True
        if changed:
            fields.append(('follow_investments',auction))
    return fields


def select_balanced_candidate(candidates, *, competition=True):
    """Profit and response resilience dominate; rival pressure is secondary.

    Never choose a deliberate expected loss when a profitable plan exists.
    Among safe plans, score own profit, counter-response profit and a bounded
    benefit from reducing the strongest rival's profit. No own-profit ratio
    floor forces a specific strategy or a specific investment share.
    """
    valid=[r for r in candidates if math.isfinite(float(r.get('predicted_profit',-math.inf)))]
    if not valid:
        return None
    if not competition:
        # Before saturation, denial has no value. A lower price must win
        # against raising prices on its own expected after-cost profit.
        return max(valid,key=lambda r:(float(r['predicted_profit']),
            float(r.get('response_profit',r.get('risk_profit',-math.inf)))))
    profitable=[r for r in valid if float(r['predicted_profit'])>=0.]
    if not profitable:
        return max(valid,key=lambda r:(float(r['predicted_profit']),float(r.get('risk_profit',-math.inf))))
    safe=[r for r in profitable if float(r.get('response_profit',r.get('risk_profit',-math.inf)))>=0.]
    if not safe:
        return max(profitable,key=lambda r:(float(r.get('response_profit',r.get('risk_profit',-math.inf))),float(r['predicted_profit'])))
    baseline=max(safe,key=lambda r:float(r['predicted_profit']))
    rival_reference=float(baseline.get('strongest_rival_profit',0.))
    def value(row):
        own=float(row['predicted_profit'])
        stress=float(row.get('response_profit',row.get('risk_profit',own)))
        denial=max(0.,rival_reference-float(row.get('strongest_rival_profit',rival_reference)))
        # Denial cannot compensate for a loss or dominate the operating return.
        pressure=min(denial,own+max(0.,stress))
        return (.70*own+.30*stress+.20*pressure,own,stress)
    return max(safe,key=value)
