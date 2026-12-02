"""Bounded strategy checks learned from reconciled competition accounts.

These are candidate proposals and explicitly hypothetical rival responses.
They never replace CPI, manufacture orders, or alter a submitted rival plan.
"""

import math


def marginal_mi_amounts(current, spendable, threshold, pass_no=0):
    """Probe both sides of a city bid; affordability is the only upper bound.

    There is no assumed unimodality: retain the original grid and compare
    fresh exact forecasts. The second pass narrows around its actual winner.
    """
    current, spendable = max(0., float(current)), max(0., float(spendable))
    step = max(current * (.40 if pass_no == 0 else .18), float(threshold) * .5)
    return sorted({min(spendable, max(0., amount))
                   for amount in (current - step, current + step)
                   if math.isfinite(amount) and abs(min(spendable, max(0., amount)) - current) > .01})


def rival_response_fields(rivals, own_cities, city_sold, price_min):
    """At most two budget-neutral counterfactual fields, no extra supply.

    Up to two overlapping competitors follow our useful price or redirect
    their existing MI. Same agents, total MI, production and MA/QI throughout.
    All input dictionaries remain untouched.
    """
    def overlap(rival):
        return sum(max(0., float(city_sold.get(city, 0.)))
                   for city, route in rival.get('cities', {}).items()
                   if city in own_cities and int(route.get('agents', 0)) > 0)

    targets = {int(r['company_id']) for r in sorted(rivals, key=lambda r: (
        overlap(r), max(0., float(r.get('available', 0.))), -int(r['company_id']),
    ), reverse=True)[:2] if overlap(r) > 0 and float(r.get('available', 0.)) > 0}
    fields = []
    for response in ('follow_price', 'concentrate_mi'):
        field, changed = [], False
        for rival in rivals:
            routes = {city: dict(route) for city, route in rival.get('cities', {}).items()}
            row = {**rival, 'cities': routes}
            if int(rival['company_id']) in targets:
                eligible = [city for city, route in routes.items()
                            if city in own_cities and int(route.get('agents', 0)) > 0]
                if response == 'follow_price':
                    for city in eligible:
                        before = float(routes[city]['price'])
                        after = min(before, max(float(price_min), float(own_cities[city]['price']) * .99))
                        routes[city]['price'] = after
                        changed |= after < before - .01
                elif eligible:
                    focus = max(eligible, key=lambda city: (
                        max(0., float(city_sold.get(city, 0.))) * float(own_cities[city]['price']), city))
                    total = sum(max(0., float(route.get('marketing', 0.))) for route in routes.values())
                    # Redirect half of every other city's existing investment.
                    # This is a plausible response, not a free money stress bid.
                    moved = 0.
                    for city, route in routes.items():
                        if city != focus:
                            amount = max(0., float(route.get('marketing', 0.))) * .5
                            route['marketing'] = float(route.get('marketing', 0.)) - amount
                            moved += amount
                    routes[focus]['marketing'] = float(routes[focus].get('marketing', 0.)) + moved
                    changed |= moved > .01 and total > 0.
            field.append(row)
        if changed:
            fields.append((response, field))
    return fields


def select_response_resilient(selected, candidates):
    """Use response stability only within 2% of the chosen positive profit.

    Never veto a profitable expansion or an intentional competitive attacker.
    An untested plan cannot masquerade as a proven stable alternative.
    """
    if selected is None or 'response_profit' not in selected:
        return selected
    profit = float(selected.get('predicted_profit', 0.))
    if profit <= 0:
        return selected
    options = [row for row in candidates
               if 'response_profit' in row and float(row['predicted_profit']) >= profit * .98]
    if 'first_place_gap' in selected:
        gap = float(selected['first_place_gap'])
        options = [row for row in options if float(row.get('first_place_gap', -math.inf)) >= min(0., gap)]
    if not options:
        return selected
    return max(options, key=lambda row: (
        # Actual expected profit still dominates. A modest response weight
        # breaks near-ties, rather than imposing a quota or a cash reserve.
        .90 * float(row['predicted_profit']) + .10 * float(row['response_profit']),
        float(row['predicted_profit']),
    ))


def future_material_exposure(*, sold, ending_stock, unit_material_cost,
                             remaining_rounds, market_growth=1., discount=1.12,
                             component_stock=0., components_per_product=0., component_unit_cost=0.):
    """Discounted future purchases, subtracting stock already manufactured.

    Only current KDS growth and sold demand are used. No 45% assumed team
    growth, no extra charge on old components, no saving on finished stock.
    This is a conservative payback scenario, not an order guarantee.
    """
    demand, stock = max(0., float(sold)), max(0., float(ending_stock))
    unit_cost = max(0., float(unit_material_cost))
    growth = max(0., float(market_growth))
    parts = max(0., float(component_stock))
    exposure = 0.
    for step in range(1, max(0, int(remaining_rounds)) + 1):
        demand *= growth
        production = max(0., demand - stock)
        stock = max(0., stock - demand)
        consumed = min(parts, production * max(0., float(components_per_product)))
        parts -= consumed
        purchases = max(0., production * unit_cost - consumed * max(0., float(component_unit_cost)))
        exposure += purchases / max(1., float(discount)) ** step
    return exposure
