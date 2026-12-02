"""Cash- and competition-scaled MI exploration, without changing CPI rules."""

import math


def leader_mi_preference(company_id, ranked_rows, initial_cash, current_assets):
    position = next((i for i, row in enumerate(ranked_rows) if int(row['id']) == company_id), None)
    if position is None or position >= 2 or len(ranked_rows) < 2:
        return 0.0
    comparator = ranked_rows[2] if len(ranked_rows) > 2 else ranked_rows[1 - position]
    reference = max(1.0, float(initial_cash), float(comparator.get('net_assets', 0.0)))
    advantage = max(0.0, float(current_assets)) / reference
    return min(1.0, max(0.0, (advantage - 1.15) / .85))


def mi_expansion_bids(thresholds, rival_ratios, cash_available, leadership=0.0):
    """Explore broad MI and every individual city, up to affordable cash.

    The six-threshold legacy grid remains elsewhere. These independent MI
    rays additionally test escalating bids and rival overbids while MA/QI
    stay fixed. This ceiling is a search budget, never a spending command.
    """
    thresholds = {int(i): float(value) for i, value in thresholds.items() if float(value) > 0.0}
    if not thresholds:
        return []
    # Only affordability bounds the search: no threshold multiple or
    # percentage-of-cash limit. The caller has reserved operating costs.
    budget = max(0.0, float(cash_available))
    focuses = list(dict.fromkeys([tuple(sorted(thresholds)), *((i,) for i in sorted(thresholds))]))
    proposals = []
    for focus in focuses:
        ceiling = budget / sum(thresholds[i] for i in focus)
        if ceiling <= 0.0 or not math.isfinite(ceiling):
            continue
        rival = max((max(0.0, float(rival_ratios.get(i, 0.0))) for i in focus), default=0.0)
        values = {2., 4., 8., 12., 24., 48., rival * 1.08, rival * 1.35,
                  ceiling * .35, ceiling * .65, ceiling * .95, ceiling}
        for value in sorted(values):
            if 0.0 < value <= ceiling:
                proposals.append((value, focus))
    return proposals


def mi_city_pressure_bids(cities, cash_available):
    """Absolute city bids tied to sale contribution and current rival funding.

    Amounts are search proposals, not spend instructions or profit forecasts.
    The caller reserves operating costs and scores each bid with real CPI,
    shared stock, secondary allocation and all costs. Keep a small deterministic
    grid, independent of any fixed threshold multiple or currency ceiling.
    """
    budget = max(0., float(cash_available))
    if not math.isfinite(budget) or budget <= 0:
        return []
    ranked = []
    proposals, seen = [], set()
    for index, city in sorted(cities.items()):
        margin = max(0., float(city['unit_margin']))
        units = max(0., float(city['target_units']))
        benefit = 1. + max(0., float(city['agents'])) * .10
        contribution = units * margin
        if not math.isfinite(contribution) or contribution <= 0:
            continue
        rival_peak = max(0., float(city.get('rival_peak', 0.))) / benefit
        rival_total = max(0., float(city.get('rival_total', 0.))) / benefit
        current = max(0., float(city.get('marketing', 0.)))
        values = {contribution * part for part in (.125, .25, .50)}
        values.update((rival_peak * 1.35, rival_total * 1.20))
        for amount in sorted(values):
            amount = min(budget, amount)
            key = (index, round(amount, 6))
            if math.isfinite(amount) and amount > current + .01 and key not in seen:
                seen.add(key)
                proposals.append({index: amount})
        ranked.append((contribution, index, max(contribution * .25, rival_total * 1.20)))
    # Also test a simultaneous bid in the two most valuable cities. A single
    # high-MI city must not be the only way to deploy a large cash balance.
    top = sorted(ranked, reverse=True)[:2]
    if len(top) == 2:
        total = sum(item[2] for item in top)
        for scale in (.5, 1., 2.):
            factor = min(scale, budget / max(1., total))
            bid = {index: amount * factor for _, index, amount in top}
            if any(amount > float(cities[index].get('marketing', 0.)) + .01
                   for index, amount in bid.items()):
                proposals.append(bid)
    return proposals


def realized_mi_capture(forecast):
    captured = 0.0
    for city, allocation in forecast.get('breakdown', {}).items():
        mi = max(0.0, float(allocation.get('mi_cpi', 0.0)))
        total = max(0.0, float(allocation.get('total_cpi', 0.0)))
        investment = mi + max(0.0, float(allocation.get('ma_cpi', 0.0))) + max(0.0, float(allocation.get('qi_cpi', 0.0)))
        primary = max(0.0, float(forecast.get('primary', {}).get(city, 0.0)))
        secondary = max(0.0, float(forecast.get('secondary_by_category', {}).get(city, {}).get('investment', 0.0)))
        attributable = (primary * mi / total if total > 0 else 0.0) + (secondary * mi / investment if investment > 0 else 0.0)
        captured += min(max(0.0, float(forecast.get('sold_units', {}).get(city, 0.0))), attributable)
    return captured


def prefer_leading_mi(selected, candidates, strength):
    """Prefer real MI capture only among near-equal, profitable, stable plans."""
    strength = min(1.0, max(0.0, float(strength)))
    if selected is None or strength <= 0.0:
        return selected
    profit = float(selected.get('predicted_profit', 0.0))
    if profit <= 0.0:
        return selected
    allowance = profit * .02 * strength
    base_capture = max(0.0, float(selected.get('mi_capture', 0.0)))
    options = []
    for candidate in candidates:
        if (float(candidate.get('predicted_profit', -math.inf)) < profit - allowance
                or float(candidate.get('risk_profit', -math.inf)) < 0.0
                or float(candidate.get('mi_capture', 0.0)) <= base_capture + max(1.0, base_capture * .02)):
            continue
        if 'first_place_gap' in selected:
            gap = float(candidate.get('first_place_gap', -math.inf))
            previous = float(selected['first_place_gap'])
            if gap < previous - allowance or (previous >= 0.0 and gap < 0.0):
                continue
        options.append(candidate)
    if not options:
        return selected
    return max(options, key=lambda row: (float(row['mi_capture']),
               float(row['predicted_profit']), float(row['risk_profit']),
               -float(row.get('marketing_total', 0.0))))
