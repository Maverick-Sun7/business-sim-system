"""Shared settlement and forecast allocation, without SQL or CPI changes."""
from typing import Mapping, Sequence


def redistribute_secondary_sales(
    *,
    company_available: Mapping[int, float],
    city_primary_sales: Mapping[int, Mapping[str, float]],
    city_category_capacities: Mapping[int, Mapping[str, Mapping[str, float]]],
    city_order: Sequence[str],
    market_sizes: Mapping[str, float] | None = None,
) -> tuple[dict[int, dict[str, float]], dict[int, dict[str, dict[str, float]]]]:
    """Apply settlement's price/investment secondary allocation exactly.

    ``city_category_capacities[company][city]`` must contain ``price`` and
    ``investment`` visible capacities.  Unused price capacity can only move
    to a company with positive visible price capacity in that city; investment
    capacity follows the same isolated rule first. With market sizes supplied,
    unserved price quota can subsequently serve investment buyers, bounded by
    20% of the city and an 80% total investment-side quota. CPI is unchanged.
    Inputs are copied and never mutated.
    """
    company_ids = list(company_available)
    sales = {
        company_id: {
            city: max(0.0, float(city_primary_sales.get(company_id, {}).get(city, 0.0)))
            for city in city_order
        }
        for company_id in company_ids
    }
    secondary = {
        company_id: {
            city: {"price": 0.0, "investment": 0.0}
            for city in city_order
        }
        for company_id in company_ids
    }
    investment_used = {city: 0.0 for city in city_order}
    price_used = {city: 0.0 for city in city_order}
    pools = {city: {"price": 0.0, "investment": 0.0} for city in city_order}
    for city in city_order:
        for company_id in company_ids:
            categories = city_category_capacities.get(company_id, {}).get(city, {})
            price_capacity = max(0.0, float(categories.get("price", 0.0)))
            investment_capacity = max(0.0, float(categories.get("investment", 0.0)))
            total_capacity = price_capacity + investment_capacity
            used_ratio = (
                min(1.0, sales[company_id][city] / total_capacity)
                if total_capacity > 0 else 0.0
            )
            investment_used[city] += investment_capacity * used_ratio
            price_used[city] += price_capacity * used_ratio
            pools[city]["price"] += price_capacity * (1.0 - used_ratio)
            pools[city]["investment"] += investment_capacity * (1.0 - used_ratio)

    for _ in range(max(1, len(company_ids) + len(city_order))):
        remaining = {
            company_id: max(
                0.0,
                float(company_available[company_id]) - sum(sales[company_id].values()),
            )
            for company_id in company_ids
        }
        moved = 0.0
        for city in city_order:
            for category in ("price", "investment"):
                pool = pools[city][category]
                candidates = [
                    (
                        company_id,
                        max(
                            0.0,
                            float(
                                city_category_capacities
                                .get(company_id, {})
                                .get(city, {})
                                .get(category, 0.0)
                            ),
                        ),
                    )
                    for company_id in company_ids
                    if remaining[company_id] > 1e-9
                    and float(
                        city_category_capacities
                        .get(company_id, {})
                        .get(city, {})
                        .get(category, 0.0)
                    ) > 1e-9
                ]
                if pool <= 1e-9 or not candidates:
                    continue
                score_sum = sum(score for _, score in candidates)
                category_moved = 0.0
                for company_id, score in candidates:
                    addition = min(remaining[company_id], pool * score / score_sum)
                    sales[company_id][city] += addition
                    secondary[company_id][city][category] += addition
                    remaining[company_id] -= addition
                    category_moved += addition
                pools[city][category] = max(0.0, pool - category_moved)
                moved += category_moved
                if category == "investment":
                    investment_used[city] += category_moved
                else:
                    price_used[city] += category_moved
        if moved <= 1e-9:
            break
    if market_sizes is not None:
        # Consume normal same-category redistribution before opening cross quota.
        # Include price quota with no eligible bidders; those customers were not
        # served either. Never borrow from already consumed price sales.
        cross_left = {}
        for city in city_order:
            size = max(0.0, float(market_sizes.get(city, 0.0)))
            sold = sum(sales[cid][city] for cid in company_ids)
            cross_left[city] = max(0.0, min(
                size * 0.20,
                size * 0.80 - investment_used[city],
                size * 0.40 - price_used[city],
                size - sold,
            ))
            for cid in company_ids:
                secondary[cid][city]["cross_price"] = 0.0
        for _ in range(max(1, len(company_ids) + len(city_order))):
            remaining = {cid: max(0.0, float(company_available[cid]) - sum(sales[cid].values()))
                         for cid in company_ids}
            moved = 0.0
            for city in city_order:
                quota = cross_left[city]
                candidates = [(cid, max(0.0, float(city_category_capacities.get(cid, {})
                                                   .get(city, {}).get("investment", 0.0))))
                              for cid in company_ids if remaining[cid] > 1e-9]
                candidates = [(cid, weight) for cid, weight in candidates if weight > 1e-9]
                total = sum(weight for _, weight in candidates)
                if quota <= 1e-9 or total <= 0.0:
                    continue
                city_moved = 0.0
                for cid, weight in candidates:
                    addition = min(remaining[cid], quota * weight / total)
                    sales[cid][city] += addition
                    secondary[cid][city]["cross_price"] += addition
                    remaining[cid] -= addition
                    city_moved += addition
                cross_left[city] = max(0.0, quota - city_moved)
                moved += city_moved
            if moved <= 1e-9:
                break
    return sales, secondary
