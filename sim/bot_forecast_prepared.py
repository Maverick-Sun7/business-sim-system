"""Exact, forecast-scoped preparation of fixed CPI inputs.

Keep scalar operation and player order identical to cpi.py. No approximations,
rounded cache keys, changed thresholds, or changed convergence conditions.
"""

from .cpi import (
    GIFT_CPI, INDEX_CPI_TOTAL, LAYER1_TOTAL_CPI, LAYER2_TOTAL_CPI,
    PRICE_CPI_TOTAL, WELFARE_PART1_BASE, WELFARE_PART2_BASE,
    _pool_average, _post_large_effective, agent_mi_benefit,
    investment_price_curve, minimum_threshold, effective_ma_index,
)


class PreparedIndexPool:
    def __init__(self, values, prices, minimum, large, max_price, *, unlimited=False):
        self.values = [max(0.0, float(value)) for value in values]
        self.prices = prices
        self.minimum, self.large = minimum, large
        self.unlimited = unlimited
        self.curves = [investment_price_curve(max(price, 1e-9), max_price)
                       if price > 0 else 1.0 for price in prices]
        self.original_first, self.original_second = [], []
        self.first_total = self.second_total = self.max_original = 0.0
        for value in self.values:
            first = min(value, large) if value >= minimum else 0.0
            second = (_post_large_effective(value, large, unlimited=unlimited)
                      if value >= minimum and value >= large else 0.0)
            self.original_first.append(first)
            self.original_second.append(second)
            self.first_total += first
            self.second_total += second
            self.max_original = max(self.max_original, first)
        self.cache = {}

    def evaluate(self, average):
        if average in self.cache:
            return self.cache[average]
        factors = [
            ((max(float(average), 1e-9) / max(price, 1e-9)) * curve
             if average > 0.0 else curve) if price > 0.0 and value > 0.0 else 1.0
            for value, price, curve in zip(self.values, self.prices, self.curves)
        ]
        max_factor = 1.0
        for value, factor in zip(self.values, factors):
            if value > 0.0:
                max_factor = max(max_factor, factor or 1.0)
        adjusted_min, adjusted_large = self.minimum * max_factor, self.large * max_factor
        firsts, seconds, gifts = [], [], []
        first_total = second_total = gift_total = 0.0
        max_first = 0.0
        has_above_large = False
        for value, factor in zip(self.values, factors):
            adjusted = value * factor
            below_min = adjusted < adjusted_min
            above_large = adjusted >= self.large
            has_above_large = has_above_large or above_large
            gift = GIFT_CPI if value > 0.0 and below_min else 0.0
            first = adjusted if below_min else min(adjusted, adjusted_large)
            second = (_post_large_effective(adjusted, self.large, unlimited=self.unlimited)
                      if not below_min and above_large else 0.0)
            gifts.append(gift)
            firsts.append(first)
            seconds.append(second)
            gift_total += gift
            first_total += first
            second_total += second
            max_first = max(max_first, first)
        first_available = LAYER1_TOTAL_CPI
        if not has_above_large and adjusted_large > 0 and max_first > 0:
            first_available *= max_first / adjusted_large
        welfare_total = WELFARE_PART1_BASE + WELFARE_PART2_BASE
        welfare_ratio = max(0.0, welfare_total - gift_total) / welfare_total if welfare_total else 0.0
        welfare_base = WELFARE_PART1_BASE * welfare_ratio
        welfare_second = WELFARE_PART2_BASE * welfare_ratio
        welfare_first = (welfare_base * self.max_original / self.large
                         if self.large > 0 and self.max_original > 0 else 0.0)
        rows = []
        for index, value in enumerate(self.values):
            parts = (
                gifts[index],
                firsts[index] / first_total * first_available
                if first_total > 0 and firsts[index] > 0 else 0.0,
                seconds[index] / second_total * LAYER2_TOTAL_CPI
                if second_total > 0 and seconds[index] > 0 else 0.0,
                self.original_first[index] / self.first_total * welfare_first
                if value >= self.minimum and self.first_total > 0 and welfare_first > 0 else 0.0,
                self.original_second[index] / self.second_total * welfare_second
                if value >= self.large and self.second_total > 0 and welfare_second > 0 else 0.0,
            )
            rows.append((sum(parts), parts))
        allocated = sum(row[0] for row in rows)
        if allocated > INDEX_CPI_TOTAL:
            scale = INDEX_CPI_TOTAL / allocated
            rows = [(sum(parts), parts) for _, old in rows
                    for parts in [tuple(float(value) * scale for value in old)]]
        # Scoped to one fixed city/candidate, with full-precision keys.
        if len(self.cache) >= 32:
            self.cache.pop(next(iter(self.cache)))
        self.cache[average] = rows
        return rows


class PreparedForecastCity:
    def __init__(self, entries, *, market_size, max_price, ma_large_threshold,
                 price_power, market_average_price):
        self.entries = entries
        self.market_average = market_average_price
        self.prices = [max(0.0, float(entry['price'])) for entry in entries]
        self.current_average = sum(self.prices) / len(self.prices) if self.prices else 0.0
        qi_large = max(0.0, max_price / 50.0)
        ma_large = max(0.0, float(ma_large_threshold))
        mi_large = qi_large * market_size * 0.20 / 1.5 / 2.0
        self.large = {'ma': ma_large, 'qi': qi_large, 'mi': mi_large}
        self.benefits = [agent_mi_benefit(entry.get('agents', 0)) for entry in entries]
        self.values = {
            'ma': [effective_ma_index(entry) for entry in entries],
            'qi': [float(entry['qi_index']) for entry in entries],
            'mi': [float(entry['mi_investment']) * self.benefits[i] for i, entry in enumerate(entries)],
        }
        self.pools = {pool: PreparedIndexPool(
            values, self.prices, minimum_threshold(self.large[pool]), self.large[pool], max_price,
            unlimited=pool == 'mi') for pool, values in self.values.items()}
        self.price_cpis = [0.0] * len(entries)
        eligible = [(i, (market_average_price - price) ** max(1, int(price_power)))
                    for i, price in enumerate(self.prices) if price > 0 and price <= market_average_price]
        denominator = sum(weight for _, weight in eligible)
        if denominator > 0:
            for i, weight in eligible:
                self.price_cpis[i] = PRICE_CPI_TOTAL * weight / denominator
        self.qualified = {
            pool: [(i, self.prices[i]) for i, value in enumerate(values)
                   if value > 0.0 and value + 1e-12 >= self.large[pool] * 0.5]
            for pool, values in self.values.items()
        }

    def averages(self, quantities, fallback):
        resolved = {}
        for pool, qualified in self.qualified.items():
            pairs = [(price, max(0.0, float(quantities[i]))) for i, price in qualified
                     if max(0.0, float(quantities[i])) > 0.0]
            total = sum(quantity for _, quantity in pairs)
            resolved[pool] = (sum(price * quantity for price, quantity in pairs) / total
                              if total > 0 else max(0.0, float(fallback)))
        return resolved

    def allocate(self, averages, *, details=False):
        resolved = {pool: _pool_average(averages, pool, self.current_average)
                    for pool in ('ma', 'qi', 'mi')}
        rows = {pool: prepared.evaluate(resolved[pool]) for pool, prepared in self.pools.items()}
        result = []
        for i, entry in enumerate(self.entries):
            ma, qi, mi = rows['ma'][i][0], rows['qi'][i][0], rows['mi'][i][0]
            total = qi + ma + mi + self.price_cpis[i]
            item = {'company_id': int(entry['company_id']), 'price': self.prices[i],
                    'ma_cpi': ma, 'qi_cpi': qi, 'mi_cpi': mi,
                    'price_cpi': self.price_cpis[i], 'total_cpi': total}
            if details:
                names = ('gift_cpi', 'layer1_cpi', 'layer2_cpi', 'welfare1_cpi', 'welfare2_cpi')
                item.update({
                    'breakdown': {pool: dict(zip(names, rows[pool][i][1])) for pool in ('ma', 'qi', 'mi')},
                    'thresholds': {
                        'qi_min': minimum_threshold(self.large['qi']), 'qi_large': self.large['qi'],
                        'ma_min': minimum_threshold(self.large['ma']), 'ma_large': self.large['ma'],
                        'mi_min': minimum_threshold(self.large['mi']) / self.benefits[i],
                        'mi_large': self.large['mi'] / self.benefits[i],
                        'mi_base_min': minimum_threshold(self.large['mi']), 'mi_base_large': self.large['mi'],
                        'mi_agent_benefit': self.benefits[i],
                    },
                    'average_price': resolved, 'investment_average_prices': resolved,
                    'market_average_price': self.market_average,
                })
            result.append(item)
        return result
