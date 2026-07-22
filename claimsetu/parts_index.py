"""The Indian parts-price and labour index.

One of the two proprietary data assets. India has no unified parts catalogue or
labour-rate benchmark, so estimates vary garage by garage with no reference
price -- simultaneously the largest leakage channel and the source of the
estimate disputes that dominate settlement-stage elapsed time.

The index is built as a by-product of operating the platform: every settled
claim contributes priced, part-level, geo-tagged observations. It is
deliberately weak at launch (wide intervals, part-class granularity) and
strong at scale.
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field

from .models import DamageItem, PartCategory, PriceEstimate, Severity

VERSION = "index-2.1.0"

# Repair (rather than replace) recovers a share of the replacement cost.
REPAIR_COST_FRACTION = {
    Severity.MINOR: 0.18,
    Severity.MODERATE: 0.38,
    Severity.SEVERE: 0.65,
}

# Sample count below which we widen intervals and fall back to a coarser key.
MIN_SAMPLES_TIGHT = 25
MIN_SAMPLES_USABLE = 6


@dataclass
class Observation:
    """One priced line item harvested from a settled claim."""
    part: str
    category: PartCategory
    variant_class: str
    city_tier: int
    unit_price: float
    garage_id: str


@dataclass
class Cell:
    """Statistics for one (part, variant_class, city_tier) cell."""
    prices: list[float] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.prices)

    @property
    def median(self) -> float:
        return statistics.median(self.prices) if self.prices else 0.0

    def quantile(self, q: float) -> float:
        if not self.prices:
            return 0.0
        s = sorted(self.prices)
        if len(s) == 1:
            return s[0]
        pos = q * (len(s) - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        if lo == hi:
            return s[int(pos)]
        return s[lo] + (s[hi] - s[lo]) * (pos - lo)

    @property
    def iqr_ratio(self) -> float:
        """Dispersion relative to the median: the honest confidence signal."""
        m = self.median
        if m <= 0:
            return 1.0
        return (self.quantile(0.75) - self.quantile(0.25)) / m


class PartsIndex:
    """Hierarchical price index with graceful fallback to coarser keys.

    Lookup order:
      1. (part, variant_class, city_tier)  - tightest
      2. (part, variant_class)             - drop geography
      3. (part,)                           - part class only
      4. category prior                    - cold start
    """

    version = VERSION

    def __init__(self) -> None:
        self._l1: dict[tuple[str, str, int], Cell] = defaultdict(Cell)
        self._l2: dict[tuple[str, str], Cell] = defaultdict(Cell)
        self._l3: dict[str, Cell] = defaultdict(Cell)
        self._category_prior: dict[PartCategory, Cell] = defaultdict(Cell)
        # Per-garage price behaviour, inferred from data (never read from
        # ground truth). Feeds the fraud graph's inflation signal.
        self._garage_ratios: dict[str, list[float]] = defaultdict(list)
        self._observations = 0

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------
    def ingest(self, obs: Observation) -> None:
        self._l1[(obs.part, obs.variant_class, obs.city_tier)].prices.append(obs.unit_price)
        self._l2[(obs.part, obs.variant_class)].prices.append(obs.unit_price)
        self._l3[obs.part].prices.append(obs.unit_price)
        self._category_prior[obs.category].prices.append(obs.unit_price)
        self._observations += 1

    def ingest_many(self, observations: list[Observation]) -> None:
        for o in observations:
            self.ingest(o)
        self._compute_garage_ratios(observations)

    def _compute_garage_ratios(self, observations: list[Observation]) -> None:
        """Ratio of each garage's price to the index median for that part.

        This is how garage inflation becomes *measurable* for the first time --
        it is the reason the index matters beyond estimation speed.
        """
        self._garage_ratios.clear()
        for o in observations:
            ref = self._l3.get(o.part)
            if not ref or ref.median <= 0:
                continue
            self._garage_ratios[o.garage_id].append(o.unit_price / ref.median)

    def garage_inflation(self, garage_id: str) -> tuple[float, int]:
        """Return (median price ratio vs index, sample count) for a garage."""
        ratios = self._garage_ratios.get(garage_id, [])
        if len(ratios) < 3:
            return 1.0, len(ratios)
        return statistics.median(ratios), len(ratios)

    @property
    def observation_count(self) -> int:
        return self._observations

    def coverage_report(self) -> dict[str, int]:
        return {
            "observations": self._observations,
            "cells_l1": len(self._l1),
            "cells_l1_tight": sum(1 for c in self._l1.values() if c.n >= MIN_SAMPLES_TIGHT),
            "parts_covered": len(self._l3),
            "garages_profiled": len(self._garage_ratios),
        }

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------
    def lookup(self, part: str, category: PartCategory, variant_class: str,
               city_tier: int) -> tuple[float, float, str]:
        """Return (median price, dispersion ratio, granularity label)."""
        c = self._l1.get((part, variant_class, city_tier))
        if c and c.n >= MIN_SAMPLES_USABLE:
            return c.median, c.iqr_ratio, "part x class x tier"
        c = self._l2.get((part, variant_class))
        if c and c.n >= MIN_SAMPLES_USABLE:
            return c.median, max(c.iqr_ratio, 0.14), "part x class"
        c = self._l3.get(part)
        if c and c.n >= MIN_SAMPLES_USABLE:
            return c.median, max(c.iqr_ratio, 0.22), "part only"
        c = self._category_prior.get(category)
        if c and c.n > 0:
            return c.median, 0.55, "category prior (cold start)"
        return 5000.0, 0.80, "global fallback (no data)"

    # ------------------------------------------------------------------
    # Estimation
    # ------------------------------------------------------------------
    def estimate(self, items: list[DamageItem], variant_class: str,
                 city_tier: int, shop_rate: float) -> PriceEstimate:
        """Price a set of detected damage items.

        Returns a distribution, not a false point estimate: the interval is
        what makes supplementary pre-authorisation possible downstream.
        """
        lines: list[dict] = []
        parts_total = 0.0
        variance_terms = 0.0
        labour_hours = 0.0
        notes: list[str] = []
        granularities: set[str] = set()

        for item in items:
            median, dispersion, granularity = self.lookup(
                item.part, item.category, variant_class, city_tier)
            granularities.add(granularity)

            if item.replace:
                unit = median
            else:
                unit = median * REPAIR_COST_FRACTION[item.severity]

            parts_total += unit
            variance_terms += (unit * dispersion) ** 2
            labour_hours += item.labour_hours

            lines.append({
                "part": item.part,
                "category": item.category.value,
                "action": "replace" if item.replace else "repair",
                "severity": item.severity.value,
                "unit_price": round(unit, 2),
                "index_median": round(median, 2),
                "dispersion": round(dispersion, 3),
                "granularity": granularity,
                "labour_hours": item.labour_hours,
            })

        labour_total = labour_hours * shop_rate
        # Paint scales with the number of panels touched, not with part cost.
        panels = sum(1 for i in items if i.category in
                     (PartCategory.METAL, PartCategory.FIBREGLASS))
        paint_total = panels * shop_rate * 1.6

        subtotal = parts_total + labour_total + paint_total
        # Labour and paint carry their own (smaller) uncertainty.
        variance_terms += (labour_total * 0.12) ** 2 + (paint_total * 0.20) ** 2
        sd = math.sqrt(variance_terms)

        # An 80% band, not 95%: this interval is an *operational tolerance*
        # for supplementary pre-authorisation, not a statistical claim. A
        # 95% band would pre-authorise more than a garage should get.
        low = max(0.0, subtotal - 1.2816 * sd)
        high = subtotal + 1.2816 * sd

        width_ratio = (high - low) / subtotal if subtotal > 0 else 1.0
        # Confidence is the complement of relative interval width, directly.
        # This keeps it commensurate with the routing layer's interval ceiling:
        # a 28%-wide band yields 0.72 confidence, which is exactly the green
        # threshold. An earlier version scaled these independently, so the two
        # gates silently contradicted each other and green became unreachable.
        confidence = max(0.05, min(0.98, 1.0 - width_ratio))

        if "category prior (cold start)" in granularities:
            notes.append("Cold-start pricing used for at least one part; "
                         "interval widened accordingly.")
        if "global fallback (no data)" in granularities:
            notes.append("No index data for at least one part -- estimate is "
                         "indicative only.")
            confidence = min(confidence, 0.30)

        return PriceEstimate(
            parts_total=round(parts_total, 2),
            labour_total=round(labour_total, 2),
            paint_total=round(paint_total, 2),
            subtotal=round(subtotal, 2),
            interval_low=round(low, 2),
            interval_high=round(high, 2),
            confidence=round(confidence, 3),
            lines=lines,
            notes=notes,
        )

    def line_costs(self, estimate: PriceEstimate) -> dict[str, float]:
        return {ln["part"]: ln["unit_price"] for ln in estimate.lines}

    # ------------------------------------------------------------------
    # Supplementary pre-authorisation
    # ------------------------------------------------------------------
    def supplementary_tolerance(self, estimate: PriceEstimate) -> float:
        """Amount a garage may add without re-opening an approval loop.

        This is the single largest settlement-stage TAT lever: instead of a new
        approval cycle every time additional damage is found, the platform
        pre-authorises supplements inside a modelled band derived from the
        index, and reconciles afterwards.
        """
        return round(max(0.0, estimate.interval_high - estimate.subtotal), 2)
