"""KPI computation.

Band-mix migration is the headline metric, not average TAT. Averages hide the
disputed claims that generate complaints, so the P90 tail is reported
alongside the median throughout.

Fraud is measured at FNOL versus post-settlement -- the shift-left metric that
proves the thesis. Detecting fraud accurately after payment recovers nothing.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from .models import Band, Severity

# Cost model (rupees per claim), used for the loss-adjustment expense bridge.
COST_MANUAL_SURVEY = 1_200.0
COST_ADJUSTER_TOUCH = 420.0
COST_DOC_HANDLING = 180.0
COST_PLATFORM_PER_CLAIM = 55.0

BAND_ADJUSTER_TOUCHES = {Band.GREEN: 0.0, Band.AMBER: 1.0, Band.RED: 2.5}
BAND_SURVEY_RATE = {Band.GREEN: 0.0, Band.AMBER: 0.10, Band.RED: 1.0}
BASELINE_SURVEY_RATE = 0.66
BASELINE_ADJUSTER_TOUCHES = 2.2

# The investigation threshold is a *governed business decision*, not a constant.
# It is deliberately separate from the auto-settle bar in RoutingPolicy
# (max_fraud_for_green = 0.20): it takes very little suspicion to withhold
# straight-through processing, and considerably more to open an investigation
# and spend an investigator's time. Reporting the whole curve keeps that
# choice explicit rather than buried.
DEFAULT_INVESTIGATION_THRESHOLD = 0.60
PR_CURVE_POINTS = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo, hi = int(pos), min(int(pos) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


@dataclass
class FraudEvaluation:
    threshold: float
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    true_negatives: int = 0

    @property
    def precision(self) -> float:
        d = self.true_positives + self.false_positives
        return self.true_positives / d if d else 0.0

    @property
    def recall(self) -> float:
        d = self.true_positives + self.false_negatives
        return self.true_positives / d if d else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


@dataclass
class KPIReport:
    processed: int = 0
    band_counts: dict[str, int] = field(default_factory=dict)
    band_share: dict[str, float] = field(default_factory=dict)
    tat_median: float = 0.0
    tat_p90: float = 0.0
    tat_mean: float = 0.0
    baseline_median: float = 0.0
    baseline_p90: float = 0.0
    baseline_mean: float = 0.0
    survey_rate: float = 0.0
    baseline_survey_rate: float = BASELINE_SURVEY_RATE
    stp_rate: float = 0.0
    cost_per_claim: float = 0.0
    baseline_cost_per_claim: float = 0.0
    total_payable: float = 0.0
    fraud_flagged_value: float = 0.0
    fraud: FraudEvaluation | None = None
    fraud_by_type: dict[str, dict] = field(default_factory=dict)
    registry_share: float = 0.0
    repudiated: int = 0
    ambiguous_share: float = 0.0
    concurrency_speedup: float = 1.0
    guardrails: dict[str, float] = field(default_factory=dict)

    # ---------------- derived ----------------
    @property
    def tat_reduction_median(self) -> float:
        if self.baseline_median <= 0:
            return 0.0
        return 1 - self.tat_median / self.baseline_median

    @property
    def tat_reduction_p90(self) -> float:
        if self.baseline_p90 <= 0:
            return 0.0
        return 1 - self.tat_p90 / self.baseline_p90

    @property
    def cost_reduction(self) -> float:
        if self.baseline_cost_per_claim <= 0:
            return 0.0
        return 1 - self.cost_per_claim / self.baseline_cost_per_claim

    def to_dict(self) -> dict:
        d = {
            "processed": self.processed,
            "band_counts": self.band_counts,
            "band_share": {k: round(v, 4) for k, v in self.band_share.items()},
            "tat_median_hours": round(self.tat_median, 2),
            "tat_p90_hours": round(self.tat_p90, 2),
            "tat_mean_hours": round(self.tat_mean, 2),
            "tat_median_days": round(self.tat_median / 24, 2),
            "tat_p90_days": round(self.tat_p90 / 24, 2),
            "baseline_median_hours": round(self.baseline_median, 2),
            "baseline_p90_hours": round(self.baseline_p90, 2),
            "baseline_median_days": round(self.baseline_median / 24, 2),
            "baseline_p90_days": round(self.baseline_p90 / 24, 2),
            "tat_reduction_median": round(self.tat_reduction_median, 4),
            "tat_reduction_p90": round(self.tat_reduction_p90, 4),
            "stp_rate": round(self.stp_rate, 4),
            "survey_rate": round(self.survey_rate, 4),
            "baseline_survey_rate": self.baseline_survey_rate,
            "cost_per_claim": round(self.cost_per_claim, 2),
            "baseline_cost_per_claim": round(self.baseline_cost_per_claim, 2),
            "cost_reduction": round(self.cost_reduction, 4),
            "total_payable": round(self.total_payable, 2),
            "fraud_flagged_value": round(self.fraud_flagged_value, 2),
            "registry_share": round(self.registry_share, 4),
            "repudiated": self.repudiated,
            "ambiguous_share": round(self.ambiguous_share, 4),
            "concurrency_speedup": round(self.concurrency_speedup, 3),
            "guardrails": {k: round(v, 4) for k, v in self.guardrails.items()},
            "fraud_by_type": self.fraud_by_type,
        }
        if self.fraud:
            d["fraud_detection"] = {
                "threshold": self.fraud.threshold,
                "precision": round(self.fraud.precision, 4),
                "recall": round(self.fraud.recall, 4),
                "f1": round(self.fraud.f1, 4),
                "true_positives": self.fraud.true_positives,
                "false_positives": self.fraud.false_positives,
                "false_negatives": self.fraud.false_negatives,
            }
        return d


def evaluate(processed: list, *, fraud_threshold: float = DEFAULT_INVESTIGATION_THRESHOLD,
             concurrency_speedup: float = 1.0) -> KPIReport:
    """Compute the KPI report over a batch of ProcessedClaim objects."""
    rep = KPIReport(processed=len(processed))
    if not processed:
        return rep

    tats, baselines = [], []
    band_counts = {b.value: 0 for b in Band}
    surveys = 0
    registry = 0
    ambiguous = 0
    total_payable = 0.0
    flagged_value = 0.0
    cost_total = 0.0
    baseline_cost_total = 0.0

    fe = FraudEvaluation(threshold=fraud_threshold)
    by_type: dict[str, dict] = {}

    # Guardrails
    green_on_fraud = 0        # a truly fraudulent claim auto-settled -> the bad case
    false_decline = 0         # a clean claim repudiated

    for pc in processed:
        r = pc.record
        c = pc.claim
        band = r.band or Band.RED

        tats.append(r.tat_hours)
        baselines.append(r.baseline_tat_hours)
        band_counts[band.value] += 1

        if BAND_SURVEY_RATE[band] >= 1.0:
            surveys += 1
        elif band is Band.AMBER:
            surveys += BAND_SURVEY_RATE[band]

        if r.verification and r.verification.source.value == "REGISTRY":
            registry += 1
        if r.coverage:
            if r.coverage.ambiguous:
                ambiguous += 1
            if r.coverage.payable:
                total_payable += r.coverage.net_payable
            else:
                rep.repudiated += 1
                # A false decline is a claim that should have been paid on its
                # facts but was not -- not merely any repudiation.
                if getattr(c, "_should_pay", True):
                    false_decline += 1

        # ---- cost model ----
        cost_total += (COST_PLATFORM_PER_CLAIM
                       + BAND_ADJUSTER_TOUCHES[band] * COST_ADJUSTER_TOUCH
                       + BAND_SURVEY_RATE[band] * COST_MANUAL_SURVEY)
        baseline_cost_total += (COST_DOC_HANDLING
                                + BASELINE_ADJUSTER_TOUCHES * COST_ADJUSTER_TOUCH
                                + BASELINE_SURVEY_RATE * COST_MANUAL_SURVEY)

        # ---- fraud evaluation (shift-left: scored at FNOL) ----
        score = r.fraud.score if r.fraud else 0.0
        predicted = score >= fraud_threshold
        actual = c._is_fraud
        if predicted and actual:
            fe.true_positives += 1
        elif predicted and not actual:
            fe.false_positives += 1
        elif not predicted and actual:
            fe.false_negatives += 1
        else:
            fe.true_negatives += 1

        if predicted and r.coverage and r.coverage.payable:
            flagged_value += r.coverage.net_payable

        if actual:
            ft = c._fraud_type or "UNKNOWN"
            bucket = by_type.setdefault(ft, {"total": 0, "detected": 0,
                                             "auto_settled": 0})
            bucket["total"] += 1
            if predicted:
                bucket["detected"] += 1
            if band is Band.GREEN:
                bucket["auto_settled"] += 1
                green_on_fraud += 1

    n = len(processed)
    rep.band_counts = band_counts
    rep.band_share = {k: v / n for k, v in band_counts.items()}
    rep.tat_median = statistics.median(tats)
    rep.tat_p90 = percentile(tats, 0.90)
    rep.tat_mean = statistics.mean(tats)
    rep.baseline_median = statistics.median(baselines)
    rep.baseline_p90 = percentile(baselines, 0.90)
    rep.baseline_mean = statistics.mean(baselines)
    rep.survey_rate = surveys / n
    rep.stp_rate = band_counts[Band.GREEN.value] / n
    rep.registry_share = registry / n
    rep.ambiguous_share = ambiguous / n
    rep.total_payable = total_payable
    rep.fraud_flagged_value = flagged_value
    rep.cost_per_claim = cost_total / n
    rep.baseline_cost_per_claim = baseline_cost_total / n
    rep.fraud = fe
    rep.fraud_by_type = by_type
    rep.concurrency_speedup = concurrency_speedup

    for ft, b in by_type.items():
        b["detection_rate"] = round(b["detected"] / b["total"], 4) if b["total"] else 0.0

    rep.guardrails = {
        "fraud_auto_settled_rate": green_on_fraud / max(1, sum(
            b["total"] for b in by_type.values())),
        "false_decline_rate": false_decline / n,
        "green_share": rep.stp_rate,
    }
    return rep


def pr_curve(processed: list) -> list[dict]:
    """Precision/recall across candidate investigation thresholds."""
    out = []
    for t in PR_CURVE_POINTS:
        f = evaluate(processed, fraud_threshold=t).fraud
        out.append({
            "threshold": t,
            "precision": round(f.precision, 4),
            "recall": round(f.recall, 4),
            "f1": round(f.f1, 4),
            "flagged": f.true_positives + f.false_positives,
        })
    return out


def format_report(rep: KPIReport, curve: list[dict] | None = None) -> str:
    """Human-readable console report."""
    d = rep.to_dict()
    L: list[str] = []
    add = L.append

    add("=" * 74)
    add("  ClaimSetu - end-to-end run report")
    add("=" * 74)
    add(f"  Claims processed                 {d['processed']:>12,}")
    add("")
    add("  BAND MIX  (the headline KPI - not average TAT)")
    for b in ("GREEN", "AMBER", "RED"):
        add(f"    {b:<8} {d['band_counts'][b]:>6,}   {d['band_share'][b]:>7.1%}")
    add("")
    add("  TURNAROUND TIME")
    add(f"    Median          {d['tat_median_days']:>8.2f} d   "
        f"(baseline {d['baseline_median_days']:.2f} d)   "
        f"-{d['tat_reduction_median']:.1%}")
    add(f"    P90             {d['tat_p90_days']:>8.2f} d   "
        f"(baseline {d['baseline_p90_days']:.2f} d)   "
        f"-{d['tat_reduction_p90']:.1%}")
    add("")
    add("  OPERATIONS")
    add(f"    Straight-through processing    {d['stp_rate']:>8.1%}")
    add(f"    Physical survey rate           {d['survey_rate']:>8.1%}   "
        f"(baseline {d['baseline_survey_rate']:.0%})")
    add(f"    Registry-verified identity     {d['registry_share']:>8.1%}")
    add(f"    Manual referral (ambiguous)    {d['ambiguous_share']:>8.1%}")
    add(f"    Repudiated                     {d['repudiated']:>8,}")
    add(f"    Fan-out concurrency speed-up   {d['concurrency_speedup']:>8.2f}x")
    add("")
    add("  COST (loss-adjustment expense per claim)")
    add(f"    ClaimSetu       Rs {d['cost_per_claim']:>10,.0f}")
    add(f"    Baseline        Rs {d['baseline_cost_per_claim']:>10,.0f}")
    add(f"    Reduction          {d['cost_reduction']:>10.1%}")
    add("")
    if "fraud_detection" in d:
        f = d["fraud_detection"]
        add("  FRAUD DETECTION AT FNOL  (shift-left: pre-settlement, not post)")
        add(f"    Threshold                      {f['threshold']:>8.2f}")
        add(f"    Precision                      {f['precision']:>8.1%}")
        add(f"    Recall                         {f['recall']:>8.1%}")
        add(f"    F1                             {f['f1']:>8.3f}")
        add(f"    TP / FP / FN            {f['true_positives']:>5,} / "
            f"{f['false_positives']:,} / {f['false_negatives']:,}")
        add(f"    Value on flagged claims  Rs {d['fraud_flagged_value']:>12,.0f}")
        add("")
        if d["fraud_by_type"]:
            add("    By planted archetype:")
            for ft, b in sorted(d["fraud_by_type"].items()):
                add(f"      {ft:<12} {b['detected']:>3}/{b['total']:<3} detected "
                    f"({b.get('detection_rate', 0):.0%})   "
                    f"auto-settled: {b['auto_settled']}")
            add("")
    if curve:
        add("  OPERATING POINT  (threshold is a governed choice, not a constant)")
        add("      thr    precision   recall      F1   flagged")
        for pt in curve:
            mark = "  <-- in use" if abs(pt["threshold"] - rep.fraud.threshold) < 1e-9 else ""
            add(f"     {pt['threshold']:.2f}     {pt['precision']:>7.1%} "
                f"{pt['recall']:>8.1%} {pt['f1']:>7.3f}   {pt['flagged']:>5}{mark}")
        add("")
    add("  GUARDRAILS  (must not degrade)")
    g = d["guardrails"]
    add(f"    Fraudulent claims auto-settled {g['fraud_auto_settled_rate']:>8.2%}")
    add(f"    False-decline rate             {g['false_decline_rate']:>8.2%}")
    add("=" * 74)
    return "\n".join(L)
