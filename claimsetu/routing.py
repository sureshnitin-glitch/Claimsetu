"""Confidence aggregation and banded routing.

The most examinable design decision in the platform. Six independent signals
are combined *conservatively* -- the worst signal governs -- because the cost
of an incorrect GREEN is asymmetric to the cost of an unnecessary AMBER.

Principle P4: model uncertainty produces a routing decision, never a silently
lower-quality automatic answer. There is no blanket "automation rate"; there
is a band mix and a migration trajectory.

Thresholds are configurable per insurer and per portfolio, and are *governed*
rather than tuned informally: changing one moves both the loss ratio and the
false-decline rate, so every change is a versioned, approved, logged event.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .models import (
    AssessmentResult,
    Band,
    CoverageResult,
    FraudResult,
    PriceEstimate,
    RoutingResult,
    VerificationResult,
    VerificationSource,
)

VERSION = "routing-1.3.0"


@dataclass
class RoutingPolicy:
    """Per-insurer routing configuration. Versioned and auditable."""
    policy_id: str = "default-v1"
    green_auto_ceiling: float = 75_000.0     # rupee ceiling for full STP
    amber_ceiling: float = 250_000.0
    min_signal_for_green: float = 0.72
    max_fraud_for_green: float = 0.20
    # Aligned with the investigation threshold in metrics.py: if we would
    # open an investigation, the claim belongs in RED, not AMBER.
    max_fraud_for_amber: float = 0.60
    max_interval_ratio_green: float = 0.28
    require_registry_for_green: bool = True
    notes: list[str] = field(default_factory=list)


class Router:
    version = VERSION

    def __init__(self, policy: RoutingPolicy | None = None) -> None:
        self.policy = policy or RoutingPolicy()

    def route(
        self,
        *,
        verification: VerificationResult,
        assessment: AssessmentResult,
        estimate: PriceEstimate,
        fraud: FraudResult,
        coverage: CoverageResult,
        evidence_completeness: float,
        media_trusted: bool,
        media_score: float,
        third_party_injury: bool,
    ) -> RoutingResult:
        p = self.policy
        hard_fails: list[str] = []

        # ---- The six routable signals ---------------------------------
        signals = {
            "evidence_sufficiency": round(evidence_completeness * media_score, 3),
            "identity_certainty": round(verification.confidence, 3),
            "assessment_confidence": round(assessment.confidence, 3),
            "fraud_clearance": round(1.0 - fraud.score, 3),
            "coverage_clarity": 0.20 if coverage.ambiguous else 0.95,
            "quantum_certainty": round(estimate.confidence, 3),
        }

        # ---- Hard fails: these force RED regardless of the rest --------
        if not coverage.payable:
            hard_fails.append("coverage repudiated - requires human sign-off")
        if third_party_injury:
            hard_fails.append("third-party injury - statutory handling")
        if assessment.structural_suspicion:
            hard_fails.append("structural damage suspicion - physical survey required")
        if fraud.score > p.max_fraud_for_amber:
            hard_fails.append(f"fraud score {fraud.score:.2f} above investigation threshold")
        if not media_trusted:
            hard_fails.append("media integrity not established - possible adversarial submission")
        if coverage.total_loss:
            hard_fails.append("constructive total loss - salvage confirmation required")

        if hard_fails:
            return RoutingResult(
                band=Band.RED,
                signals=signals,
                hard_fails=hard_fails,
                rationale=("Routed RED on hard fail: " + "; ".join(hard_fails)),
            )

        weakest_name = min(signals, key=lambda k: signals[k])
        weakest = signals[weakest_name]

        # ---- GREEN gate: every condition must hold --------------------
        green_blockers: list[str] = []
        if weakest < p.min_signal_for_green:
            green_blockers.append(
                f"weakest signal {weakest_name}={weakest:.2f} below "
                f"{p.min_signal_for_green:.2f}")
        if coverage.net_payable > p.green_auto_ceiling:
            green_blockers.append(
                f"payable Rs {coverage.net_payable:,.0f} above auto ceiling "
                f"Rs {p.green_auto_ceiling:,.0f}")
        if fraud.score > p.max_fraud_for_green:
            green_blockers.append(
                f"fraud score {fraud.score:.2f} above green threshold "
                f"{p.max_fraud_for_green:.2f}")
        if estimate.interval_width_ratio > p.max_interval_ratio_green:
            green_blockers.append(
                f"estimate interval {estimate.interval_width_ratio:.0%} wider than "
                f"{p.max_interval_ratio_green:.0%}")
        if coverage.ambiguous:
            green_blockers.append("coverage flagged ambiguous by the rules engine")
        if (p.require_registry_for_green
                and verification.source is not VerificationSource.REGISTRY):
            green_blockers.append(
                "identity established by OCR fallback rather than registry")

        if not green_blockers:
            return RoutingResult(
                band=Band.GREEN,
                signals=signals,
                hard_fails=[],
                rationale=(
                    f"All six signals clear (weakest {weakest_name}={weakest:.2f}); "
                    f"payable Rs {coverage.net_payable:,.0f} within auto ceiling; "
                    f"registry-verified identity. Full straight-through processing."),
            )

        # ---- AMBER vs RED ---------------------------------------------
        if coverage.net_payable > p.amber_ceiling:
            return RoutingResult(
                band=Band.RED,
                signals=signals,
                hard_fails=[f"payable Rs {coverage.net_payable:,.0f} above amber ceiling"],
                rationale=(
                    f"High quantum (Rs {coverage.net_payable:,.0f}) routed to survey. "
                    + "; ".join(green_blockers)),
            )

        return RoutingResult(
            band=Band.AMBER,
            signals=signals,
            hard_fails=[],
            rationale=("Green gate not met: " + "; ".join(green_blockers)
                       + ". AI-prepared dossier routed to adjuster."),
        )


def explain_to_customer(coverage: CoverageResult, estimate: PriceEstimate,
                        band: Band) -> str:
    """Render the decision object into customer-facing prose.

    Principle P2 in practice: this function is the *only* place customer-facing
    language is produced, and it can only reference fields that already exist
    on the CoverageResult and PriceEstimate. In production an LLM does this
    rendering, constrained to the same fields, with a post-generation validator
    rejecting any sentence not traceable to one of them. The model never sees
    an empty field it might fill.
    """
    if not coverage.payable:
        reason = (coverage.repudiation_reason or "UNSPECIFIED").replace("_", " ").lower()
        return (
            f"We are unable to admit this claim because the {reason}. "
            f"This decision was made under: {'; '.join(coverage.clauses)}. "
            "A claims officer will review this with you before it is final."
        )

    lines = [
        f"Assessed repair cost: Rs {coverage.gross_assessed:,.0f} "
        f"(indicative range Rs {estimate.interval_low:,.0f} to "
        f"Rs {estimate.interval_high:,.0f}).",
    ]
    if coverage.depreciation > 0:
        lines.append(f"Less depreciation on parts: Rs {coverage.depreciation:,.0f}.")
    else:
        lines.append("No depreciation applied to parts.")
    lines.append(f"Less policy deductible: Rs {coverage.deductible:,.0f}.")
    if coverage.salvage > 0:
        lines.append(f"Less salvage value retained: Rs {coverage.salvage:,.0f}.")
    lines.append(f"Amount payable: Rs {coverage.net_payable:,.0f}.")

    if band is Band.GREEN:
        lines.append("This claim was settled automatically. "
                     "Payment has been released to your registered account.")
    elif band is Band.AMBER:
        lines.append("A claims officer is confirming this assessment and will "
                     "revert shortly.")
    else:
        lines.append("This claim requires a physical survey. A surveyor will "
                     "contact you to arrange an inspection.")

    lines.append("Applicable policy terms: " + "; ".join(coverage.clauses) + ".")
    return " ".join(lines)
