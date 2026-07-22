"""Deterministic coverage rules engine.

Architectural principle P2: every rupee-affecting decision is computed here,
by explicit rules with a traceable execution path. No probabilistic model and
no LLM ever holds payment authority. The LLM downstream only renders the
CoverageResult produced here into prose.

Depreciation follows standard Indian motor own-damage practice.
"""
from __future__ import annotations

from datetime import date

from .models import (
    AssessmentResult,
    CoverageResult,
    DamageItem,
    PartCategory,
    Policy,
    Vehicle,
    VerificationResult,
)

VERSION = "rules-1.4.0"

# Metal-part depreciation by vehicle age (IRDAI-standard slabs).
METAL_DEPRECIATION_SLABS: list[tuple[float, float]] = [
    (0.5, 0.00),
    (1.0, 0.05),
    (2.0, 0.10),
    (3.0, 0.15),
    (4.0, 0.25),
    (5.0, 0.35),
    (10.0, 0.40),
]
METAL_DEPRECIATION_OVER_10 = 0.50

FLAT_DEPRECIATION = {
    PartCategory.PLASTIC: 0.50,      # rubber, nylon, plastic, tyres, batteries
    PartCategory.FIBREGLASS: 0.30,
    PartCategory.GLASS: 0.00,
    PartCategory.LABOUR: 0.00,
}

# A claim is a constructive total loss when repair cost crosses this share of IDV.
TOTAL_LOSS_THRESHOLD = 0.75

EXCLUDED_PERILS_WITHOUT_ADDON = {
    "ENGINE_HYDROSTATIC": "engine_protect",
    "CONSUMABLES": "consumables",
}


def metal_depreciation_rate(age_years: float) -> float:
    """Return the depreciation rate applied to metal parts for a vehicle age."""
    for ceiling, rate in METAL_DEPRECIATION_SLABS:
        if age_years <= ceiling:
            return rate
    return METAL_DEPRECIATION_OVER_10


def depreciation_rate(category: PartCategory, age_years: float,
                      zero_dep: bool) -> float:
    """Depreciation for one part category.

    Zero-depreciation add-on waives part depreciation entirely, which is the
    single most common source of customer dispute when handled inconsistently.
    """
    if zero_dep:
        return 0.0
    if category in FLAT_DEPRECIATION:
        return FLAT_DEPRECIATION[category]
    # METAL and PAINT material follow the age slab.
    return metal_depreciation_rate(age_years)


def compulsory_deductible_for(cc: int) -> float:
    """Statutory compulsory excess by engine capacity."""
    return 2000.0 if cc > 1500 else 1000.0


class CoverageEngine:
    """Evaluates payability and quantum. Pure, deterministic, and traceable."""

    version = VERSION

    def evaluate(
        self,
        *,
        policy: Policy,
        vehicle: Vehicle,
        verification: VerificationResult,
        assessment: AssessmentResult,
        line_costs: dict[str, float],
        labour_total: float,
        paint_total: float,
        loss_date: date,
        peril: str,
        third_party_injury: bool,
    ) -> CoverageResult:
        trace: list[str] = []
        clauses: list[str] = []
        ambiguous = False

        # ---------------- Gate 1: policy in force ----------------
        if not policy.in_force(loss_date):
            trace.append(
                f"Policy {policy.policy_no} not in force on {loss_date} "
                f"(cover {policy.inception} to {policy.expiry})."
            )
            return self._repudiate(
                "POLICY_NOT_IN_FORCE", trace,
                ["Sec 1: Own Damage - period of insurance"])
        trace.append(f"Policy in force on {loss_date}. [OK]")
        clauses.append("Sec 1: Own Damage - period of insurance")

        # ---------------- Gate 2: own-damage cover exists ----------------
        if not policy.own_damage and peril != "THIRD_PARTY":
            trace.append("Policy is liability-only; own-damage peril not covered.")
            return self._repudiate(
                "NO_OWN_DAMAGE_COVER", trace,
                ["Sec 1: Own Damage - scope"])

        # ---------------- Gate 3: driver licence validity ----------------
        if not verification.licence_ok:
            trace.append("Driving licence invalid or expired at date of loss.")
            return self._repudiate(
                "INVALID_LICENCE", trace,
                ["General Exceptions: driver holding a valid licence"])
        trace.append("Driving licence valid at date of loss. [OK]")
        clauses.append("General Exceptions: driver holding a valid licence")

        # ---------------- Gate 4: vehicle identity ----------------
        if not verification.vehicle_ok:
            trace.append("Vehicle identity could not be reconciled with the registry.")
            ambiguous = True
            trace.append("-> flagged ambiguous: manual referral required.")

        # ---------------- Gate 5: add-on dependent perils ----------------
        required_addon = EXCLUDED_PERILS_WITHOUT_ADDON.get(peril)
        if required_addon and not getattr(policy, required_addon, False):
            trace.append(
                f"Peril {peril} requires the {required_addon} add-on, not held.")
            return self._repudiate(
                f"EXCLUDED_PERIL_{peril}", trace,
                [f"Exclusions: {peril} without {required_addon} cover"])

        # ---------------- Quantum: gross assessed ----------------
        age = vehicle.age_years(loss_date)
        trace.append(f"Vehicle age at loss: {age:.2f} years.")

        gross_parts = 0.0
        total_depreciation = 0.0
        by_item: list[tuple[DamageItem, float, float]] = []

        for item in assessment.items:
            cost = line_costs.get(item.part, 0.0)
            if not item.replace:
                # Repair rather than replace. The cost is real -- consumables,
                # partial refinishing, denting -- and the index has already
                # discounted it to the repair fraction, so it is taken as
                # priced. Depreciation does not apply: nothing was replaced.
                #
                # An earlier version zeroed this entirely, which made the
                # assessed total fall *outside* the estimate interval the same
                # engine had just produced -- visible to any customer reading
                # their own settlement letter.
                gross_parts += cost
                by_item.append((item, cost, 0.0))
                trace.append(
                    f"  {item.part} ({item.category.value}): repaired, "
                    f"Rs {cost:,.0f}, no depreciation (part not replaced)")
                continue
            rate = depreciation_rate(item.category, age, policy.zero_dep)
            dep = cost * rate
            gross_parts += cost
            total_depreciation += dep
            by_item.append((item, cost, dep))
            trace.append(
                f"  {item.part} ({item.category.value}): part Rs {cost:,.0f}, "
                f"depreciation {rate:.0%} = Rs {dep:,.0f}")

        if policy.zero_dep:
            clauses.append("Add-on: Zero Depreciation - part depreciation waived")
            trace.append("Zero-depreciation add-on held: part depreciation waived.")

        # Paint: material component depreciates at the metal rate unless zero-dep.
        paint_dep_rate = 0.0 if policy.zero_dep else metal_depreciation_rate(age)
        paint_material = paint_total * 0.75  # conventional 75/25 material/labour split
        paint_dep = paint_material * paint_dep_rate
        total_depreciation += paint_dep
        trace.append(
            f"Paint Rs {paint_total:,.0f} (material Rs {paint_material:,.0f}), "
            f"depreciation {paint_dep_rate:.0%} = Rs {paint_dep:,.0f}")

        gross_assessed = gross_parts + labour_total + paint_total
        trace.append(
            f"Gross assessed = parts Rs {gross_parts:,.0f} + labour "
            f"Rs {labour_total:,.0f} + paint Rs {paint_total:,.0f} "
            f"= Rs {gross_assessed:,.0f}")

        # ---------------- Total loss test ----------------
        total_loss = gross_assessed > TOTAL_LOSS_THRESHOLD * policy.idv
        salvage = 0.0
        if total_loss:
            trace.append(
                f"Repair cost exceeds {TOTAL_LOSS_THRESHOLD:.0%} of IDV "
                f"(Rs {policy.idv:,.0f}) -> constructive total loss.")
            clauses.append("Sec 1: Total Loss / Constructive Total Loss")
            salvage = policy.idv * 0.12
            gross_assessed = policy.idv
            total_depreciation = 0.0
            ambiguous = True
            trace.append("-> total loss requires human confirmation of salvage value.")

        # ---------------- Deductibles ----------------
        compulsory = compulsory_deductible_for(vehicle.cc)
        if abs(compulsory - policy.compulsory_deductible) > 1e-6:
            trace.append(
                f"Note: policy records compulsory excess Rs "
                f"{policy.compulsory_deductible:,.0f}; statutory for {vehicle.cc}cc "
                f"is Rs {compulsory:,.0f}. Applying the higher.")
            compulsory = max(compulsory, policy.compulsory_deductible)
        deductible = compulsory + policy.voluntary_deductible
        clauses.append("Sec 1: Compulsory and voluntary deductible")
        trace.append(
            f"Deductible = compulsory Rs {compulsory:,.0f} + voluntary "
            f"Rs {policy.voluntary_deductible:,.0f} = Rs {deductible:,.0f}")

        # ---------------- Net payable ----------------
        net = gross_assessed - total_depreciation - deductible - salvage
        net = max(net, 0.0)
        trace.append(
            f"Net payable = Rs {gross_assessed:,.0f} - depreciation "
            f"Rs {total_depreciation:,.0f} - deductible Rs {deductible:,.0f} "
            f"- salvage Rs {salvage:,.0f} = Rs {net:,.0f}")

        # ---------------- Ambiguity triggers -> manual referral ----------------
        if third_party_injury:
            ambiguous = True
            trace.append("Third-party injury present -> statutory handling, manual referral.")
            clauses.append("Sec 2: Liability to Third Parties")

        if policy.days_since_inception(loss_date) <= 15:
            ambiguous = True
            trace.append(
                f"Loss occurred {policy.days_since_inception(loss_date)} days after "
                "inception -> early-claim referral.")

        if net > 0.60 * policy.idv and not total_loss:
            ambiguous = True
            trace.append("Payable exceeds 60% of IDV without total loss -> referral.")

        return CoverageResult(
            payable=True,
            gross_assessed=round(gross_assessed, 2),
            depreciation=round(total_depreciation, 2),
            deductible=round(deductible, 2),
            salvage=round(salvage, 2),
            net_payable=round(net, 2),
            total_loss=total_loss,
            ambiguous=ambiguous,
            repudiation_reason=None,
            clauses=clauses,
            trace=trace,
        )

    @staticmethod
    def _repudiate(reason: str, trace: list[str],
                   clauses: list[str]) -> CoverageResult:
        return CoverageResult(
            payable=False,
            gross_assessed=0.0,
            depreciation=0.0,
            deductible=0.0,
            salvage=0.0,
            net_payable=0.0,
            total_loss=False,
            ambiguous=True,          # repudiation always gets human sign-off
            repudiation_reason=reason,
            clauses=clauses,
            trace=trace,
        )
