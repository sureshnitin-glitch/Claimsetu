"""Core domain models for ClaimSetu.

Deliberately plain dataclasses: the orchestration layer is the product, and it
should not be coupled to any particular persistence or ORM choice.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import date, datetime
from enum import Enum
from typing import Any


# --------------------------------------------------------------------------
# Enumerations
# --------------------------------------------------------------------------

class Band(str, Enum):
    """Confidence band that governs how a claim is handled."""
    GREEN = "GREEN"
    AMBER = "AMBER"
    RED = "RED"


class ClaimState(str, Enum):
    """States in the claim state machine. TAT is the sum of time in states."""
    REGISTERED = "REGISTERED"
    EVIDENCE_COMPLETE = "EVIDENCE_COMPLETE"
    UNDER_ASSESSMENT = "UNDER_ASSESSMENT"
    SCORED = "SCORED"
    ROUTED_GREEN = "ROUTED_GREEN"
    ROUTED_AMBER = "ROUTED_AMBER"
    ROUTED_RED = "ROUTED_RED"
    IN_REPAIR = "IN_REPAIR"
    SETTLED = "SETTLED"
    REPUDIATED = "REPUDIATED"


class PartCategory(str, Enum):
    """Depreciation treatment under Indian motor OD practice depends on this."""
    METAL = "METAL"
    PLASTIC = "PLASTIC"     # incl. rubber, nylon, tyres, batteries -> 50% flat
    FIBREGLASS = "FIBREGLASS"  # 30% flat
    GLASS = "GLASS"         # nil depreciation
    PAINT = "PAINT"         # material component depreciated as metal
    LABOUR = "LABOUR"       # never depreciated


class Severity(str, Enum):
    MINOR = "MINOR"
    MODERATE = "MODERATE"
    SEVERE = "SEVERE"


class VerificationSource(str, Enum):
    """P1: verified data beats extracted data."""
    REGISTRY = "REGISTRY"   # DigiLocker / VAHAN / Sarathi - authoritative
    OCR = "OCR"             # degraded fallback path
    UNVERIFIED = "UNVERIFIED"


# --------------------------------------------------------------------------
# Reference entities
# --------------------------------------------------------------------------

@dataclass
class Vehicle:
    registration: str
    make: str
    model: str
    variant_class: str            # HATCH / SEDAN / SUV / LUXURY
    cc: int
    registration_date: date
    owner_id: str
    idv: float                    # insured declared value

    def age_years(self, on: date) -> float:
        return (on - self.registration_date).days / 365.25


@dataclass
class Policy:
    policy_no: str
    insurer: str
    registration: str
    holder_id: str
    inception: date
    expiry: date
    idv: float
    own_damage: bool = True
    zero_dep: bool = False
    engine_protect: bool = False
    consumables: bool = False
    ncb_pct: int = 0
    compulsory_deductible: float = 1000.0
    voluntary_deductible: float = 0.0

    def in_force(self, on: date) -> bool:
        return self.inception <= on <= self.expiry

    def days_since_inception(self, on: date) -> int:
        return (on - self.inception).days


@dataclass
class Garage:
    garage_id: str
    name: str
    city: str
    city_tier: int                # 1 / 2 / 3
    network: bool                 # cashless network member
    shop_rate: float              # labour rate per hour
    # Behavioural ground truth used only by the synthetic generator; the engine
    # must *infer* inflation from data, never read this field.
    _true_inflation: float = 1.0


@dataclass
class Surveyor:
    surveyor_id: str
    name: str
    licence_no: str
    city: str


@dataclass
class Person:
    person_id: str
    name: str
    licence_no: str
    licence_valid_until: date
    account_hash: str


# --------------------------------------------------------------------------
# Claim-side objects
# --------------------------------------------------------------------------

@dataclass
class DamageItem:
    """One detected damaged part."""
    part: str
    category: PartCategory
    severity: Severity
    replace: bool                 # replace vs repair
    labour_hours: float
    cv_confidence: float          # model confidence for this detection


@dataclass
class MediaAsset:
    """A photograph submitted with the claim."""
    asset_id: str
    angle: str
    quality: float                # 0-1, from on-device quality gate
    perceptual_hash: str          # damage-region hash, for cross-claim matching
    exif_consistent: bool
    device_attested: bool
    synthetic_score: float        # generative-image detector output, 0-1


@dataclass
class Claim:
    claim_id: str
    policy_no: str
    registration: str
    claimant_id: str
    driver_id: str
    loss_date: date
    reported_at: datetime
    peril: str                    # COLLISION / THEFT / FIRE / FLOOD / THIRD_PARTY
    garage_id: str | None
    surveyor_id: str | None
    media: list[MediaAsset] = field(default_factory=list)
    declared_damage: list[DamageItem] = field(default_factory=list)
    third_party_injury: bool = False
    # Ground truth for evaluation only - never read by the engine.
    _is_fraud: bool = False
    _fraud_type: str | None = None
    # Whether the claim *ought* to be paid on its underlying facts. A
    # repudiation is only a false decline if this is True; repudiating a claim
    # with a genuinely expired licence is a correct decision, not an error.
    _should_pay: bool = True


# --------------------------------------------------------------------------
# Engine outputs
# --------------------------------------------------------------------------

@dataclass
class VerificationResult:
    identity_ok: bool
    vehicle_ok: bool
    licence_ok: bool
    policy_ok: bool
    source: VerificationSource
    confidence: float
    notes: list[str] = field(default_factory=list)


@dataclass
class AssessmentResult:
    items: list[DamageItem]
    overall_severity: Severity
    structural_suspicion: bool
    confidence: float
    notes: list[str] = field(default_factory=list)


@dataclass
class PriceEstimate:
    parts_total: float
    labour_total: float
    paint_total: float
    subtotal: float
    interval_low: float
    interval_high: float
    confidence: float
    lines: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def interval_width_ratio(self) -> float:
        if self.subtotal <= 0:
            return 1.0
        return (self.interval_high - self.interval_low) / self.subtotal


@dataclass
class FraudSignal:
    name: str
    score: float                  # 0-1 contribution
    weight: float
    explanation: str
    entities: list[str] = field(default_factory=list)


@dataclass
class FraudResult:
    score: float                  # 0-1 aggregate
    signals: list[FraudSignal] = field(default_factory=list)
    subgraph_nodes: list[str] = field(default_factory=list)
    subgraph_edges: list[tuple[str, str]] = field(default_factory=list)

    def narrative(self) -> str:
        """Investigator-readable explanation. A score alone is not actionable."""
        if not self.signals:
            return "No network anomaly detected."
        parts = [f"{s.name}: {s.explanation}" for s in
                 sorted(self.signals, key=lambda x: -x.score * x.weight)]
        return " | ".join(parts)


@dataclass
class CoverageResult:
    """Output of the deterministic rules engine. Owns every monetary decision."""
    payable: bool
    gross_assessed: float
    depreciation: float
    deductible: float
    salvage: float
    net_payable: float
    total_loss: bool
    ambiguous: bool                # triggers manual referral
    repudiation_reason: str | None
    clauses: list[str] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)


@dataclass
class RoutingResult:
    band: Band
    signals: dict[str, float]
    hard_fails: list[str]
    rationale: str


@dataclass
class DecisionRecord:
    """Append-only audit record. Every decision must be reconstructable."""
    claim_id: str
    state: ClaimState
    band: Band | None
    verification: VerificationResult | None
    assessment: AssessmentResult | None
    estimate: PriceEstimate | None
    fraud: FraudResult | None
    coverage: CoverageResult | None
    routing: RoutingResult | None
    engine_versions: dict[str, str]
    timings_ms: dict[str, float]
    tat_hours: float
    baseline_tat_hours: float
    customer_explanation: str
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        def conv(o: Any) -> Any:
            if isinstance(o, (date, datetime)):
                return o.isoformat()
            if isinstance(o, Enum):
                return o.value
            if isinstance(o, tuple):
                return list(o)
            return o

        def walk(o: Any) -> Any:
            if isinstance(o, dict):
                return {k: walk(v) for k, v in o.items() if not k.startswith("_")}
            if isinstance(o, list):
                return [walk(v) for v in o]
            return conv(o)

        return walk(asdict(self))
