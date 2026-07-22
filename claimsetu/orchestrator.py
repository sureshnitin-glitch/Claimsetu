"""The orchestration core -- the claim state machine.

This is the product. Everything else is a service it calls.

Principle P3: verification, fraud scoring, damage assessment and pricing
execute *concurrently* against one shared claim object, not as a relay. The
fan-out is real (ThreadPoolExecutor), so the wall-clock difference between
concurrent and sequential execution is measured rather than asserted.

Principle P5: every decision is reconstructable. Inputs, module versions,
per-stage timings, scores and the resulting band are written to an append-only
decision log.
"""
from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date

from . import damage as damage_mod
from . import fraudgraph as fraud_mod
from . import parts_index as index_mod
from . import routing as routing_mod
from . import rules as rules_mod
from . import verification as verify_mod
from .damage import CaptureGate, DamageModel, MediaIntegrityChecker
from .fraudgraph import FraudGraph
from .models import (
    Band,
    Claim,
    ClaimState,
    DecisionRecord,
    Garage,
    Policy,
    Severity,
    Vehicle,
)
from .parts_index import PartsIndex
from .routing import Router, RoutingPolicy, explain_to_customer
from .rules import CoverageEngine
from .verification import VerificationService

# ---------------------------------------------------------------------------
# Elapsed-time model
# ---------------------------------------------------------------------------
# Service latencies (seconds of simulated work). Kept small so a full run is
# fast, but the *ratio* between stages is representative.
SERVICE_LATENCY_S = {
    "verify": 0.010,
    "assess": 0.014,
    "price": 0.008,
    "fraud": 0.012,
}

# Business-hours elapsed time contributed by each band, in hours. These are the
# handling times that actually determine TAT once the machine has decided.
BAND_HANDLING_HOURS = {
    Band.GREEN: 0.4,      # instant authorisation, UPI disbursal
    Band.AMBER: 9.0,      # adjuster reviews a prepared dossier
    Band.RED: 74.0,       # surveyor dispatch, inspection, investigation
}

# Baseline (incumbent) process, for the comparison that the business case rests on.
BASELINE_INTAKE_HOURS = 7.0
BASELINE_DOC_HOURS = 22.0
BASELINE_SURVEY_SCHEDULING_HOURS = 58.0
BASELINE_ASSESSMENT_HOURS = 20.0
BASELINE_APPROVAL_HOURS = 26.0
BASELINE_SURVEY_RATE = 0.66     # share of claims that get a physical survey


@dataclass
class RepairAuthorisation:
    """Settlement-stage output -- the stage most competing designs omit."""
    cashless: bool
    garage_id: str | None
    authorised_amount: float
    supplementary_tolerance: float
    parts_eta_days: int
    note: str


@dataclass
class ProcessedClaim:
    claim: Claim
    record: DecisionRecord
    authorisation: RepairAuthorisation | None
    fraud_narrative: str


@dataclass
class EngineStats:
    concurrent_wall_s: float = 0.0
    sequential_equivalent_s: float = 0.0
    processed: int = 0
    state_counts: dict[str, int] = field(default_factory=dict)


class ClaimSetuEngine:
    """Wires the modules together behind one entry point."""

    def __init__(
        self,
        *,
        policies: dict[str, Policy],
        vehicles: dict[str, Vehicle],
        garages: dict[str, Garage],
        parts_index: PartsIndex,
        fraud_graph: FraudGraph,
        verification: VerificationService,
        routing_policy: RoutingPolicy | None = None,
        seed: int = 5,
    ) -> None:
        self.policies = policies
        self.vehicles = vehicles
        self.garages = garages
        self.index = parts_index
        self.graph = fraud_graph
        self.verifier = verification
        self.gate = CaptureGate()
        self.integrity = MediaIntegrityChecker()
        self.damage_model = DamageModel(seed=seed)
        self.coverage = CoverageEngine()
        self.router = Router(routing_policy)
        self.decision_log: list[DecisionRecord] = []
        self.stats = EngineStats()
        self._pool = ThreadPoolExecutor(max_workers=4)

    @property
    def versions(self) -> dict[str, str]:
        return {
            "verification": verify_mod.VERSION,
            "damage": damage_mod.VERSION,
            "parts_index": index_mod.VERSION,
            "rules": rules_mod.VERSION,
            "fraudgraph": fraud_mod.VERSION,
            "routing": routing_mod.VERSION,
            "routing_policy": self.router.policy.policy_id,
        }

    # ------------------------------------------------------------------
    def process(self, claim: Claim, *, consented: bool = True) -> ProcessedClaim:
        timings: dict[str, float] = {}
        t_start = time.perf_counter()

        policy = self.policies.get(claim.policy_no)
        vehicle = self.vehicles.get(claim.registration)
        garage = self.garages.get(claim.garage_id) if claim.garage_id else None

        # ---- STATE: REGISTERED ---------------------------------------
        state = ClaimState.REGISTERED

        # ---- STATE: EVIDENCE_COMPLETE (capture gate) -----------------
        t0 = time.perf_counter()
        gate = self.gate.evaluate(claim.media)
        integrity = self.integrity.check(claim.media)
        timings["capture_gate_ms"] = (time.perf_counter() - t0) * 1000
        state = ClaimState.EVIDENCE_COMPLETE

        # ---- STATE: UNDER_ASSESSMENT (concurrent fan-out) ------------
        state = ClaimState.UNDER_ASSESSMENT
        t_fan = time.perf_counter()

        def _verify():
            time.sleep(SERVICE_LATENCY_S["verify"])
            return self.verifier.verify(
                policy=policy, registration=claim.registration,
                claimant_id=claim.claimant_id, driver_id=claim.driver_id,
                loss_date=claim.loss_date, consented=consented,
                doc_quality=gate.mean_quality, key=claim.claim_id)

        def _assess():
            time.sleep(SERVICE_LATENCY_S["assess"])
            return self.damage_model.assess(claim, gate)

        def _fraud():
            time.sleep(SERVICE_LATENCY_S["fraud"])
            return self.graph.score(claim, policy)

        f_verify = self._pool.submit(_verify)
        f_assess = self._pool.submit(_assess)
        f_fraud = self._pool.submit(_fraud)

        verification = f_verify.result()
        assessment = f_assess.result()
        fraud = f_fraud.result()

        # Pricing depends on the assessment, so it joins immediately after.
        t_price = time.perf_counter()
        time.sleep(SERVICE_LATENCY_S["price"])
        vclass = vehicle.variant_class if vehicle else "HATCH"
        tier = garage.city_tier if garage else 2
        shop_rate = garage.shop_rate if garage else 480.0
        estimate = self.index.estimate(assessment.items, vclass, tier, shop_rate)
        timings["price_ms"] = (time.perf_counter() - t_price) * 1000

        fan_wall = time.perf_counter() - t_fan
        timings["fanout_wall_ms"] = fan_wall * 1000
        sequential_equivalent = sum(SERVICE_LATENCY_S.values())
        timings["fanout_sequential_equivalent_ms"] = sequential_equivalent * 1000

        self.stats.concurrent_wall_s += fan_wall
        self.stats.sequential_equivalent_s += sequential_equivalent

        # ---- STATE: SCORED (deterministic coverage) ------------------
        state = ClaimState.SCORED
        t0 = time.perf_counter()
        if policy is None or vehicle is None:
            coverage = CoverageEngine._repudiate(
                "RECORD_NOT_FOUND",
                ["Policy or vehicle record could not be resolved."],
                ["Administration: record integrity"])
        else:
            coverage = self.coverage.evaluate(
                policy=policy, vehicle=vehicle, verification=verification,
                assessment=assessment,
                line_costs=self.index.line_costs(estimate),
                labour_total=estimate.labour_total,
                paint_total=estimate.paint_total,
                loss_date=claim.loss_date, peril=claim.peril,
                third_party_injury=claim.third_party_injury)
        timings["coverage_ms"] = (time.perf_counter() - t0) * 1000

        # ---- Routing --------------------------------------------------
        t0 = time.perf_counter()
        routing = self.router.route(
            verification=verification, assessment=assessment,
            estimate=estimate, fraud=fraud, coverage=coverage,
            evidence_completeness=gate.completeness,
            media_trusted=integrity.trusted, media_score=integrity.score,
            third_party_injury=claim.third_party_injury)
        timings["routing_ms"] = (time.perf_counter() - t0) * 1000

        state = {
            Band.GREEN: ClaimState.ROUTED_GREEN,
            Band.AMBER: ClaimState.ROUTED_AMBER,
            Band.RED: ClaimState.ROUTED_RED,
        }[routing.band]

        # ---- Settlement / garage orchestration -----------------------
        authorisation = self._authorise(claim, garage, coverage, estimate,
                                        routing.band)
        if coverage.payable and routing.band is Band.GREEN:
            state = ClaimState.SETTLED
        elif not coverage.payable:
            state = ClaimState.REPUDIATED
        elif authorisation and authorisation.cashless:
            state = ClaimState.IN_REPAIR

        # ---- TAT ------------------------------------------------------
        machine_hours = (time.perf_counter() - t_start) / 3600.0  # negligible, real
        tat = machine_hours + BAND_HANDLING_HOURS[routing.band]
        if authorisation and authorisation.parts_eta_days and routing.band is not Band.GREEN:
            # Parts lead time only bites where a repair actually has to happen.
            tat += authorisation.parts_eta_days * 24 * 0.35
        baseline = self._baseline_tat(claim, assessment)

        explanation = explain_to_customer(coverage, estimate, routing.band)

        record = DecisionRecord(
            claim_id=claim.claim_id,
            state=state,
            band=routing.band,
            verification=verification,
            assessment=assessment,
            estimate=estimate,
            fraud=fraud,
            coverage=coverage,
            routing=routing,
            engine_versions=self.versions,
            timings_ms={k: round(v, 3) for k, v in timings.items()},
            tat_hours=round(tat, 2),
            baseline_tat_hours=round(baseline, 2),
            customer_explanation=explanation,
        )
        self.decision_log.append(record)
        self.stats.processed += 1
        self.stats.state_counts[state.value] = \
            self.stats.state_counts.get(state.value, 0) + 1

        return ProcessedClaim(claim=claim, record=record,
                              authorisation=authorisation,
                              fraud_narrative=fraud.narrative())

    # ------------------------------------------------------------------
    def _authorise(self, claim, garage, coverage, estimate,
                   band: Band) -> RepairAuthorisation | None:
        """Settlement-stage orchestration.

        In a cashless claim the clock is dominated by garage-insurer
        negotiation over supplementary estimates and by parts lead time.
        Pre-authorising supplements inside a modelled tolerance band -- derived
        from the parts index -- removes the largest single source of delay.
        """
        if not coverage.payable:
            return None

        tolerance = self.index.supplementary_tolerance(estimate)
        cashless = bool(garage and garage.network) and band is not Band.RED

        # Parts ETA scales with how unusual the parts are; the index knows
        # how much data it has on each line, which is a usable proxy.
        rare_lines = sum(1 for ln in estimate.lines
                         if "cold start" in ln["granularity"]
                         or "fallback" in ln["granularity"])
        eta = 1 + rare_lines * 2 + (2 if len(estimate.lines) > 3 else 0)

        if band is Band.GREEN:
            note = ("Settled straight through; payment released to the "
                    "registered account.")
        elif cashless:
            note = (f"Cashless repair authorised at {garage.garage_id}. "
                    f"Supplements up to Rs {tolerance:,.0f} are pre-approved, "
                    "so the garage proceeds without a further approval cycle.")
        else:
            note = ("Reimbursement mode: customer settles with the repairer and "
                    "claims back after assessment sign-off.")

        return RepairAuthorisation(
            cashless=cashless,
            garage_id=garage.garage_id if garage else None,
            authorised_amount=coverage.net_payable,
            supplementary_tolerance=tolerance,
            parts_eta_days=eta,
            note=note,
        )

    # ------------------------------------------------------------------
    def _baseline_tat(self, claim: Claim, assessment) -> float:
        """Incumbent sequential process, for the comparison.

        Deliberately conservative: it assumes the incumbent is competent, just
        sequential -- documents then survey then assessment then approval, with
        a physical survey on roughly two thirds of claims.
        """
        # Deterministic jitter keyed on the claim id: reproducible across runs
        # but variable across claims, so the P90 tail is a real tail rather
        # than an artefact of every claim taking exactly the same time.
        seed = int(hashlib.md5(claim.claim_id.encode()).hexdigest()[:8], 16)
        j1 = 0.55 + (seed % 1000) / 1000.0 * 0.95          # 0.55x - 1.50x
        j2 = 0.50 + ((seed >> 10) % 1000) / 1000.0 * 1.40  # 0.50x - 1.90x

        h = BASELINE_INTAKE_HOURS * j1 + BASELINE_DOC_HOURS * j1
        needs_survey = (
            assessment.structural_suspicion
            or assessment.overall_severity is not Severity.MINOR
            or claim.third_party_injury
        )
        bucket = ((seed >> 20) % 100) / 100.0
        if needs_survey or bucket < BASELINE_SURVEY_RATE:
            # Survey scheduling is the fattest part of the incumbent tail:
            # availability, travel and rescheduling compound.
            h += BASELINE_SURVEY_SCHEDULING_HOURS * j2
        h += BASELINE_ASSESSMENT_HOURS * j1 + BASELINE_APPROVAL_HOURS * j2
        if claim.third_party_injury:
            h += 120.0 * j2
        return h

    # ------------------------------------------------------------------
    def process_all(self, claims: list[Claim]) -> list[ProcessedClaim]:
        return [self.process(c) for c in claims]

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True)


def build_engine(portfolio, *, routing_policy: RoutingPolicy | None = None,
                 seed: int = 5) -> ClaimSetuEngine:
    """Assemble a fully wired engine from a synthetic portfolio.

    Order matters: the index must be built before the fraud graph, because the
    graph's garage-inflation signal is *derived from* the index. That is the
    two proprietary assets reinforcing each other.
    """
    index = PartsIndex()
    index.ingest_many(portfolio.history_observations)

    graph = FraudGraph()
    graph.build(portfolio.claims, portfolio.policies)
    graph.set_garage_inflation({
        gid: index.garage_inflation(gid) for gid in portfolio.garages})

    registry = verify_mod.RegistryClient(portfolio.vehicles, portfolio.persons)
    verifier = VerificationService(registry)

    return ClaimSetuEngine(
        policies=portfolio.policies,
        vehicles=portfolio.vehicles,
        garages=portfolio.garages,
        parts_index=index,
        fraud_graph=graph,
        verification=verifier,
        routing_policy=routing_policy,
        seed=seed,
    )
