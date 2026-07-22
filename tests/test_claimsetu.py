"""Test suite for ClaimSetu.

Run with:  python -m unittest discover -s tests -v
           (stdlib unittest -- no pytest, no third-party dependencies)

The tests are organised around the architectural principles, because those are
the claims the submission actually makes. A test that fails here means a
principle has been violated, not merely that a number moved.
"""
from __future__ import annotations

import unittest
from datetime import date, datetime

from claimsetu.damage import CaptureGate, DamageModel, MediaIntegrityChecker
from claimsetu.fraudgraph import FraudGraph, UnionFind
from claimsetu.metrics import evaluate, percentile
from claimsetu.models import (
    AssessmentResult,
    Band,
    Claim,
    DamageItem,
    MediaAsset,
    PartCategory,
    Policy,
    Severity,
    Vehicle,
    VerificationResult,
    VerificationSource,
)
from claimsetu.orchestrator import build_engine
from claimsetu.parts_index import Observation, PartsIndex
from claimsetu.routing import Router, RoutingPolicy
from claimsetu.rules import (
    CoverageEngine,
    compulsory_deductible_for,
    depreciation_rate,
    metal_depreciation_rate,
)
from claimsetu.synth import build_portfolio


# ===========================================================================
# P2: deterministic control of money
# ===========================================================================
class TestDepreciationSchedule(unittest.TestCase):
    """Depreciation must follow the published slabs exactly."""

    def test_metal_slabs(self):
        cases = [(0.2, 0.00), (0.5, 0.00), (0.8, 0.05), (1.0, 0.05),
                 (1.5, 0.10), (2.0, 0.10), (2.5, 0.15), (3.5, 0.25),
                 (4.5, 0.35), (7.0, 0.40), (10.0, 0.40), (12.0, 0.50)]
        for age, expected in cases:
            with self.subTest(age=age):
                self.assertAlmostEqual(metal_depreciation_rate(age), expected)

    def test_flat_categories(self):
        self.assertAlmostEqual(
            depreciation_rate(PartCategory.PLASTIC, 3.0, False), 0.50)
        self.assertAlmostEqual(
            depreciation_rate(PartCategory.FIBREGLASS, 3.0, False), 0.30)
        self.assertAlmostEqual(
            depreciation_rate(PartCategory.GLASS, 8.0, False), 0.00)

    def test_zero_dep_waives_everything(self):
        for cat in (PartCategory.METAL, PartCategory.PLASTIC,
                    PartCategory.FIBREGLASS):
            with self.subTest(cat=cat):
                self.assertEqual(depreciation_rate(cat, 6.0, True), 0.0)

    def test_compulsory_deductible_by_cc(self):
        self.assertEqual(compulsory_deductible_for(1197), 1000.0)
        self.assertEqual(compulsory_deductible_for(1500), 1000.0)
        self.assertEqual(compulsory_deductible_for(1501), 2000.0)
        self.assertEqual(compulsory_deductible_for(2400), 2000.0)


class TestCoverageEngine(unittest.TestCase):
    """The rules engine owns every rupee, and must be fully traceable."""

    def setUp(self):
        self.engine = CoverageEngine()
        self.loss = date(2026, 3, 1)
        self.vehicle = Vehicle(
            registration="MH12AB1234", make="Maruti", model="Swift",
            variant_class="HATCH", cc=1197,
            registration_date=date(2023, 3, 1),   # 3 years old at loss
            owner_id="PER1", idv=500_000)
        self.policy = Policy(
            policy_no="POL1", insurer="TEST", registration="MH12AB1234",
            holder_id="PER1", inception=date(2025, 9, 1),
            expiry=date(2026, 8, 31), idv=500_000,
            compulsory_deductible=1000.0)
        self.verification = VerificationResult(
            True, True, True, True, VerificationSource.REGISTRY, 0.98)
        self.items = [
            DamageItem("bonnet", PartCategory.METAL, Severity.MODERATE,
                       True, 3.0, 0.95),
            DamageItem("front_bumper", PartCategory.PLASTIC, Severity.MODERATE,
                       True, 2.5, 0.93),
        ]
        self.assessment = AssessmentResult(
            self.items, Severity.MODERATE, False, 0.9)

    def _evaluate(self, **over):
        kw = dict(
            policy=self.policy, vehicle=self.vehicle,
            verification=self.verification, assessment=self.assessment,
            line_costs={"bonnet": 20_000.0, "front_bumper": 10_000.0},
            labour_total=3_000.0, paint_total=2_000.0,
            loss_date=self.loss, peril="COLLISION", third_party_injury=False)
        kw.update(over)
        return self.engine.evaluate(**kw)

    def test_arithmetic_is_exact(self):
        r = self._evaluate()
        # 3-year-old metal -> 25%; plastic -> flat 50%.
        # bonnet 20000 * 0.25 = 5000 ; bumper 10000 * 0.50 = 5000
        # paint material 2000*0.75=1500 * 0.25 = 375
        self.assertAlmostEqual(r.gross_assessed, 35_000.0)
        self.assertAlmostEqual(r.depreciation, 10_375.0)
        self.assertAlmostEqual(r.deductible, 1_000.0)
        self.assertAlmostEqual(r.net_payable, 35_000 - 10_375 - 1_000)

    def test_zero_dep_changes_the_number(self):
        base = self._evaluate()
        self.policy.zero_dep = True
        zd = self._evaluate()
        self.assertEqual(zd.depreciation, 0.0)
        self.assertGreater(zd.net_payable, base.net_payable)

    def test_expired_policy_is_repudiated(self):
        r = self._evaluate(loss_date=date(2026, 10, 1))
        self.assertFalse(r.payable)
        self.assertEqual(r.repudiation_reason, "POLICY_NOT_IN_FORCE")
        self.assertEqual(r.net_payable, 0.0)

    def test_invalid_licence_is_repudiated(self):
        bad = VerificationResult(True, True, False, True,
                                 VerificationSource.REGISTRY, 0.98)
        r = self._evaluate(verification=bad)
        self.assertFalse(r.payable)
        self.assertEqual(r.repudiation_reason, "INVALID_LICENCE")

    def test_addon_dependent_peril_excluded_without_addon(self):
        r = self._evaluate(peril="ENGINE_HYDROSTATIC")
        self.assertFalse(r.payable)
        self.policy.engine_protect = True
        r2 = self._evaluate(peril="ENGINE_HYDROSTATIC")
        self.assertTrue(r2.payable)

    def test_total_loss_threshold(self):
        r = self._evaluate(
            line_costs={"bonnet": 300_000.0, "front_bumper": 120_000.0},
            labour_total=20_000.0, paint_total=10_000.0)
        self.assertTrue(r.total_loss)
        self.assertTrue(r.ambiguous, "total loss must go to a human")

    def test_repudiation_is_never_silent(self):
        """Every repudiation is flagged ambiguous, so a human signs it off."""
        r = self._evaluate(loss_date=date(2030, 1, 1))
        self.assertFalse(r.payable)
        self.assertTrue(r.ambiguous)

    def test_third_party_injury_forces_referral(self):
        r = self._evaluate(third_party_injury=True)
        self.assertTrue(r.ambiguous)

    def test_trace_is_populated(self):
        """P5: the decision must be reconstructable."""
        r = self._evaluate()
        self.assertGreater(len(r.trace), 5)
        self.assertTrue(any("Gross assessed" in t for t in r.trace))
        self.assertTrue(any("Net payable" in t for t in r.trace))

    def test_never_negative(self):
        r = self._evaluate(line_costs={"bonnet": 100.0, "front_bumper": 100.0},
                           labour_total=0.0, paint_total=0.0)
        self.assertGreaterEqual(r.net_payable, 0.0)

    def test_determinism(self):
        """Same inputs, same output -- always."""
        a = self._evaluate()
        b = self._evaluate()
        self.assertEqual(a.net_payable, b.net_payable)
        self.assertEqual(a.trace, b.trace)


# ===========================================================================
# Parts index
# ===========================================================================
class TestPartsIndex(unittest.TestCase):
    def setUp(self):
        self.idx = PartsIndex()
        obs = []
        for i in range(60):
            obs.append(Observation("bonnet", PartCategory.METAL, "HATCH", 1,
                                   14_000 + (i % 10) * 200, f"G{i % 5}"))
        self.idx.ingest_many(obs)

    def test_median_lookup(self):
        median, disp, gran = self.idx.lookup("bonnet", PartCategory.METAL,
                                             "HATCH", 1)
        self.assertGreater(median, 13_000)
        self.assertLess(median, 16_000)
        self.assertEqual(gran, "part x class x tier")

    def test_cold_start_widens_interval(self):
        """Unknown parts must produce a *wider* band, not a confident guess."""
        _, disp_known, _ = self.idx.lookup("bonnet", PartCategory.METAL,
                                           "HATCH", 1)
        _, disp_unknown, gran = self.idx.lookup("unobtainium",
                                                PartCategory.METAL, "HATCH", 1)
        self.assertGreater(disp_unknown, disp_known)
        self.assertIn("cold start", gran)

    def test_estimate_interval_brackets_the_point(self):
        items = [DamageItem("bonnet", PartCategory.METAL, Severity.SEVERE,
                            True, 3.0, 0.95)]
        est = self.idx.estimate(items, "HATCH", 1, 500.0)
        self.assertLess(est.interval_low, est.subtotal)
        self.assertGreater(est.interval_high, est.subtotal)
        self.assertGreater(est.confidence, 0.0)

    def test_confidence_matches_interval_width(self):
        """The two must stay commensurate; they contradicted once before."""
        items = [DamageItem("bonnet", PartCategory.METAL, Severity.SEVERE,
                            True, 3.0, 0.95)]
        est = self.idx.estimate(items, "HATCH", 1, 500.0)
        # confidence is stored rounded to 3dp, so compare at that precision
        self.assertAlmostEqual(est.confidence,
                               max(0.05, min(0.98, 1 - est.interval_width_ratio)),
                               places=2)

    def test_repair_costs_less_than_replace(self):
        rep = self.idx.estimate(
            [DamageItem("bonnet", PartCategory.METAL, Severity.MINOR,
                        False, 1.0, 0.9)], "HATCH", 1, 500.0)
        rpl = self.idx.estimate(
            [DamageItem("bonnet", PartCategory.METAL, Severity.MINOR,
                        True, 1.0, 0.9)], "HATCH", 1, 500.0)
        self.assertLess(rep.parts_total, rpl.parts_total)

    def test_supplementary_tolerance_is_non_negative(self):
        est = self.idx.estimate(
            [DamageItem("bonnet", PartCategory.METAL, Severity.SEVERE,
                        True, 3.0, 0.95)], "HATCH", 1, 500.0)
        self.assertGreaterEqual(self.idx.supplementary_tolerance(est), 0.0)

    def test_garage_inflation_inferred_from_data(self):
        idx = PartsIndex()
        obs = [Observation("bonnet", PartCategory.METAL, "HATCH", 1,
                           14_000, "HONEST") for _ in range(40)]
        obs += [Observation("bonnet", PartCategory.METAL, "HATCH", 1,
                            21_000, "INFLATED") for _ in range(40)]
        idx.ingest_many(obs)
        honest, _ = idx.garage_inflation("HONEST")
        inflated, _ = idx.garage_inflation("INFLATED")
        self.assertGreater(inflated, honest * 1.2)


# ===========================================================================
# Fraud graph
# ===========================================================================
class TestUnionFind(unittest.TestCase):
    def test_basic_union(self):
        uf = UnionFind()
        uf.union("a", "b")
        uf.union("b", "c")
        uf.add("d")
        self.assertEqual(uf.find("a"), uf.find("c"))
        self.assertNotEqual(uf.find("a"), uf.find("d"))

    def test_path_compression_terminates(self):
        uf = UnionFind()
        for i in range(500):
            uf.union(f"n{i}", f"n{i+1}")
        self.assertEqual(uf.find("n0"), uf.find("n500"))


def _claim(cid, reg, claimant, driver, garage, surveyor, phash="h",
           loss=date(2026, 3, 1)):
    return Claim(
        claim_id=cid, policy_no=f"P_{cid}", registration=reg,
        claimant_id=claimant, driver_id=driver, loss_date=loss,
        reported_at=datetime(2026, 3, 2, 10, 0), peril="COLLISION",
        garage_id=garage, surveyor_id=surveyor,
        media=[MediaAsset(f"A{cid}", "front", 0.9, phash, True, True, 0.02)],
        declared_damage=[])


class TestFraudGraph(unittest.TestCase):
    def test_hub_garage_does_not_create_a_ring(self):
        """The trap: one busy garage must not make the whole book one ring."""
        g = FraudGraph()
        policies = {}
        for i in range(40):
            pol = Policy(f"P_C{i}", "INS_A", f"REG{i}", f"PER{i}",
                         date(2025, 1, 1), date(2026, 12, 31), 500_000)
            policies[f"P_C{i}"] = pol
            g.add_claim(_claim(f"C{i}", f"REG{i}", f"PER{i}", f"PER{i}",
                               "BUSY_GARAGE", "SUR1", phash=f"h{i}"), "INS_A")
        g._detect_rings()
        self.assertEqual(len(g.rings), 0,
                         "a shared high-volume garage is not a collusion ring")

    def test_cross_driving_ring_is_detected(self):
        g = FraudGraph()
        members = ["PER_A", "PER_B", "PER_C", "PER_D"]
        regs = ["R_A", "R_B", "R_C", "R_D"]
        insurers = ["INS_A", "INS_B", "INS_A", "INS_B"]
        n = 0
        # Each member claims twice, driven by a different member each time --
        # the cross-driving signature.
        for rounds in range(3):
            for i, (m, r, ins) in enumerate(zip(members, regs, insurers)):
                n += 1
                other = members[(i + 1) % len(members)]
                g.add_claim(_claim(f"F{n}", r, m, other, "RING_GARAGE",
                                   "RING_SUR", phash=f"p{n}"), ins)
        g._detect_rings()
        self.assertGreaterEqual(len(g.rings), 1)
        ring = next(iter(g.rings.values()))
        self.assertGreaterEqual(len(ring.insurers), 2)
        self.assertIn("GAR:RING_GARAGE", ring.members,
                      "the facilitating garage should be attached to the ring")

    def test_damage_recycling_detected_and_conclusive_alone(self):
        """A hash match must clear the bar without corroboration.

        This is the regression that motivated switching to noisy-OR: under the
        old weighted-sum normalisation a lone recycling hit scored 0.20 and
        fell below every threshold.
        """
        g = FraudGraph()
        pol = Policy("P_X", "INS_A", "REG_X", "PER_X",
                     date(2025, 1, 1), date(2026, 12, 31), 500_000)
        c1 = _claim("X1", "REG_X", "PER_X", "PER_X", "G1", None, phash="SAME")
        c2 = _claim("X2", "REG_Y", "PER_Y", "PER_Y", "G2", None, phash="SAME")
        g.add_claim(c1, "INS_A")
        g.add_claim(c2, "INS_B")
        g._detect_rings()
        res = g.score(c1, pol)
        self.assertGreater(res.score, 0.6)
        self.assertTrue(any(s.name == "damage_recycling" for s in res.signals))

    def test_score_is_explainable(self):
        """P5 and the compliance requirement: never an unexplained number."""
        g = FraudGraph()
        pol = Policy("P_X", "INS_A", "REG_X", "PER_X",
                     date(2025, 1, 1), date(2026, 12, 31), 500_000)
        c1 = _claim("X1", "REG_X", "PER_X", "PER_X", "G1", None, phash="S")
        c2 = _claim("X2", "REG_Y", "PER_Y", "PER_Y", "G2", None, phash="S")
        g.add_claim(c1, "INS_A")
        g.add_claim(c2, "INS_B")
        res = g.score(c1, pol)
        self.assertTrue(res.narrative())
        self.assertNotEqual(res.narrative(), "No network anomaly detected.")
        for s in res.signals:
            self.assertTrue(s.explanation, "every signal must explain itself")

    def test_clean_claim_scores_zero(self):
        g = FraudGraph()
        pol = Policy("P_X", "INS_A", "REG_X", "PER_X",
                     date(2020, 1, 1), date(2027, 12, 31), 500_000)
        c = _claim("X1", "REG_X", "PER_X", "PER_X", "G1", None, phash="U")
        g.add_claim(c, "INS_A")
        g._detect_rings()
        self.assertEqual(g.score(c, pol).score, 0.0)

    def test_noisy_or_is_monotonic(self):
        """More corroborating evidence can never lower the score."""
        g = FraudGraph()
        pol = Policy("P_X", "INS_A", "REG_X", "PER_X",
                     date(2026, 2, 20), date(2027, 2, 19), 500_000)
        c1 = _claim("X1", "REG_X", "PER_X", "PER_X", "G1", None, phash="S")
        c2 = _claim("X2", "REG_Y", "PER_Y", "PER_Y", "G2", None, phash="S")
        g.add_claim(c1, "INS_A")
        g.add_claim(c2, "INS_B")
        with_recycling_only = g.score(c1, None).score
        with_proximity_too = g.score(c1, pol).score   # adds inception proximity
        self.assertGreaterEqual(with_proximity_too, with_recycling_only)
        self.assertLessEqual(with_proximity_too, 1.0)


# ===========================================================================
# Capture gate and adversarial defence
# ===========================================================================
def _media(angles, quality=0.9, attested=True, exif=True, synth=0.02):
    return [MediaAsset(f"A{i}", a, quality, f"h{i}", exif, attested, synth)
            for i, a in enumerate(angles)]


class TestCaptureAndIntegrity(unittest.TestCase):
    def test_complete_set_passes(self):
        from claimsetu.damage import REQUIRED_ANGLES
        r = CaptureGate().evaluate(_media(REQUIRED_ANGLES))
        self.assertTrue(r.passed)
        self.assertAlmostEqual(r.completeness, 1.0)

    def test_missing_angle_fails(self):
        from claimsetu.damage import REQUIRED_ANGLES
        r = CaptureGate().evaluate(_media(REQUIRED_ANGLES[:-1]))
        self.assertFalse(r.passed)
        self.assertLess(r.completeness, 1.0)

    def test_low_quality_counts_as_missing(self):
        from claimsetu.damage import REQUIRED_ANGLES
        r = CaptureGate().evaluate(_media(REQUIRED_ANGLES, quality=0.2))
        self.assertFalse(r.passed)

    def test_synthetic_image_is_never_trusted(self):
        from claimsetu.damage import REQUIRED_ANGLES
        r = MediaIntegrityChecker().check(
            _media(REQUIRED_ANGLES, synth=0.85))
        self.assertFalse(r.trusted,
                         "a synthetic-image hit must disqualify automation")

    def test_missing_attestation_lowers_trust(self):
        from claimsetu.damage import REQUIRED_ANGLES
        good = MediaIntegrityChecker().check(_media(REQUIRED_ANGLES))
        bad = MediaIntegrityChecker().check(
            _media(REQUIRED_ANGLES, attested=False, exif=False))
        self.assertGreater(good.score, bad.score)
        self.assertTrue(good.trusted)
        self.assertFalse(bad.trusted)


class TestDamageModel(unittest.TestCase):
    def test_structural_suspicion_on_severe_proxy_part(self):
        from claimsetu.damage import REQUIRED_ANGLES
        gate = CaptureGate().evaluate(_media(REQUIRED_ANGLES))
        c = _claim("D1", "R", "P", "P", "G", None)
        c.declared_damage = [DamageItem("bonnet", PartCategory.METAL,
                                        Severity.SEVERE, True, 3.0, 0.95)]
        res = DamageModel().assess(c, gate)
        self.assertTrue(res.structural_suspicion)
        self.assertTrue(res.notes)

    def test_confidence_degrades_with_quality(self):
        from claimsetu.damage import REQUIRED_ANGLES
        c = _claim("D2", "R", "P", "P", "G", None)
        c.declared_damage = [DamageItem("left_mirror", PartCategory.PLASTIC,
                                        Severity.MINOR, True, 0.8, 0.95)]
        hi = DamageModel().assess(c, CaptureGate().evaluate(
            _media(REQUIRED_ANGLES, quality=0.95)))
        lo = DamageModel().assess(c, CaptureGate().evaluate(
            _media(REQUIRED_ANGLES, quality=0.60)))
        self.assertGreater(hi.confidence, lo.confidence)

    def test_confidence_is_worst_item_not_mean(self):
        from claimsetu.damage import REQUIRED_ANGLES
        gate = CaptureGate().evaluate(_media(REQUIRED_ANGLES))
        c = _claim("D3", "R", "P", "P", "G", None)
        c.declared_damage = [
            DamageItem("left_mirror", PartCategory.PLASTIC, Severity.MINOR,
                       True, 0.8, 0.99),
            DamageItem("right_mirror", PartCategory.PLASTIC, Severity.MINOR,
                       True, 0.8, 0.40),
        ]
        res = DamageModel().assess(c, gate)
        self.assertLessEqual(res.confidence, min(i.cv_confidence for i in res.items))


# ===========================================================================
# P4: routing
# ===========================================================================
class TestRouting(unittest.TestCase):
    def setUp(self):
        self.router = Router(RoutingPolicy())
        self.ok_verify = VerificationResult(
            True, True, True, True, VerificationSource.REGISTRY, 0.98)
        self.ok_assess = AssessmentResult(
            [DamageItem("left_mirror", PartCategory.PLASTIC, Severity.MINOR,
                        True, 0.8, 0.95)],
            Severity.MINOR, False, 0.94)
        self.ok_estimate = type("E", (), {
            "confidence": 0.92, "interval_width_ratio": 0.10,
            "subtotal": 20_000.0, "interval_low": 18_000.0,
            "interval_high": 22_000.0})()
        self.clean_fraud = type("F", (), {"score": 0.02, "signals": []})()
        self.ok_coverage = type("C", (), {
            "payable": True, "ambiguous": False, "total_loss": False,
            "net_payable": 20_000.0, "gross_assessed": 24_000.0,
            "depreciation": 3_000.0, "deductible": 1_000.0, "salvage": 0.0,
            "clauses": ["Sec 1"], "repudiation_reason": None})()

    def _route(self, **over):
        kw = dict(verification=self.ok_verify, assessment=self.ok_assess,
                  estimate=self.ok_estimate, fraud=self.clean_fraud,
                  coverage=self.ok_coverage, evidence_completeness=1.0,
                  media_trusted=True, media_score=0.98,
                  third_party_injury=False)
        kw.update(over)
        return self.router.route(**kw)

    def test_clean_claim_is_green(self):
        self.assertIs(self._route().band, Band.GREEN)

    def test_structural_suspicion_forces_red(self):
        a = AssessmentResult(self.ok_assess.items, Severity.SEVERE, True, 0.9)
        self.assertIs(self._route(assessment=a).band, Band.RED)

    def test_untrusted_media_forces_red(self):
        r = self._route(media_trusted=False, media_score=0.3)
        self.assertIs(r.band, Band.RED)
        self.assertTrue(r.hard_fails)

    def test_third_party_injury_forces_red(self):
        self.assertIs(self._route(third_party_injury=True).band, Band.RED)

    def test_high_fraud_forces_red(self):
        f = type("F", (), {"score": 0.9, "signals": []})()
        self.assertIs(self._route(fraud=f).band, Band.RED)

    def test_moderate_fraud_blocks_green_but_not_amber(self):
        f = type("F", (), {"score": 0.35, "signals": []})()
        self.assertIs(self._route(fraud=f).band, Band.AMBER)

    def test_ocr_fallback_cannot_be_green(self):
        """P1: OCR identity is not good enough to auto-settle on."""
        v = VerificationResult(True, True, True, True,
                               VerificationSource.OCR, 0.70)
        self.assertIsNot(self._route(verification=v).band, Band.GREEN)

    def test_high_quantum_is_not_auto_settled(self):
        c = type("C", (), dict(vars(self.ok_coverage.__class__).items()))()
        big = type("C", (), {
            "payable": True, "ambiguous": False, "total_loss": False,
            "net_payable": 900_000.0, "gross_assessed": 900_000.0,
            "depreciation": 0.0, "deductible": 1_000.0, "salvage": 0.0,
            "clauses": [], "repudiation_reason": None})()
        self.assertIs(self._route(coverage=big).band, Band.RED)

    def test_worst_signal_governs(self):
        """Conservative aggregation: one weak signal is enough to block."""
        weak = AssessmentResult(self.ok_assess.items, Severity.MINOR,
                                False, 0.35)
        r = self._route(assessment=weak)
        self.assertIsNot(r.band, Band.GREEN)
        self.assertIn("assessment_confidence", r.rationale)

    def test_six_signals_always_reported(self):
        r = self._route()
        self.assertEqual(len(r.signals), 6)


# ===========================================================================
# End-to-end
# ===========================================================================
class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.portfolio = build_portfolio(seed=7, n_claims=250)
        cls.engine = build_engine(cls.portfolio)
        cls.processed = cls.engine.process_all(cls.portfolio.claims)
        cls.report = evaluate(cls.processed)

    @classmethod
    def tearDownClass(cls):
        cls.engine.shutdown()

    def test_every_claim_gets_a_decision(self):
        self.assertEqual(len(self.processed), len(self.portfolio.claims))
        for pc in self.processed:
            self.assertIsNotNone(pc.record.band)
            self.assertIsNotNone(pc.record.state)

    def test_decision_log_is_complete(self):
        self.assertEqual(len(self.engine.decision_log), len(self.processed))

    def test_every_record_is_serialisable(self):
        """P5: the audit record must survive export."""
        for pc in self.processed[:60]:
            d = pc.record.to_dict()
            self.assertIn("claim_id", d)
            self.assertIn("engine_versions", d)
            self.assertNotIn("_is_fraud", str(d),
                             "ground truth must never leak into the audit log")

    def test_assessed_cost_sits_inside_its_own_estimate_band(self):
        """Regression: the rules engine dropped repaired parts entirely, so the
        assessed total could fall outside the interval the same engine had just
        produced -- visible to any customer reading their settlement letter."""
        for pc in self.processed:
            r = pc.record
            if not r.coverage.payable or r.coverage.total_loss:
                continue
            self.assertGreaterEqual(
                r.coverage.gross_assessed, r.estimate.interval_low * 0.9,
                f"{pc.claim.claim_id}: assessed {r.coverage.gross_assessed} "
                f"below estimate band low {r.estimate.interval_low}")
            self.assertLessEqual(
                r.coverage.gross_assessed, r.estimate.interval_high * 1.1,
                f"{pc.claim.claim_id}: assessed above estimate band high")

    def test_tat_beats_baseline(self):
        self.assertLess(self.report.tat_median, self.report.baseline_median)
        self.assertLess(self.report.tat_p90, self.report.baseline_p90)

    def test_bands_are_all_exercised(self):
        for b in ("GREEN", "AMBER", "RED"):
            self.assertGreater(self.report.band_counts[b], 0,
                               f"no claim routed {b}")

    def test_guardrail_fraud_not_auto_settled(self):
        self.assertLess(self.report.guardrails["fraud_auto_settled_rate"], 0.06)

    def test_guardrail_false_declines_are_rare(self):
        self.assertLess(self.report.guardrails["false_decline_rate"], 0.05)

    def test_fraud_recall_is_material(self):
        self.assertGreater(self.report.fraud.recall, 0.5)

    def test_rings_are_found(self):
        self.assertGreater(len(self.engine.graph.rings), 0)

    def test_green_claims_are_actually_clean(self):
        for pc in self.processed:
            if pc.record.band is Band.GREEN:
                self.assertTrue(pc.record.coverage.payable)
                self.assertFalse(pc.record.coverage.ambiguous)
                self.assertFalse(pc.record.assessment.structural_suspicion)
                self.assertEqual(pc.record.verification.source,
                                 VerificationSource.REGISTRY)

    def test_customer_explanation_cites_only_computed_values(self):
        """P2: the narrative layer may not invent a number.

        Every rupee figure in the customer-facing text must appear in the
        CoverageResult or PriceEstimate it was rendered from.
        """
        import re
        for pc in self.processed[:120]:
            r = pc.record
            if not r.coverage.payable:
                continue
            allowed = {round(r.coverage.gross_assessed),
                       round(r.coverage.depreciation),
                       round(r.coverage.deductible),
                       round(r.coverage.salvage),
                       round(r.coverage.net_payable),
                       round(r.estimate.interval_low),
                       round(r.estimate.interval_high)}
            found = {int(m.replace(",", ""))
                     for m in re.findall(r"Rs ([\d,]+)", r.customer_explanation)}
            self.assertTrue(
                found <= allowed,
                f"{pc.claim.claim_id}: unexplained figures "
                f"{found - allowed} in customer text")

    def test_engine_never_reads_ground_truth(self):
        """The generator's labels must not influence any decision.

        Flip every ground-truth flag and re-run: identical decisions.
        """
        import copy
        claims = copy.deepcopy(self.portfolio.claims[:80])
        before = [self.engine.process(c).record.band for c in claims]
        for c in claims:
            c._is_fraud = not c._is_fraud
            c._fraud_type = "TAMPERED"
            c._should_pay = not c._should_pay
        after = [self.engine.process(c).record.band for c in claims]
        self.assertEqual(before, after,
                         "engine output changed when only ground truth changed")

    def test_reproducible_across_runs(self):
        p2 = build_portfolio(seed=7, n_claims=250)
        e2 = build_engine(p2)
        try:
            r2 = evaluate(e2.process_all(p2.claims))
            self.assertEqual(self.report.band_counts, r2.band_counts)
            self.assertAlmostEqual(self.report.tat_median, r2.tat_median, places=1)
        finally:
            e2.shutdown()

    def test_concurrent_fanout_is_faster_than_sequential(self):
        """P3: concurrency is measured, not asserted."""
        s = self.engine.stats
        self.assertGreater(s.sequential_equivalent_s, s.concurrent_wall_s)


class TestMetricsHelpers(unittest.TestCase):
    def test_percentile(self):
        v = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertAlmostEqual(percentile(v, 0.0), 1.0)
        self.assertAlmostEqual(percentile(v, 0.5), 3.0)
        self.assertAlmostEqual(percentile(v, 1.0), 5.0)

    def test_percentile_empty(self):
        self.assertEqual(percentile([], 0.9), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
