"""Guided capture, adversarial media defence, and damage assessment.

Damage computer vision reaches roughly 90% accuracy on well-formed images of
visible damage, and is materially worse on hidden and structural damage. In
field conditions the binding constraint is the *input*, not the model, so
capture is treated as an engineering problem in its own right.

The damage model itself is deliberately a thin, swappable component -- it is
the one part of the stack that is genuinely commoditised (Tractable, CCC,
Ravin all sell it). What is not commoditised, and what lives here, is the
quality gate and the adversarial defence around it.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .models import (
    AssessmentResult,
    Claim,
    DamageItem,
    MediaAsset,
    PartCategory,
    Severity,
)

VERSION = "damage-2.0.0"

REQUIRED_ANGLES = ["front", "rear", "left", "right", "vin_plate", "odometer"]
MIN_ASSET_QUALITY = 0.55

# Parts whose damage frequently implies unseen structural damage behind them.
STRUCTURAL_PROXIES = {
    "front_bumper", "rear_bumper", "bonnet", "boot_lid",
    "front_left_door", "front_right_door", "radiator",
}


@dataclass
class CaptureGateResult:
    passed: bool
    completeness: float
    mean_quality: float
    failures: list[str]


@dataclass
class MediaIntegrityResult:
    """Adversarial defence. Generative models make fabricated damage cheap."""
    trusted: bool
    score: float                 # 1.0 = fully trusted
    findings: list[str]


class CaptureGate:
    """On-device quality gate: reject unusable media before upload, not after.

    Bad input poisons every downstream model, so this is the highest-leverage
    intervention in the whole pipeline -- and the cheapest.
    """

    version = VERSION

    def evaluate(self, media: list[MediaAsset]) -> CaptureGateResult:
        failures: list[str] = []
        present = {a.angle for a in media if a.quality >= MIN_ASSET_QUALITY}
        missing = [a for a in REQUIRED_ANGLES if a not in present]
        if missing:
            failures.append(f"missing or unusable required views: {', '.join(missing)}")

        low = [a.angle for a in media if a.quality < MIN_ASSET_QUALITY]
        if low:
            failures.append(f"below quality threshold: {', '.join(sorted(set(low)))}")

        completeness = len(present & set(REQUIRED_ANGLES)) / len(REQUIRED_ANGLES)
        mean_quality = (sum(a.quality for a in media) / len(media)) if media else 0.0

        return CaptureGateResult(
            passed=not missing,
            completeness=round(completeness, 3),
            mean_quality=round(mean_quality, 3),
            failures=failures,
        )


class MediaIntegrityChecker:
    """Provenance beats classifier accuracy -- it is harder for an attacker
    to defeat device attestation and EXIF consistency than to defeat a
    synthetic-image detector."""

    version = VERSION

    def check(self, media: list[MediaAsset]) -> MediaIntegrityResult:
        findings: list[str] = []
        if not media:
            return MediaIntegrityResult(False, 0.0, ["no media submitted"])

        unattested = [a.asset_id for a in media if not a.device_attested]
        if unattested:
            findings.append(
                f"{len(unattested)} asset(s) lack platform integrity attestation")

        exif_bad = [a.asset_id for a in media if not a.exif_consistent]
        if exif_bad:
            findings.append(
                f"{len(exif_bad)} asset(s) have inconsistent EXIF/geo provenance")

        synth = [a for a in media if a.synthetic_score > 0.5]
        if synth:
            findings.append(
                f"{len(synth)} asset(s) flagged by the synthetic-image classifier "
                f"(max score {max(a.synthetic_score for a in synth):.2f})")

        penalty = (0.30 * len(unattested) / len(media)
                   + 0.30 * len(exif_bad) / len(media)
                   + 0.55 * len(synth) / len(media))
        score = max(0.0, 1.0 - penalty)
        # Any synthetic hit is disqualifying for automated handling.
        trusted = score >= 0.75 and not synth

        return MediaIntegrityResult(trusted=trusted, score=round(score, 3),
                                    findings=findings)


class DamageModel:
    """Simulated part-level damage detection with calibrated confidence.

    Confidence is a genuine function of the evidence: it degrades with poor
    image quality, incomplete angle coverage and severe damage (where occlusion
    and hidden damage make perception harder). That calibration is what makes
    the downstream routing meaningful rather than decorative.
    """

    version = VERSION

    def __init__(self, seed: int = 23) -> None:
        self._rng = random.Random(seed)

    def assess(self, claim: Claim, gate: CaptureGateResult) -> AssessmentResult:
        notes: list[str] = []
        items: list[DamageItem] = []

        for declared in claim.declared_damage:
            # Per-item confidence falls with image quality and severity.
            sev_penalty = {
                Severity.MINOR: 0.02,
                Severity.MODERATE: 0.07,
                Severity.SEVERE: 0.16,
            }[declared.severity]
            # Quality matters, but a 0.8-quality photo is not a 20% worse
            # detection -- it is a slightly worse one. Linear coupling
            # over-punished and made the green band unreachable.
            quality_factor = 0.72 + 0.28 * gate.mean_quality
            conf = declared.cv_confidence * quality_factor * (1 - sev_penalty)
            conf = max(0.05, min(0.99, conf))
            items.append(DamageItem(
                part=declared.part,
                category=declared.category,
                severity=declared.severity,
                replace=declared.replace,
                labour_hours=declared.labour_hours,
                cv_confidence=round(conf, 3),
            ))

        if not items:
            return AssessmentResult(
                items=[], overall_severity=Severity.MINOR,
                structural_suspicion=False, confidence=0.0,
                notes=["no damage detected in submitted media"])

        severities = [i.severity for i in items]
        if Severity.SEVERE in severities:
            overall = Severity.SEVERE
        elif Severity.MODERATE in severities:
            overall = Severity.MODERATE
        else:
            overall = Severity.MINOR

        # Structural suspicion: the honest admission that CV cannot see behind
        # a panel. Any severe damage to a structural proxy part, or several
        # moderate hits clustered together, routes to physical survey.
        structural = any(
            i.part in STRUCTURAL_PROXIES and i.severity == Severity.SEVERE
            for i in items)
        moderate_cluster = sum(
            1 for i in items
            if i.part in STRUCTURAL_PROXIES and i.severity == Severity.MODERATE)
        if moderate_cluster >= 3:
            structural = True
            notes.append(
                f"{moderate_cluster} structural proxy parts with moderate damage "
                "-> hidden damage plausible.")
        if structural:
            notes.append(
                "Structural suspicion raised: hidden damage cannot be excluded "
                "from imagery. Physical survey required.")

        # Overall confidence is the *worst* item, not the mean: a pipeline is
        # only as reliable as its least certain component.
        confidence = min(i.cv_confidence for i in items)
        confidence *= (0.80 + 0.20 * gate.completeness)
        if structural:
            confidence *= 0.55

        if gate.completeness < 1.0:
            notes.append(
                f"Angle coverage {gate.completeness:.0%}; confidence discounted.")

        return AssessmentResult(
            items=items,
            overall_severity=overall,
            structural_suspicion=structural,
            confidence=round(max(0.02, min(0.99, confidence)), 3),
            notes=notes,
        )
