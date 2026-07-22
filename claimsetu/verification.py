"""Identity, vehicle and policy verification.

Architectural principle P1: verified data beats extracted data. The primary
path is a consented registry pull (DigiLocker for RC and DL, VAHAN for vehicle
identity, Sarathi for licence class and validity). OCR over a user-supplied
photograph is the *fallback* for non-consenting or offline users, and carries
materially lower confidence.

An architecture that leads with "OCR the RC copy" is already dated. This module
inverts that: OCR only runs when the registry path is unavailable.
"""
from __future__ import annotations

import hashlib
from datetime import date

from .models import (
    Person,
    Policy,
    Vehicle,
    VerificationResult,
    VerificationSource,
)

VERSION = "verify-1.2.0"

# Confidence ceilings by path. OCR can never be as trustworthy as a registry
# response, and the routing layer must be able to see that difference.
REGISTRY_CONFIDENCE = 0.98
OCR_BASE_CONFIDENCE = 0.72


class RegistryClient:
    """Stand-in for DigiLocker / VAHAN / Sarathi.

    In production these are three separate integrations behind one facade; the
    binding constraint is API rate limits, not capability. Here the facade is
    backed by the reference dataset so the rest of the pipeline is exercised
    exactly as it would be in production.
    """

    def __init__(self, vehicles: dict[str, Vehicle], persons: dict[str, Person],
                 availability: float = 0.93, seed: int = 7) -> None:
        self.vehicles = vehicles
        self.persons = persons
        self.availability = availability
        self.seed = seed

    def available(self, consented: bool, key: str) -> bool:
        """Registry path requires consent and an available endpoint.

        Keyed on the claim rather than drawn from a shared mutable generator,
        so that reprocessing the same claim always reaches the same result.
        A stateful RNG made the outcome depend on *processing order*: replaying
        the audit log could produce a different band from the one the customer
        was given. That is a direct violation of P5, and the kind of defect
        that only surfaces under replay -- which is precisely why the test
        suite replays.
        """
        if not consented:
            return False
        digest = hashlib.blake2b(f"{self.seed}:avail:{key}".encode(),
                                 digest_size=8).digest()
        draw = int.from_bytes(digest, "big") / 2 ** 64
        return draw < self.availability

    def fetch_vehicle(self, registration: str) -> Vehicle | None:
        return self.vehicles.get(registration)

    def fetch_person(self, person_id: str) -> Person | None:
        return self.persons.get(person_id)


class VerificationService:
    version = VERSION

    def __init__(self, registry: RegistryClient, seed: int = 11) -> None:
        self.registry = registry
        self.seed = seed

    def _draw(self, key: str) -> float:
        """Deterministic per-claim draw. See RegistryClient.available."""
        digest = hashlib.blake2b(f"{self.seed}:ocr:{key}".encode(),
                                 digest_size=8).digest()
        return int.from_bytes(digest, "big") / 2 ** 64

    def verify(self, *, policy: Policy | None, registration: str,
               claimant_id: str, driver_id: str, loss_date: date,
               consented: bool, doc_quality: float,
               key: str = "") -> VerificationResult:
        notes: list[str] = []
        key = key or f"{registration}:{loss_date}"

        if self.registry.available(consented, key):
            return self._registry_path(
                policy, registration, driver_id, loss_date, notes)

        notes.append(
            "Registry path unavailable (consent declined or endpoint down); "
            "falling back to OCR.")
        return self._ocr_path(
            policy, registration, driver_id, loss_date, doc_quality, notes, key)

    # ------------------------------------------------------------------
    def _registry_path(self, policy, registration, driver_id, loss_date,
                       notes) -> VerificationResult:
        notes.append("DigiLocker consent artefact recorded; RC and DL pulled.")

        vehicle = self.registry.fetch_vehicle(registration)
        vehicle_ok = vehicle is not None
        if vehicle_ok:
            notes.append(f"VAHAN: {registration} confirmed "
                         f"({vehicle.make} {vehicle.model}, {vehicle.cc}cc).")
        else:
            notes.append(f"VAHAN: no record for {registration}.")

        driver = self.registry.fetch_person(driver_id)
        licence_ok = driver is not None and driver.licence_valid_until >= loss_date
        if driver is None:
            notes.append("Sarathi: driver record not found.")
        elif not licence_ok:
            notes.append(
                f"Sarathi: licence {driver.licence_no} expired "
                f"{driver.licence_valid_until}, before loss date {loss_date}.")
        else:
            notes.append(f"Sarathi: licence {driver.licence_no} valid at date of loss.")

        policy_ok = policy is not None and policy.in_force(loss_date)
        if policy_ok:
            notes.append(f"Policy {policy.policy_no} in force on {loss_date}.")
        elif policy is None:
            notes.append("Policy record not found.")
        else:
            notes.append(f"Policy {policy.policy_no} not in force on {loss_date}.")

        identity_ok = vehicle_ok and policy_ok and (
            policy is not None and vehicle is not None
            and vehicle.registration == policy.registration)

        return VerificationResult(
            identity_ok=identity_ok,
            vehicle_ok=vehicle_ok,
            licence_ok=licence_ok,
            policy_ok=policy_ok,
            source=VerificationSource.REGISTRY,
            confidence=REGISTRY_CONFIDENCE if identity_ok else 0.55,
            notes=notes,
        )

    # ------------------------------------------------------------------
    def _ocr_path(self, policy, registration, driver_id, loss_date,
                  doc_quality, notes, key: str = "") -> VerificationResult:
        """OCR degrades with document quality -- and that must be visible.

        Rather than silently returning a lower-quality answer, poor extraction
        lowers confidence, which the routing layer converts into an amber or
        red band. That is principle P4: confidence is routed, not hidden.
        """
        extraction_ok = doc_quality > 0.55 and self._draw(key) < doc_quality
        notes.append(f"OCR over submitted scans (document quality "
                     f"{doc_quality:.2f}).")

        vehicle = self.registry.fetch_vehicle(registration)
        vehicle_ok = vehicle is not None and extraction_ok
        if not extraction_ok:
            notes.append("OCR extraction unreliable: fields could not be "
                         "confirmed against the policy record.")

        driver = self.registry.fetch_person(driver_id)
        licence_ok = (driver is not None
                      and driver.licence_valid_until >= loss_date
                      and extraction_ok)
        policy_ok = policy is not None and policy.in_force(loss_date)

        confidence = OCR_BASE_CONFIDENCE * doc_quality if extraction_ok else 0.32

        return VerificationResult(
            identity_ok=vehicle_ok and policy_ok,
            vehicle_ok=vehicle_ok,
            licence_ok=licence_ok,
            policy_ok=policy_ok,
            source=VerificationSource.OCR,
            confidence=round(confidence, 3),
            notes=notes,
        )
