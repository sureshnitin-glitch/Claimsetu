"""Synthetic portfolio generator with planted fraud.

Generates a multi-insurer book of policies, vehicles, garages, surveyors and
claims, then plants three fraud archetypes that the graph must rediscover
*from the data alone*:

  1. Collusion rings   - a tight cluster of drivers, vehicles and one garage,
                         deliberately spreading claims across insurers.
  2. Damage recycling  - the same damage imagery reused across claims.
  3. Garage inflation  - a repairer pricing persistently above the market.

Ground-truth flags (``_is_fraud``, ``_true_inflation``) exist solely so that
precision and recall can be measured. No engine module reads them; the tests
assert that separation.
"""
from __future__ import annotations

import hashlib
import random
from datetime import date, datetime, timedelta

from .models import (
    Claim,
    DamageItem,
    Garage,
    MediaAsset,
    PartCategory,
    Person,
    Policy,
    Severity,
    Surveyor,
    Vehicle,
)
from .parts_index import Observation

INSURERS = ["BAJAJ_ALLIANZ", "ICICI_LOMBARD", "HDFC_ERGO", "TATA_AIG",
            "RELIANCE_GI", "ACKO"]

CITIES = [
    ("Mumbai", 1), ("Delhi", 1), ("Bengaluru", 1), ("Chennai", 1),
    ("Pune", 2), ("Jaipur", 2), ("Lucknow", 2), ("Kochi", 2),
    ("Nashik", 3), ("Rajkot", 3), ("Guwahati", 3), ("Raipur", 3),
]

MODELS = [
    ("Maruti", "Swift", "HATCH", 1197, 620_000),
    ("Maruti", "Baleno", "HATCH", 1197, 780_000),
    ("Hyundai", "i20", "HATCH", 1197, 810_000),
    ("Hyundai", "Creta", "SUV", 1497, 1_450_000),
    ("Tata", "Nexon", "SUV", 1199, 1_180_000),
    ("Mahindra", "XUV700", "SUV", 1997, 2_150_000),
    ("Honda", "City", "SEDAN", 1498, 1_320_000),
    ("Toyota", "Innova", "SUV", 2393, 2_480_000),
    ("Skoda", "Slavia", "SEDAN", 1498, 1_390_000),
    ("BMW", "3 Series", "LUXURY", 1998, 5_200_000),
]

# part -> (category, base price at tier-1 for a HATCH, labour hours)
PARTS_CATALOGUE: dict[str, tuple[PartCategory, float, float]] = {
    "front_bumper":       (PartCategory.PLASTIC, 8_500, 2.5),
    "rear_bumper":        (PartCategory.PLASTIC, 7_800, 2.5),
    "bonnet":             (PartCategory.METAL, 14_500, 3.0),
    "boot_lid":           (PartCategory.METAL, 12_800, 3.0),
    "front_left_door":    (PartCategory.METAL, 16_200, 3.5),
    "front_right_door":   (PartCategory.METAL, 16_200, 3.5),
    "rear_left_door":     (PartCategory.METAL, 15_400, 3.5),
    "rear_right_door":    (PartCategory.METAL, 15_400, 3.5),
    "left_fender":        (PartCategory.METAL, 9_600, 2.0),
    "right_fender":       (PartCategory.METAL, 9_600, 2.0),
    "windscreen":         (PartCategory.GLASS, 11_200, 1.5),
    "rear_glass":         (PartCategory.GLASS, 8_900, 1.5),
    "left_mirror":        (PartCategory.PLASTIC, 4_200, 0.8),
    "right_mirror":       (PartCategory.PLASTIC, 4_200, 0.8),
    "headlamp_left":      (PartCategory.PLASTIC, 12_400, 1.2),
    "headlamp_right":     (PartCategory.PLASTIC, 12_400, 1.2),
    "tail_lamp_left":     (PartCategory.PLASTIC, 6_300, 1.0),
    "tail_lamp_right":    (PartCategory.PLASTIC, 6_300, 1.0),
    "radiator":           (PartCategory.METAL, 13_900, 3.2),
    "front_grille":       (PartCategory.PLASTIC, 5_400, 1.0),
    "left_quarter_panel": (PartCategory.FIBREGLASS, 11_800, 3.8),
    "right_quarter_panel": (PartCategory.FIBREGLASS, 11_800, 3.8),
}

CLASS_MULTIPLIER = {"HATCH": 1.0, "SEDAN": 1.35, "SUV": 1.6, "LUXURY": 3.4}
TIER_MULTIPLIER = {1: 1.12, 2: 1.0, 3: 0.91}

PERILS = ["COLLISION", "COLLISION", "COLLISION", "COLLISION",
          "THIRD_PARTY", "FLOOD", "FIRE", "THEFT"]


class SyntheticPortfolio:
    """Container for a generated book plus its ground truth."""

    def __init__(self) -> None:
        self.vehicles: dict[str, Vehicle] = {}
        self.policies: dict[str, Policy] = {}
        self.persons: dict[str, Person] = {}
        self.garages: dict[str, Garage] = {}
        self.surveyors: dict[str, Surveyor] = {}
        self.claims: list[Claim] = []
        self.history_observations: list[Observation] = []
        self.planted_rings: list[dict] = []

    @property
    def fraud_claim_ids(self) -> set[str]:
        return {c.claim_id for c in self.claims if c._is_fraud}


class Generator:
    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.p = SyntheticPortfolio()
        self._counter = 0

    # ------------------------------------------------------------------
    def _next(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}{self._counter:06d}"

    def _hash(self, salt: str) -> str:
        return hashlib.sha256(salt.encode()).hexdigest()[:16]

    def _base_price(self, part: str, variant_class: str, tier: int) -> float:
        _, base, _ = PARTS_CATALOGUE[part]
        return base * CLASS_MULTIPLIER[variant_class] * TIER_MULTIPLIER[tier]

    # ------------------------------------------------------------------
    def generate(self, *, n_vehicles: int = 900, n_garages: int = 40,
                 n_surveyors: int = 22, n_claims: int = 700,
                 n_rings: int = 4, n_inflated_garages: int = 3,
                 n_recycling: int = 18,
                 history_size: int = 5200) -> SyntheticPortfolio:
        self._make_garages(n_garages, n_inflated_garages)
        self._make_surveyors(n_surveyors)
        self._make_vehicles_and_policies(n_vehicles)
        self._make_history(history_size)
        self._make_honest_claims(n_claims)
        self._plant_rings(n_rings)
        self._plant_recycling(n_recycling)
        self._label_inflation()
        return self.p

    def _label_inflation(self) -> None:
        """Claims billed through a persistently over-pricing garage.

        Inflated billing is leakage in exactly the sense the platform exists to
        stop, so these count as fraud in the evaluation. Labelling them only
        after generation keeps the label out of the generative path -- the
        engine still has to infer inflation statistically from the index.
        """
        inflated = {gid for gid, g in self.p.garages.items()
                    if g._true_inflation > 1.20}
        for c in self.p.claims:
            if c.garage_id in inflated and not c._is_fraud:
                c._is_fraud = True
                c._fraud_type = "INFLATION"

    # ------------------------------------------------------------------
    def _make_garages(self, n: int, n_inflated: int) -> None:
        inflated_idx = set(self.rng.sample(range(n), n_inflated))
        for i in range(n):
            city, tier = self.rng.choice(CITIES)
            infl = self.rng.uniform(1.35, 1.75) if i in inflated_idx else \
                self.rng.uniform(0.94, 1.09)
            gid = f"GAR{i:03d}"
            self.p.garages[gid] = Garage(
                garage_id=gid,
                name=f"{city} Auto Works {i}",
                city=city,
                city_tier=tier,
                network=self.rng.random() < 0.72,
                shop_rate=round({1: 620, 2: 480, 3: 380}[tier]
                                * self.rng.uniform(0.9, 1.15), 2),
                _true_inflation=round(infl, 3),
            )

    def _make_surveyors(self, n: int) -> None:
        for i in range(n):
            city, _ = self.rng.choice(CITIES)
            sid = f"SUR{i:03d}"
            self.p.surveyors[sid] = Surveyor(
                surveyor_id=sid, name=f"Surveyor {i}",
                licence_no=f"IRDA/SUR/{10000 + i}", city=city)

    def _make_vehicles_and_policies(self, n: int) -> None:
        today = date(2026, 7, 1)
        for i in range(n):
            make, model, vclass, cc, base_price = self.rng.choice(MODELS)
            age_days = self.rng.randint(60, 3800)
            reg_date = today - timedelta(days=age_days)
            reg = f"MH{self.rng.randint(1, 48):02d}{self.rng.choice('ABCDEFGH')}" \
                  f"{self.rng.choice('ABCDEFGH')}{self.rng.randint(1000, 9999)}"
            if reg in self.p.vehicles:
                continue

            owner_id = self._next("PER")
            depreciated = base_price * max(0.35, 1 - (age_days / 365.25) * 0.11)
            idv = round(depreciated, -3)

            self.p.persons[owner_id] = Person(
                person_id=owner_id,
                name=f"Holder {i}",
                licence_no=f"DL{self.rng.randint(10**9, 10**10 - 1)}",
                # ~4% of drivers hold a licence that lapses before the loss date
                licence_valid_until=(today + timedelta(days=self.rng.randint(200, 2500))
                                     if self.rng.random() > 0.04
                                     else today - timedelta(days=self.rng.randint(30, 600))),
                account_hash=self._hash(owner_id),
            )
            self.p.vehicles[reg] = Vehicle(
                registration=reg, make=make, model=model, variant_class=vclass,
                cc=cc, registration_date=reg_date, owner_id=owner_id, idv=idv)

            inception = today - timedelta(days=self.rng.randint(1, 360))
            pol_no = self._next("POL")
            self.p.policies[pol_no] = Policy(
                policy_no=pol_no,
                insurer=self.rng.choice(INSURERS),
                registration=reg,
                holder_id=owner_id,
                inception=inception,
                expiry=inception + timedelta(days=365),
                idv=idv,
                own_damage=self.rng.random() > 0.06,
                zero_dep=self.rng.random() < 0.42,
                engine_protect=self.rng.random() < 0.18,
                consumables=self.rng.random() < 0.15,
                ncb_pct=self.rng.choice([0, 20, 25, 35, 45, 50]),
                compulsory_deductible=2000.0 if cc > 1500 else 1000.0,
                voluntary_deductible=self.rng.choice([0.0, 0.0, 0.0, 2500.0, 5000.0]),
            )

    # ------------------------------------------------------------------
    def _make_history(self, n: int) -> None:
        """Historical settled-claim line items that seed the parts index."""
        garages = list(self.p.garages.values())
        for _ in range(n):
            g = self.rng.choice(garages)
            _, _, vclass, _, _ = self.rng.choice(MODELS)
            part = self.rng.choice(list(PARTS_CATALOGUE))
            cat, _, _ = PARTS_CATALOGUE[part]
            base = self._base_price(part, vclass, g.city_tier)
            # Market noise plus this garage's own pricing behaviour.
            price = base * g._true_inflation * self.rng.uniform(0.88, 1.14)
            self.p.history_observations.append(Observation(
                part=part, category=cat, variant_class=vclass,
                city_tier=g.city_tier, unit_price=round(price, 2),
                garage_id=g.garage_id))

    # ------------------------------------------------------------------
    def _damage_set(self, severity_bias: float = 0.0) -> list[DamageItem]:
        k = self.rng.choices([1, 2, 3, 4, 5], weights=[28, 30, 22, 13, 7])[0]
        parts = self.rng.sample(list(PARTS_CATALOGUE), k)
        items = []
        for part in parts:
            cat, _, hours = PARTS_CATALOGUE[part]
            roll = self.rng.random() + severity_bias
            if roll < 0.45:
                sev = Severity.MINOR
            elif roll < 0.80:
                sev = Severity.MODERATE
            else:
                sev = Severity.SEVERE
            items.append(DamageItem(
                part=part, category=cat, severity=sev,
                replace=sev is not Severity.MINOR,
                labour_hours=hours * {Severity.MINOR: 0.5,
                                      Severity.MODERATE: 1.0,
                                      Severity.SEVERE: 1.4}[sev],
                cv_confidence=round(self.rng.uniform(0.80, 0.98), 3),
            ))
        return items

    def _media_set(self, claim_seed: str, *, quality: float | None = None,
                   tampered: bool = False,
                   shared_hash: str | None = None) -> list[MediaAsset]:
        from .damage import REQUIRED_ANGLES
        assets = []
        base_q = quality if quality is not None else self.rng.uniform(0.62, 0.97)
        # ~8% of submissions miss a required angle entirely.
        angles = list(REQUIRED_ANGLES)
        if self.rng.random() < 0.08:
            angles.remove(self.rng.choice(angles))
        for angle in angles:
            q = min(0.99, max(0.15, base_q + self.rng.uniform(-0.12, 0.10)))
            phash = shared_hash if (shared_hash and angle in ("front", "rear")) \
                else self._hash(f"{claim_seed}:{angle}")
            assets.append(MediaAsset(
                asset_id=self._next("AST"),
                angle=angle,
                quality=round(q, 3),
                perceptual_hash=phash,
                exif_consistent=(not tampered) or self.rng.random() > 0.6,
                device_attested=(not tampered) or self.rng.random() > 0.7,
                synthetic_score=round(self.rng.uniform(0.55, 0.92), 3) if
                (tampered and self.rng.random() < 0.45)
                else round(self.rng.uniform(0.0, 0.12), 3),
            ))
        return assets

    # ------------------------------------------------------------------
    def _make_honest_claims(self, n: int) -> None:
        pol_list = list(self.p.policies.values())
        gar_list = list(self.p.garages)
        sur_list = list(self.p.surveyors)
        today = date(2026, 7, 1)

        for _ in range(n):
            pol = self.rng.choice(pol_list)
            span = max(1, (min(today, pol.expiry) - pol.inception).days)
            loss = pol.inception + timedelta(days=self.rng.randint(0, span))
            cid = self._next("CLM")
            veh = self.p.vehicles[pol.registration]
            self.p.claims.append(Claim(
                claim_id=cid,
                policy_no=pol.policy_no,
                registration=pol.registration,
                claimant_id=pol.holder_id,
                driver_id=pol.holder_id if self.rng.random() < 0.85
                else self.rng.choice(list(self.p.persons)),
                loss_date=loss,
                reported_at=datetime.combine(loss, datetime.min.time())
                + timedelta(hours=self.rng.randint(1, 60)),
                peril=self.rng.choice(PERILS),
                garage_id=self.rng.choice(gar_list),
                surveyor_id=self.rng.choice(sur_list) if self.rng.random() < 0.8 else None,
                media=self._media_set(cid),
                declared_damage=self._damage_set(),
                third_party_injury=self.rng.random() < 0.05,
                _is_fraud=False,
            ))

    # ------------------------------------------------------------------
    def _plant_rings(self, n_rings: int) -> None:
        """Plant collusion rings that deliberately span multiple insurers.

        This is the pattern a single carrier structurally cannot see: each
        insurer observes only its own slice, which looks unremarkable.
        """
        pol_list = [p for p in self.p.policies.values()]
        gar_list = list(self.p.garages)
        sur_list = list(self.p.surveyors)
        today = date(2026, 7, 1)

        for r in range(n_rings):
            ring_garage = self.rng.choice(gar_list)
            ring_surveyor = self.rng.choice(sur_list)
            n_members = self.rng.randint(4, 7)
            # Force the ring across distinct insurers.
            wanted = self.rng.sample(INSURERS, k=min(3, len(INSURERS)))
            members: list[Policy] = []
            for ins in wanted:
                cands = [p for p in pol_list if p.insurer == ins]
                if cands:
                    members.extend(self.rng.sample(
                        cands, k=min(n_members // len(wanted) + 1, len(cands))))
            members = members[:n_members]
            if len(members) < 3:
                continue

            drivers = [m.holder_id for m in members]
            ring_claims: list[str] = []

            # Each member claims, and members drive each other's vehicles --
            # the cross-linking that makes the component dense.
            for m in members:
                for _ in range(self.rng.randint(1, 2)):
                    span = max(1, (min(today, m.expiry) - m.inception).days)
                    loss = m.inception + timedelta(days=self.rng.randint(0, span))
                    cid = self._next("CLM")
                    self.p.claims.append(Claim(
                        claim_id=cid,
                        policy_no=m.policy_no,
                        registration=m.registration,
                        claimant_id=m.holder_id,
                        driver_id=self.rng.choice(drivers),
                        loss_date=loss,
                        reported_at=datetime.combine(loss, datetime.min.time())
                        + timedelta(hours=self.rng.randint(1, 40)),
                        peril="COLLISION",
                        garage_id=ring_garage,
                        surveyor_id=ring_surveyor,
                        media=self._media_set(cid, tampered=self.rng.random() < 0.35),
                        declared_damage=self._damage_set(severity_bias=0.18),
                        third_party_injury=False,
                        _is_fraud=True,
                        _fraud_type="RING",
                    ))
                    ring_claims.append(cid)

            self.p.planted_rings.append({
                "index": r,
                "garage": ring_garage,
                "surveyor": ring_surveyor,
                "members": [m.policy_no for m in members],
                "insurers": sorted({m.insurer for m in members}),
                "claims": ring_claims,
            })

    # ------------------------------------------------------------------
    def _plant_recycling(self, n: int) -> None:
        """The same damage imagery submitted against unrelated policies."""
        pol_list = list(self.p.policies.values())
        gar_list = list(self.p.garages)
        today = date(2026, 7, 1)

        for i in range(n // 2):
            shared = self._hash(f"RECYCLED-{i}")
            for _ in range(2):
                pol = self.rng.choice(pol_list)
                span = max(1, (min(today, pol.expiry) - pol.inception).days)
                loss = pol.inception + timedelta(days=self.rng.randint(0, span))
                cid = self._next("CLM")
                self.p.claims.append(Claim(
                    claim_id=cid,
                    policy_no=pol.policy_no,
                    registration=pol.registration,
                    claimant_id=pol.holder_id,
                    driver_id=pol.holder_id,
                    loss_date=loss,
                    reported_at=datetime.combine(loss, datetime.min.time())
                    + timedelta(hours=self.rng.randint(1, 30)),
                    peril="COLLISION",
                    garage_id=self.rng.choice(gar_list),
                    surveyor_id=None,
                    media=self._media_set(cid, shared_hash=shared),
                    declared_damage=self._damage_set(severity_bias=0.1),
                    third_party_injury=False,
                    _is_fraud=True,
                    _fraud_type="RECYCLING",
                ))


def _label_payability(p: SyntheticPortfolio) -> None:
    """Mark which claims *ought* to be paid, from the underlying facts.

    Computed independently of the engine so that false-decline rate measures
    something real rather than restating the engine's own output.
    """
    for c in p.claims:
        pol = p.policies.get(c.policy_no)
        driver = p.persons.get(c.driver_id)
        if pol is None or driver is None:
            c._should_pay = False
            continue
        ok = pol.in_force(c.loss_date)
        ok = ok and driver.licence_valid_until >= c.loss_date
        if c.peril != "THIRD_PARTY":
            ok = ok and pol.own_damage
        if c.peril == "ENGINE_HYDROSTATIC":
            ok = ok and pol.engine_protect
        c._should_pay = ok


def build_portfolio(seed: int = 42, **kwargs) -> SyntheticPortfolio:
    p = Generator(seed).generate(**kwargs)
    _label_payability(p)
    return p
