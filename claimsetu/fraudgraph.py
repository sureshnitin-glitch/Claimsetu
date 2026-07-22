"""The cross-insurer fraud graph.

The second proprietary asset, and the one that requires a neutral host.
Collusive rings deliberately spread claims across insurers precisely because a
single carrier cannot see the pattern. Joined at the intermediary, the ring is
structurally obvious.

Legal basis: IRDAI (Insurance Fraud Monitoring Framework) Guidelines, 2025
mandate fraud monitoring units and participation in information exchange
through the Insurance Information Bureau. Exchange runs through that channel,
not through bilateral pooling between competitors.

Implemented with no third-party graph library: union-find for components,
explicit adjacency for neighbourhood queries, and closed-form statistics for
the affinity and inflation signals. Every score returns the subgraph that
produced it -- a score alone is not actionable, and no insurer can repudiate
on an unexplained embedding.
"""
from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass

from .models import Claim, FraudResult, FraudSignal, Policy

VERSION = "fraudgraph-3.0.0"

# Per-signal *conclusiveness*: how much a fully-fired signal on its own should
# move the aggregate. These are not shares of a fixed budget.
#
# An earlier version normalised the weighted sum by the total weight, which
# meant a signal could never push the score above its own weight -- so a
# perceptual-hash match across two insurers, which is close to conclusive on
# its own, scored 0.20 and fell below the investigation threshold. Evidence
# does not work that way. Independent signals are now combined with noisy-OR,
# so corroboration accumulates and one strong signal can stand alone.
WEIGHTS = {
    "damage_recycling": 0.86,     # same damage claimed twice: near-conclusive
    "ring_membership": 0.78,      # dense multi-insurer cluster
    "garage_inflation": 0.66,     # strong once the sample is large
    "surveyor_affinity": 0.38,
    "inception_proximity": 0.28,  # weakest: common in honest claims too
}

RING_MIN_SIZE = 4
RING_MIN_INSURERS = 2
RING_MIN_DENSITY = 0.25
RING_MIN_CLAIMS = 4
# Members must drive each other's vehicles: the signature that separates a
# collusion ring from an innocent multi-car household.
RING_MIN_CROSS_LINKS = 2
# Two parties on one claim together is a coincidence. Two or more claims
# together is a relationship. This single threshold is what separates a
# legitimate high-volume garage from a collusion ring.
REPEAT_EDGE_MIN = 2


class UnionFind:
    """Disjoint-set with path compression and union by rank."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def add(self, x: str) -> None:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0

    def find(self, x: str) -> str:
        self.add(x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:      # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


@dataclass
class Ring:
    """A detected collusion cluster."""
    ring_id: str
    members: list[str]
    claims: list[str]
    insurers: set[str]
    density: float
    score: float


class FraudGraph:
    """Entity-resolution graph over claims, with explainable scoring."""

    version = VERSION

    def __init__(self) -> None:
        self.adjacency: dict[str, set[str]] = defaultdict(set)
        self.edge_weight: Counter = Counter()
        self.entity_claims: dict[str, set[str]] = defaultdict(set)
        self.claim_entities: dict[str, set[str]] = defaultdict(set)
        self.claim_insurer: dict[str, str] = {}
        self.hash_claims: dict[str, set[str]] = defaultdict(set)
        self.surveyor_garage: Counter = Counter()
        self.surveyor_totals: Counter = Counter()
        self.garage_totals: Counter = Counter()
        self.total_pairings = 0
        self.claim_parties: dict[str, tuple[str, str]] = {}
        self.rings: dict[str, Ring] = {}
        self.entity_ring: dict[str, str] = {}
        self._garage_inflation: dict[str, tuple[float, int]] = {}
        self._inflation_stats: tuple[float, float] = (1.0, 0.12)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @staticmethod
    def entities_of(claim: Claim) -> list[str]:
        ents = [
            f"VEH:{claim.registration}",
            f"PER:{claim.claimant_id}",
            f"PER:{claim.driver_id}",
        ]
        if claim.garage_id:
            ents.append(f"GAR:{claim.garage_id}")
        if claim.surveyor_id:
            ents.append(f"SUR:{claim.surveyor_id}")
        return list(dict.fromkeys(ents))   # de-dupe, keep order

    def add_claim(self, claim: Claim, insurer: str) -> None:
        ents = self.entities_of(claim)
        self.claim_insurer[claim.claim_id] = insurer
        self.claim_parties[claim.claim_id] = (claim.claimant_id, claim.driver_id)
        for e in ents:
            self.entity_claims[e].add(claim.claim_id)
            self.claim_entities[claim.claim_id].add(e)
        # Entities appearing on the same claim are adjacent. Edge weight counts
        # how many claims two entities have shared -- the distinction between a
        # coincidence and a relationship.
        for i, a in enumerate(ents):
            for b in ents[i + 1:]:
                self.adjacency[a].add(b)
                self.adjacency[b].add(a)
                self.edge_weight[tuple(sorted((a, b)))] += 1  # type: ignore[index]

        for asset in claim.media:
            self.hash_claims[asset.perceptual_hash].add(claim.claim_id)

        if claim.garage_id and claim.surveyor_id:
            self.surveyor_garage[(claim.surveyor_id, claim.garage_id)] += 1
            self.surveyor_totals[claim.surveyor_id] += 1
            self.garage_totals[claim.garage_id] += 1
            self.total_pairings += 1

    def build(self, claims: list[Claim], policies: dict[str, Policy]) -> None:
        for c in claims:
            pol = policies.get(c.policy_no)
            self.add_claim(c, pol.insurer if pol else "UNKNOWN")
        self._detect_rings()

    def set_garage_inflation(self, ratios: dict[str, tuple[float, int]]) -> None:
        """Injected from the parts index; keeps the two assets decoupled."""
        self._garage_inflation = ratios
        vals = [r for r, n in ratios.values() if n >= 3]
        if len(vals) >= 5:
            mean = statistics.mean(vals)
            sd = statistics.pstdev(vals) or 0.12
            self._inflation_stats = (mean, sd)

    # ------------------------------------------------------------------
    # Ring detection
    # ------------------------------------------------------------------
    def _detect_rings(self) -> None:
        """Find dense, multi-insurer clusters of *repeat* interaction.

        The naive approach -- connected components over the raw graph -- fails
        badly, and failing it is instructive: a single legitimate high-volume
        garage touches hundreds of unrelated claimants, so the whole book
        collapses into one giant component and nothing is detectable.

        The fix is to distinguish a coincidence from a relationship. Two
        parties appearing on one claim together is ordinary. Appearing on two
        or more claims together is not. So we prune to the *repeat-interaction*
        subgraph (edge weight >= 2) before looking for components at all. An
        honest garage's edges are almost all weight 1 and vanish; a ring's
        edges survive, because the whole point of a ring is that the same
        parties transact with each other repeatedly.

        Surviving components must then also be dense and span multiple
        insurers -- the signature a ring cannot avoid, because spreading across
        carriers is precisely how it hides from any single one.
        """
        # ---- Stage 1: prune to repeat interactions --------------------
        pruned: dict[str, set[str]] = defaultdict(set)
        for (a, b), w in self.edge_weight.items():
            if w >= REPEAT_EDGE_MIN:
                pruned[a].add(b)
                pruned[b].add(a)

        # ---- Stage 2: cluster the *party* layer only ------------------
        # Garages and surveyors are service hubs: they legitimately connect
        # hundreds of unrelated parties, and including them in the clustering
        # step merges the entire book into one component even after pruning.
        # (That failure is worth stating plainly -- it is the trap in naive
        # graph fraud detection.) So we cluster people and vehicles, then
        # attribute the shared facilitator afterwards. This mirrors how an
        # investigator actually works: find the cluster of parties first, then
        # ask who serviced all of them.
        party = {n for n in pruned if n.startswith(("PER:", "VEH:"))}

        uf = UnionFind()
        for a in party:
            uf.add(a)
            for b in pruned[a]:
                if b in party:
                    uf.union(a, b)

        comps: dict[str, list[str]] = defaultdict(list)
        for node in party:
            comps[uf.find(node)].append(node)

        # ---- Stage 3: filter, attach facilitators, score --------------
        candidates: list[tuple[float, list[str], set[str], set[str], float]] = []
        for parties in comps.values():
            n = len(parties)
            if n < RING_MIN_SIZE:
                continue

            pset = set(parties)
            edges = sum(len(pruned[m] & pset) for m in parties) / 2
            max_edges = n * (n - 1) / 2
            density = edges / max_edges if max_edges else 0.0

            claim_ids: set[str] = set()
            for m in parties:
                claim_ids |= self.entity_claims[m]
            insurers = {self.claim_insurer.get(c, "?") for c in claim_ids}

            if density < RING_MIN_DENSITY or len(insurers) < RING_MIN_INSURERS:
                continue
            if len(claim_ids) < RING_MIN_CLAIMS:
                continue

            # Cross-driving test. A family sharing two cars is dense and
            # multi-insurer too -- and entirely innocent. What distinguishes a
            # ring is that its members drive *each other's* vehicles across
            # separate claims. Requiring that pattern is what keeps this from
            # flagging every household in the book.
            cross = 0
            for cid in claim_ids:
                cl = self.claim_parties.get(cid)
                if not cl:
                    continue
                claimant, driver = cl
                if (driver != claimant
                        and f"PER:{driver}" in pset
                        and f"PER:{claimant}" in pset):
                    cross += 1
            if cross < RING_MIN_CROSS_LINKS:
                continue

            # Attach the facilitators: garages and surveyors that serviced a
            # dominant share of the cluster's claims. A ring is defined as much
            # by its shared repairer as by its shared drivers.
            facilitators: list[str] = []
            gar = Counter()
            sur = Counter()
            for cid in claim_ids:
                for ent in self.claim_entities[cid]:
                    if ent.startswith("GAR:"):
                        gar[ent] += 1
                    elif ent.startswith("SUR:"):
                        sur[ent] += 1
            for counter in (gar, sur):
                for ent, cnt in counter.most_common(2):
                    if cnt >= max(2, 0.5 * len(claim_ids)):
                        facilitators.append(ent)

            members = sorted(pset) + sorted(facilitators)
            score = self._ring_score(len(members), density, len(insurers),
                                     len(claim_ids))
            candidates.append((score, members, claim_ids, insurers, density))

        for i, (score, members, claim_ids, insurers, density) in enumerate(
                sorted(candidates, key=lambda x: -x[0]), start=1):
            rid = f"RING-{i:03d}"
            self.rings[rid] = Ring(rid, members, sorted(claim_ids), insurers,
                                   round(density, 3), round(score, 3))
            for m in members:
                self.entity_ring.setdefault(m, rid)

    @staticmethod
    def _ring_score(size: int, density: float, insurers: int,
                    claims: int) -> float:
        """Higher for tight clusters spanning more insurers with more claims."""
        size_term = min(1.0, math.log(size + 1) / math.log(14))
        density_term = min(1.0, density / 0.6)
        insurer_term = min(1.0, (insurers - 1) / 3.0)
        volume_term = min(1.0, math.log(claims + 1) / math.log(12))
        return (0.28 * size_term + 0.30 * density_term +
                0.24 * insurer_term + 0.18 * volume_term)

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def score(self, claim: Claim, policy: Policy | None) -> FraudResult:
        signals: list[FraudSignal] = []
        nodes: set[str] = set(self.entities_of(claim))
        edges: set[tuple[str, str]] = set()

        # ---- Signal 1: ring membership -------------------------------
        ring = None
        for e in self.entities_of(claim):
            rid = self.entity_ring.get(e)
            if rid:
                ring = self.rings[rid]
                break
        if ring:
            nodes |= set(ring.members)
            for m in ring.members:
                for nb in self.adjacency[m]:
                    if nb in nodes:
                        edges.add(tuple(sorted((m, nb))))  # type: ignore[arg-type]
            signals.append(FraudSignal(
                name="ring_membership",
                score=ring.score,
                weight=WEIGHTS["ring_membership"],
                explanation=(
                    f"entity belongs to {ring.ring_id}: {len(ring.members)} linked "
                    f"parties, {len(ring.claims)} claims across "
                    f"{len(ring.insurers)} insurers ({', '.join(sorted(ring.insurers))}), "
                    f"internal density {ring.density:.2f}"),
                entities=ring.members[:12],
            ))

        # ---- Signal 2: damage recycling ------------------------------
        recycled: list[str] = []
        for asset in claim.media:
            others = self.hash_claims.get(asset.perceptual_hash, set()) - {claim.claim_id}
            if others:
                recycled.extend(sorted(others))
        if recycled:
            distinct = sorted(set(recycled))
            insurers = {self.claim_insurer.get(c, "?") for c in distinct}
            sc = min(1.0, 0.62 + 0.14 * len(distinct))
            signals.append(FraudSignal(
                name="damage_recycling",
                score=sc,
                weight=WEIGHTS["damage_recycling"],
                explanation=(
                    f"damage imagery perceptually matches {len(distinct)} prior "
                    f"claim(s) {distinct[:4]} across {len(insurers)} insurer(s)"),
                entities=distinct[:8],
            ))

        # ---- Signal 3: garage price inflation ------------------------
        if claim.garage_id:
            ratio, n = self._garage_inflation.get(claim.garage_id, (1.0, 0))
            if n >= 3:
                mean, sd = self._inflation_stats
                z = (ratio - mean) / sd if sd > 0 else 0.0
                if z > 1.0:
                    # Sharper than a linear ramp, and scaled by sample size: a
                    # garage pricing 1.5x the index median across a hundred
                    # observations is not an ambiguous case, and treating it as
                    # one was suppressing an entire fraud archetype.
                    sc = min(1.0, (z - 1.0) / 1.4)
                    sc *= min(1.0, 0.55 + 0.45 * min(1.0, n / 40))
                    signals.append(FraudSignal(
                        name="garage_inflation",
                        score=sc,
                        weight=WEIGHTS["garage_inflation"],
                        explanation=(
                            f"garage {claim.garage_id} prices at {ratio:.2f}x the "
                            f"index median (z={z:+.2f}, n={n} observations)"),
                        entities=[f"GAR:{claim.garage_id}"],
                    ))

        # ---- Signal 4: surveyor-garage affinity ----------------------
        if claim.garage_id and claim.surveyor_id:
            observed = self.surveyor_garage.get((claim.surveyor_id, claim.garage_id), 0)
            s_tot = self.surveyor_totals.get(claim.surveyor_id, 0)
            g_tot = self.garage_totals.get(claim.garage_id, 0)
            if s_tot >= 5 and g_tot >= 5 and self.total_pairings > 0:
                expected = s_tot * g_tot / self.total_pairings
                if expected > 0 and observed >= 3:
                    lift = observed / expected
                    if lift > 2.0:
                        sc = min(1.0, (lift - 2.0) / 5.0)
                        signals.append(FraudSignal(
                            name="surveyor_affinity",
                            score=sc,
                            weight=WEIGHTS["surveyor_affinity"],
                            explanation=(
                                f"surveyor {claim.surveyor_id} paired with garage "
                                f"{claim.garage_id} {observed}x vs {expected:.1f} "
                                f"expected under independence (lift {lift:.1f}x)"),
                            entities=[f"SUR:{claim.surveyor_id}",
                                      f"GAR:{claim.garage_id}"],
                        ))

        # ---- Signal 5: inception proximity ---------------------------
        if policy:
            days = policy.days_since_inception(claim.loss_date)
            if 0 <= days <= 30:
                sc = max(0.0, (30 - days) / 30.0) * 0.75
                if sc > 0.15:
                    signals.append(FraudSignal(
                        name="inception_proximity",
                        score=round(sc, 3),
                        weight=WEIGHTS["inception_proximity"],
                        explanation=(
                            f"loss occurred {days} day(s) after policy inception"),
                        entities=[f"POL:{policy.policy_no}"],
                    ))

        # ---- Aggregate: noisy-OR over independent evidence -------------
        # P(fraud) = 1 - prod(1 - strength_i), where strength = score x
        # conclusiveness. A claim is not penalised for signals that could not
        # be evaluated, and corroboration compounds naturally rather than
        # needing an ad-hoc boost.
        survive = 1.0
        for s in signals:
            survive *= (1.0 - max(0.0, min(1.0, s.score * s.weight)))
        total = 1.0 - survive

        return FraudResult(
            score=round(total, 4),
            signals=signals,
            subgraph_nodes=sorted(nodes)[:40],
            subgraph_edges=sorted(edges)[:80],
        )

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    def summary(self) -> dict:
        return {
            "entities": len(self.adjacency),
            "claims": len(self.claim_entities),
            "rings_detected": len(self.rings),
            "ring_members": sum(len(r.members) for r in self.rings.values()),
            "distinct_hashes": len(self.hash_claims),
            "recycled_hashes": sum(1 for v in self.hash_claims.values() if len(v) > 1),
            "rings": [
                {
                    "ring_id": r.ring_id,
                    "size": len(r.members),
                    "claims": len(r.claims),
                    "insurers": sorted(r.insurers),
                    "density": r.density,
                    "score": r.score,
                    "members": r.members[:14],
                }
                for r in sorted(self.rings.values(), key=lambda x: -x.score)
            ],
        }
