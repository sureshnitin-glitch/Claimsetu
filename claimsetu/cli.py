"""Command-line runner.

    python -m claimsetu.cli                 # full run + KPI report
    python -m claimsetu.cli --trace CLM...  # single-claim decision trace
    python -m claimsetu.cli --rings         # fraud graph findings
    python -m claimsetu.cli --export out.json
    python -m claimsetu.cli --demo demo/data.js
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .fraudgraph import FraudGraph
from .metrics import evaluate, format_report, pr_curve
from .models import Band
from .orchestrator import build_engine
from .synth import build_portfolio


def _run(seed: int, n_claims: int, verbose: bool = True):
    if verbose:
        print("Generating synthetic multi-insurer portfolio ...", file=sys.stderr)
    portfolio = build_portfolio(seed=seed, n_claims=n_claims)

    if verbose:
        print(f"  vehicles {len(portfolio.vehicles):,} | policies "
              f"{len(portfolio.policies):,} | garages {len(portfolio.garages)} | "
              f"claims {len(portfolio.claims):,} "
              f"({len(portfolio.fraud_claim_ids)} planted fraudulent)",
              file=sys.stderr)
        print("Building parts index and fraud graph ...", file=sys.stderr)

    engine = build_engine(portfolio)

    if verbose:
        cov = engine.index.coverage_report()
        print(f"  index: {cov['observations']:,} observations, "
              f"{cov['parts_covered']} parts, {cov['cells_l1_tight']} tight cells",
              file=sys.stderr)
        gs = engine.graph.summary()
        print(f"  graph: {gs['entities']:,} entities, {gs['rings_detected']} rings, "
              f"{gs['recycled_hashes']} recycled media hashes", file=sys.stderr)
        print("Processing claims ...", file=sys.stderr)

    processed = engine.process_all(portfolio.claims)
    speedup = (engine.stats.sequential_equivalent_s /
               engine.stats.concurrent_wall_s) if engine.stats.concurrent_wall_s else 1.0
    report = evaluate(processed, concurrency_speedup=speedup)
    curve = pr_curve(processed)
    engine.shutdown()
    return portfolio, engine, processed, report, curve


def _trace(processed, claim_id: str) -> str:
    match = next((p for p in processed if p.claim.claim_id == claim_id), None)
    if match is None:
        return f"No claim {claim_id} in this run."

    r = match.record
    L = []
    add = L.append
    add("=" * 74)
    add(f"  DECISION TRACE  {claim_id}")
    add("=" * 74)
    add(f"  Final state : {r.state.value}")
    add(f"  Band        : {r.band.value if r.band else '-'}")
    add(f"  TAT         : {r.tat_hours:.1f} h   (baseline {r.baseline_tat_hours:.1f} h)")
    add("")
    add("  VERIFICATION")
    add(f"    source={r.verification.source.value}  "
        f"confidence={r.verification.confidence:.2f}")
    for n in r.verification.notes:
        add(f"      - {n}")
    add("")
    add("  ASSESSMENT")
    add(f"    severity={r.assessment.overall_severity.value}  "
        f"confidence={r.assessment.confidence:.2f}  "
        f"structural_suspicion={r.assessment.structural_suspicion}")
    for i in r.assessment.items:
        add(f"      - {i.part:<22} {i.severity.value:<9} "
            f"{'replace' if i.replace else 'repair ':<8} conf={i.cv_confidence:.2f}")
    for n in r.assessment.notes:
        add(f"      ! {n}")
    add("")
    add("  ESTIMATE")
    add(f"    subtotal Rs {r.estimate.subtotal:,.0f}  "
        f"[Rs {r.estimate.interval_low:,.0f} - Rs {r.estimate.interval_high:,.0f}]  "
        f"confidence={r.estimate.confidence:.2f}")
    for ln in r.estimate.lines:
        add(f"      - {ln['part']:<22} Rs {ln['unit_price']:>9,.0f}  "
            f"({ln['granularity']})")
    add("")
    add("  FRAUD")
    add(f"    score={r.fraud.score:.3f}")
    if r.fraud.signals:
        for s in r.fraud.signals:
            add(f"      - {s.name} ({s.score:.2f} x w{s.weight:.2f}): {s.explanation}")
    else:
        add("      - no network anomaly detected")
    add("")
    add("  COVERAGE  (deterministic rules engine)")
    for t in r.coverage.trace:
        add(f"      {t}")
    add(f"    -> payable={r.coverage.payable}  "
        f"net=Rs {r.coverage.net_payable:,.0f}  ambiguous={r.coverage.ambiguous}")
    add("")
    add("  ROUTING")
    for k, v in r.routing.signals.items():
        add(f"      {k:<24} {v:.2f}")
    add(f"    -> {r.routing.band.value}: {r.routing.rationale}")
    add("")
    if match.authorisation:
        a = match.authorisation
        add("  SETTLEMENT")
        add(f"    cashless={a.cashless}  garage={a.garage_id}  "
            f"authorised=Rs {a.authorised_amount:,.0f}")
        add(f"    supplementary pre-auth tolerance Rs {a.supplementary_tolerance:,.0f}")
        add(f"    parts ETA {a.parts_eta_days} d")
        add(f"    {a.note}")
        add("")
    add("  CUSTOMER EXPLANATION")
    add(f"    {r.customer_explanation}")
    add("=" * 74)
    return "\n".join(L)


def _rings(engine) -> str:
    gs = engine.graph.summary()
    L = ["=" * 74, "  FRAUD GRAPH FINDINGS", "=" * 74,
         f"  Entities {gs['entities']:,} | claims {gs['claims']:,} | "
         f"rings {gs['rings_detected']} | recycled hashes {gs['recycled_hashes']}",
         ""]
    for r in gs["rings"]:
        L.append(f"  {r['ring_id']}  score={r['score']:.3f}  size={r['size']}  "
                 f"claims={r['claims']}  density={r['density']:.2f}")
        L.append(f"     insurers: {', '.join(r['insurers'])}")
        L.append(f"     members : {', '.join(r['members'][:8])}"
                 + (" ..." if r["size"] > 8 else ""))
        L.append("")
    L.append("  Each ring spans multiple insurers by construction -- which is why")
    L.append("  no single carrier could have detected it from its own book alone.")
    L.append("=" * 74)
    return "\n".join(L)


def _demo_payload(portfolio, engine, processed, report) -> dict:
    """Compact payload for the HTML dashboard."""
    def claim_row(pc):
        r = pc.record
        return {
            "id": pc.claim.claim_id,
            "band": r.band.value if r.band else "RED",
            "state": r.state.value,
            "insurer": portfolio.policies[pc.claim.policy_no].insurer
            if pc.claim.policy_no in portfolio.policies else "?",
            "peril": pc.claim.peril,
            "reg": pc.claim.registration,
            "garage": pc.claim.garage_id,
            "payable": round(r.coverage.net_payable, 0) if r.coverage else 0,
            "gross": round(r.coverage.gross_assessed, 0) if r.coverage else 0,
            "dep": round(r.coverage.depreciation, 0) if r.coverage else 0,
            "ded": round(r.coverage.deductible, 0) if r.coverage else 0,
            "fraud": round(r.fraud.score, 3) if r.fraud else 0,
            "tat": round(r.tat_hours, 1),
            "base": round(r.baseline_tat_hours, 1),
            "signals": r.routing.signals if r.routing else {},
            "rationale": r.routing.rationale if r.routing else "",
            "hard_fails": r.routing.hard_fails if r.routing else [],
            "narrative": pc.fraud_narrative,
            "explanation": r.customer_explanation,
            "trace": r.coverage.trace if r.coverage else [],
            "verify": {
                "source": r.verification.source.value,
                "confidence": r.verification.confidence,
                "notes": r.verification.notes,
            } if r.verification else {},
            "assess": {
                "severity": r.assessment.overall_severity.value,
                "confidence": r.assessment.confidence,
                "structural": r.assessment.structural_suspicion,
                "items": [{"part": i.part, "sev": i.severity.value,
                           "replace": i.replace, "conf": i.cv_confidence}
                          for i in r.assessment.items],
            } if r.assessment else {},
            "estimate": {
                "subtotal": round(r.estimate.subtotal, 0),
                "low": round(r.estimate.interval_low, 0),
                "high": round(r.estimate.interval_high, 0),
                "confidence": r.estimate.confidence,
                "lines": r.estimate.lines,
            } if r.estimate else {},
            "auth": {
                "cashless": pc.authorisation.cashless,
                "tolerance": pc.authorisation.supplementary_tolerance,
                "eta": pc.authorisation.parts_eta_days,
                "note": pc.authorisation.note,
            } if pc.authorisation else None,
            "isFraud": pc.claim._is_fraud,
            "fraudType": pc.claim._fraud_type,
        }

    # Showcase set: a clean green, a fraud-ring red, a recycling case, an
    # OCR-fallback amber, a total loss, and a repudiation.
    picks: list = []
    seen: set[str] = set()

    def pick(pred, label, limit=1):
        n = 0
        for pc in processed:
            if n >= limit or pc.claim.claim_id in seen:
                continue
            if pred(pc):
                row = claim_row(pc)
                row["showcase"] = label
                picks.append(row)
                seen.add(pc.claim.claim_id)
                n += 1

    pick(lambda p: p.record.band is Band.GREEN and not p.claim._is_fraud,
         "Clean claim, settled straight through", 2)
    pick(lambda p: p.claim._fraud_type == "RING" and p.record.fraud.score > 0.3,
         "Collusion ring caught at FNOL", 2)
    pick(lambda p: p.claim._fraud_type == "RECYCLING" and p.record.fraud.score > 0.3,
         "Recycled damage imagery", 1)
    pick(lambda p: p.record.verification.source.value == "OCR",
         "OCR fallback -> confidence routed down", 1)
    pick(lambda p: p.record.coverage and p.record.coverage.total_loss,
         "Constructive total loss", 1)
    pick(lambda p: p.record.coverage and not p.record.coverage.payable,
         "Repudiated by the rules engine", 1)
    pick(lambda p: p.record.assessment and p.record.assessment.structural_suspicion,
         "Structural suspicion -> physical survey", 1)

    gs = engine.graph.summary()
    return {
        "generated": True,
        "kpi": report.to_dict(),
        "graph": gs,
        "index": engine.index.coverage_report(),
        "versions": engine.versions,
        "showcase": picks,
        "claims": [claim_row(p) for p in processed[:240]],
        "portfolio": {
            "vehicles": len(portfolio.vehicles),
            "policies": len(portfolio.policies),
            "garages": len(portfolio.garages),
            "surveyors": len(portfolio.surveyors),
            "claims": len(portfolio.claims),
            "planted_fraud": len(portfolio.fraud_claim_ids),
            "insurers": sorted({p.insurer for p in portfolio.policies.values()}),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="claimsetu",
                                 description="ClaimSetu end-to-end claims engine")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--claims", type=int, default=700,
                    help="number of honest claims to generate")
    ap.add_argument("--trace", metavar="CLAIM_ID", help="print a full decision trace")
    ap.add_argument("--rings", action="store_true", help="print fraud graph findings")
    ap.add_argument("--export", metavar="PATH", help="write the KPI report as JSON")
    ap.add_argument("--demo", metavar="PATH", help="write demo data for the dashboard")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    portfolio, engine, processed, report, curve = _run(
        args.seed, args.claims, verbose=not args.quiet)

    if args.rings:
        print(_rings(engine))
        return 0

    if args.trace:
        print(_trace(processed, args.trace))
        return 0

    print(format_report(report, curve))

    if args.export:
        Path(args.export).write_text(json.dumps(report.to_dict(), indent=2))
        print(f"\nKPI JSON written to {args.export}")

    if args.demo:
        payload = _demo_payload(portfolio, engine, processed, report)
        payload["pr_curve"] = curve
        out = Path(args.demo)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("window.CLAIMSETU_DATA = "
                       + json.dumps(payload, separators=(",", ":")) + ";")
        print(f"Demo data written to {args.demo} ({out.stat().st_size / 1024:.0f} KB)")

    # A run is only successful if the guardrails held.
    g = report.guardrails
    if g["fraud_auto_settled_rate"] > 0.05:
        print("\n[WARN] guardrail breached: too many fraudulent claims auto-settled.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
