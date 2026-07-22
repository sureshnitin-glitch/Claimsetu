# ClaimSetu

**An orchestration spine for motor insurance claims.**
ATOM Season 9 · Problem Statement 6 · Bajaj Finserv Direct Limited

A working end-to-end prototype of the claims platform described in the strategy
report — not a mock-up. The rules engine, parts-price index, fraud graph,
confidence routing and state machine are all really implemented, run against a
generated multi-insurer book, and are covered by 64 tests.

---

## Quick start

No installation, no dependencies. Python 3.10+ and standard library only.

```bash
cd claimsetu

python3 -m claimsetu.cli                      # full run + KPI report
python3 -m unittest discover -s tests -v      # 64 tests
python3 -m claimsetu.cli --rings              # fraud graph findings
python3 -m claimsetu.cli --trace CLM000123    # one claim, decision by decision
python3 -m claimsetu.cli --demo demo/data.js  # regenerate the dashboard data
```

Then open **`demo/index.html`** in a browser for the visual console.

> `pip install` is not required and not used. That is deliberate: a judge should
> be able to run this on any machine with Python already on it.

---

## What actually runs

| Module | What it does | Real or simulated |
|---|---|---|
| `rules.py` | Coverage, exclusions, depreciation slabs, deductibles, total-loss test | **Real** — Indian motor OD depreciation, fully traceable |
| `parts_index.py` | Hierarchical price index, confidence intervals, garage inflation | **Real** statistics over generated observations |
| `fraudgraph.py` | Union-find, repeat-interaction pruning, ring detection, noisy-OR scoring | **Real** graph algorithms, no library |
| `routing.py` | Six-signal confidence aggregation, green/amber/red banding | **Real** |
| `orchestrator.py` | State machine, concurrent fan-out, decision log, settlement | **Real** (ThreadPoolExecutor; speed-up is measured) |
| `verification.py` | DigiLocker / VAHAN / Sarathi facade, OCR fallback | Facade over generated registry data |
| `damage.py` | Capture gate, adversarial media checks, damage assessment | Capture gate and integrity checks are real; the CV model is **simulated with calibrated confidence** |
| `synth.py` | Multi-insurer book with three planted fraud archetypes | Generator |

The damage model is the one deliberately simulated component. That is the
honest choice: part-level damage CV is the piece of this stack that is genuinely
commoditised — Tractable, CCC and Ravin all sell it — so the prototype treats it
as a swappable dependency and invests instead in the parts that are not
purchasable.

---

## Sample output

```
  BAND MIX  (the headline KPI - not average TAT)
    GREEN       145     19.4%
    AMBER       311     41.6%
    RED         292     39.0%

  TURNAROUND TIME
    Median              0.72 d   (baseline 6.10 d)   -88.1%
    P90                 3.43 d   (baseline 8.51 d)   -59.6%

  FRAUD DETECTION AT FNOL
    Precision 62.7%   Recall 82.3%   F1 0.712
      INFLATION     36/54  detected (67%)
      RECYCLING     18/18  detected (100%)
      RING          30/30  detected (100%)

  GUARDRAILS
    Fraudulent claims auto-settled    3.92%
    False-decline rate                0.67%
```

All three planted fraud archetypes are recovered **from the data alone** — the
generator's ground-truth labels are never read by any engine module, and a test
enforces that by flipping every label and asserting the decisions do not move.

---

## Architectural principles, and where each is enforced

| | Principle | Enforced by |
|---|---|---|
| **P1** | Verified data over extracted data | `verification.py` — registry first, OCR only as fallback; OCR identity can never reach GREEN |
| **P2** | Deterministic control of money | `rules.py` owns every rupee; `explain_to_customer` may only render values already computed |
| **P3** | Concurrency over sequence | `orchestrator.py` fan-out; speed-up is measured wall-clock, not asserted |
| **P4** | Confidence is routed, not hidden | `routing.py` — six signals, worst governs, no blanket automation rate |
| **P5** | Every decision is reconstructable | `DecisionRecord` append-only log with module versions and per-stage timings |
| **P6** | Consent is a first-class object | Registry path requires consent; cross-insurer exchange framed through the IIB channel |

---

## Three bugs worth knowing about

These were found while building, and each one is instructive rather than
embarrassing. They are documented in the source at the point of the fix.

**1. Connected components collapsed the entire book into one ring.**
The naive fraud-graph approach — components over the raw entity graph — returned
zero usable rings, because a single high-volume garage touches hundreds of
unrelated claimants and merges everything. The fix is to distinguish a
coincidence from a relationship: prune to edges where two parties share **two or
more** claims, cluster only the party layer, attach the facilitating garage
afterwards, and require members to drive **each other's** vehicles. That last
test is what stops an innocent multi-car household being flagged.
*A regression test now asserts that a busy garage alone produces no ring.*

**2. Two green gates silently contradicted each other.**
Estimate confidence was scaled by one constant and the routing layer's interval
ceiling by another, so a claim could satisfy the interval rule and fail the
confidence rule for the same underlying number. Straight-through processing sat
at 0.5%. Confidence is now the direct complement of relative interval width, so
a 28%-wide band yields exactly the 0.72 green threshold.
*A test now pins the two together.*

**3. The same claim could route differently on replay.**
Registry availability was drawn from a shared mutable RNG, so a claim's band
depended on *processing order* — meaning a replay of the audit log could produce
a different answer from the one the customer was given. That is a direct
violation of P5. Draws are now keyed deterministically on the claim id.
*Caught by the replay test, which is exactly why the suite replays.*

---

## Reading the numbers honestly

- **The book is more fraudulent than reality.** Roughly 14% of generated claims
  are planted fraud, against real-world motor estimates nearer 10%. Detection
  rates would look different on a cleaner book.
- **The baseline is modelled, not measured.** It assumes a competent but
  sequential incumbent: intake, documents, survey scheduling, assessment,
  approval, with a physical survey on ~66% of claims. It is deliberately not a
  straw man, but it is an assumption, not an observation.
- **The damage model is simulated.** Its accuracy is a parameter, not a result.
  What the prototype demonstrates is how the *system* behaves given a model of
  that quality — including what happens when the model is uncertain.
- **GREEN at ~19% is a launch figure, not the target.** The roadmap's 40–50%
  arrives once the parts index tightens and registry coverage rises; both are
  visible in the run as the binding constraints.

---

## Layout

```
claimsetu/
├── claimsetu/
│   ├── models.py         domain objects, enums, decision record
│   ├── synth.py          multi-insurer generator + planted fraud
│   ├── verification.py   DigiLocker / VAHAN / Sarathi, OCR fallback
│   ├── damage.py         capture gate, adversarial defence, assessment
│   ├── parts_index.py    the price index + supplementary tolerance
│   ├── fraudgraph.py     the cross-insurer graph
│   ├── rules.py          deterministic coverage engine
│   ├── routing.py        confidence aggregation and banding
│   ├── orchestrator.py   state machine and concurrent fan-out
│   ├── metrics.py        KPIs, PR curve, guardrails
│   └── cli.py            runner
├── tests/test_claimsetu.py    64 tests, stdlib unittest
└── demo/
    ├── index.html        self-contained console (open directly)
    └── data.js           generated payload
```

---

## The argument the code is making

Everything in this stack except two components can be bought. The damage model
is commoditised. OCR is commoditised. The rules engine is table stakes.

What cannot be bought is the **cross-insurer fraud graph** — which needs a
neutral host, because a carrier asking its competitors for claim data gets
nowhere — and the **Indian parts-price index**, which compounds with every claim
and every insurer added.

Both are available to an intermediary sitting across nineteen insurers, and to
almost nobody else. That is the whole submission, and it is why the prototype
spends its effort there rather than on the model everyone else will demo.
