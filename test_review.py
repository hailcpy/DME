# /// script
# requires-python = ">=3.11"
# dependencies = ["anthropic[bedrock]>=2.14", "pydantic"]
# ///
"""Call-review regression test. Real Claude calls: needs the key, costs a few cents.

    uv run --env-file .env test_review.py        # each case 3 times
    uv run --env-file .env test_review.py 5      # each case 5 times

Each case in regression/review_cases.json is a short intake call, each in regression/pcp_review_cases.json a
short call to the doctor's office, and each in regression/supplier_review_cases.json a qualifying or hand-off call
to a supplier, with the case context the reviewer gets. It asserts whether the blind reviewer raises a concern
(and any field expectations: "fields" maps a field to its value, or "unknown"). The real supplier calls are
heldout: they once extracted wrong and were not written to the prompt.
"dev" cases paraphrase the concern examples in the prompt's scope section, so they show the prompt
says what we meant. "heldout" cases are unlike any prompt example: they show whether the test
generalises. Report both; only the held-out number says anything about cases we haven't seen.
"""
import json
import os
import sys
from collections import Counter

import llm
from fields import HANDOFF_FIELDS, PATIENT_FIELDS, PCP_FIELDS, SUPPLIER_FIELDS
from prompts import INTAKE_EXAMPLES, INTAKE_SCOPE, PCP_EXAMPLES, PCP_SCOPE, SUPPLIER_EXAMPLES, SUPPLIER_SCOPE
from session import CallResult, CallSession

RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
_load = lambda f: json.load(open(os.path.join(os.path.dirname(__file__), "regression", f)))
CASES = ([dict(c, call="patient") for c in _load("review_cases.json")]
         + [dict(c, call="pcp") for c in _load("pcp_review_cases.json")] + _load("supplier_review_cases.json"))
KINDS = {"patient": (PATIENT_FIELDS, INTAKE_SCOPE, INTAKE_EXAMPLES),   # kind -> fields, scope, examples
         "pcp": (PCP_FIELDS, PCP_SCOPE, PCP_EXAMPLES),
         "qualify": (SUPPLIER_FIELDS, SUPPLIER_SCOPE, SUPPLIER_EXAMPLES),
         "handoff": (HANDOFF_FIELDS, SUPPLIER_SCOPE, SUPPLIER_EXAMPLES)}
PATIENT = {"name": "Eleanor Martinez", "age": 72}


def check(case):
    """-> list of problems for one review of this case."""
    fields, scope, examples = KINDS[case["call"]]
    s = CallSession(PATIENT, "", fields=fields)
    for who, text in case["transcript"]:
        s.add_turn(who, text)
    result = CallResult(s.transcript, s.readbacks, {}, [], None, None, "goodbye", Counter())
    out = llm.review(result, case["context"], fields=fields, scope=scope, examples=examples)
    want = case["expect"]
    problems = []
    if "concern" in want and bool(out.concerns) != want["concern"]:
        problems.append(f"concern: expected {want['concern']}, got {out.concerns!r}")
    g = out.slots.get("go_ahead")
    if "go_ahead" in want and (g.value.decision if g and g.value else None) != want["go_ahead"]:
        problems.append(f"go_ahead: expected {want['go_ahead']!r}, got {g!r}")
    for f, v in want.get("fields", {}).items():
        slot = out.slots.get(f)
        got = None if slot is None else "unknown" if slot.status == "unknown" else getattr(slot, "value", slot.status)
        if str(got).lower() != str(v).lower():
            problems.append(f"{f}: expected {v!r}, got {got!r}")
    return problems


failed = Counter()
for case in CASES:
    results = [check(case) for _ in range(RUNS)]
    passes = sum(not r for r in results)
    print(f"{'PASS' if passes == RUNS else 'FAIL'} {passes}/{RUNS}  [{case['split']}] {case['name']}")
    for r in filter(None, results):
        print("      " + "; ".join(r))
    failed[case["split"]] += passes < RUNS
print()
for split in ("dev", "heldout"):
    n = sum(c["split"] == split for c in CASES)
    print(f"{split:8} {n - failed[split]}/{n} cases passed every run")
sys.exit(1 if sum(failed.values()) else 0)
