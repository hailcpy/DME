# /// script
# requires-python = ">=3.11"
# dependencies = ["anthropic[bedrock]>=2.14", "pydantic"]
# ///
"""Intake-review regression test. Real Claude calls: needs the key, costs a few cents.

    uv run --env-file .env test_review.py        # each case 3 times
    uv run --env-file .env test_review.py 5      # each case 5 times

Each case in regression/review_cases.json is a short intake call with the case context the
reviewer gets. It asserts whether the blind reviewer raises a concern (and any field expectations).
"dev" cases paraphrase the concern examples in the prompt's scope section, so they show the prompt
says what we meant. "heldout" cases are unlike any prompt example: they show whether the test
generalises. Report both; only the held-out number says anything about cases we haven't seen.
"""
import json
import os
import sys
from collections import Counter

import facts
import llm

RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
CASES = json.load(open(os.path.join(os.path.dirname(__file__), "regression", "review_cases.json")))
PATIENT = {"name": "Eleanor Martinez", "age": 72}


def check(case):
    """-> list of problems for one review of this case."""
    s = facts.IntakeSession(PATIENT, "")
    for who, text in case["transcript"]:
        s.add_turn(who, text)
    result = facts.CallResult(s.transcript, s.readbacks, {}, [], None, None, "goodbye", Counter())
    out = llm.review(result, case["context"], PATIENT)
    want = case["expect"]
    problems = []
    if "concern" in want and bool(out.concerns) != want["concern"]:
        problems.append(f"concern: expected {want['concern']}, got {out.concerns!r}")
    g = out.slots.get("go_ahead")
    if "go_ahead" in want and (g.value.decision if g and g.value else None) != want["go_ahead"]:
        problems.append(f"go_ahead: expected {want['go_ahead']!r}, got {g!r}")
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
