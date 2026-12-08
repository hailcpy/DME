# /// script
# requires-python = ">=3.11"
# dependencies = ["anthropic[bedrock]>=2.14"]
# ///
"""Extraction regression test. Real Claude calls: needs the key, costs a few cents.

    uv run --env-file .env test_extract.py        # each case 3 times
    uv run --env-file .env test_extract.py 5      # each case 5 times

Each case in regression/extract_cases.json is a real transcript that once extracted wrong.
It asserts only the fields that mattered, not the whole output (wording varies run to run),
and runs every case several times because one pass proves little. Add a case every time a
live run gets a fact wrong; run this after every prompt or schema change.
"""
import json
import os
import sys

import llm
import rules

RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
RULES = {"SupplierCall": rules.qualify,
         "HandoffCall": lambda out: rules.handoff_outcome(out, "K0001")}  # fixtures are K0001 cases
CASES = json.load(open(os.path.join(os.path.dirname(__file__), "regression", "extract_cases.json")))


def check(case):
    """-> list of problems for one extraction of this case."""
    out = llm.extract(llm.as_text(case["transcript"]), getattr(rules, case["schema"]), case["what"])
    got = out.model_dump()
    problems = [f"{k}: expected {'non-empty' if want == 'nonempty' else want!r}, got {got[k]!r}"
                for k, want in case["expect"].items()
                if (not got[k] if want == "nonempty" else got[k] != want)]
    if "expect_rule" in case:   # what the deterministic rule makes of these facts
        got_rule = RULES[case["schema"]](out)
        if got_rule[0] != case["expect_rule"]:
            problems.append(f"rule: expected {case['expect_rule']}, got {got_rule}")
    return problems


failed = 0
for case in CASES:
    results = [check(case) for _ in range(RUNS)]
    passes = sum(not r for r in results)
    print(f"{'PASS' if passes == RUNS else 'FAIL'} {passes}/{RUNS}  {case['name']}")
    for r in filter(None, results):
        print("      " + "; ".join(r))
    failed += passes < RUNS
print(f"\n{len(CASES) - failed}/{len(CASES)} cases passed every run")
sys.exit(1 if failed else 0)
