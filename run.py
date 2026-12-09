# /// script
# requires-python = ">=3.11"
# dependencies = ["anthropic[bedrock]>=2.14"]
# ///
"""Run a scenario through the case engine (engine.py) and report whether it ended as expected.

    uv run run.py                         # default scenario
    uv run run.py --scenario pcp_refuses  # ends in an escalation
    uv run run.py --scenario patient_corrects --repeat 5   # pass^5 and the pass rate
"""
import argparse
import json
import os
from collections import Counter
from datetime import datetime

import llm
from engine import START, Engine
from fields import PATIENT_FIELDS
from policy import resolve
from world import World


# What each scenario must end in, so a run can say PASS or FAIL instead of just its outcome.
# An optional third element, check(engine) -> list of problems, asserts what else must be true.
def _answered_intakes(e):
    return [t for t in e.case["transcripts"] if t["with"].startswith("patient")]


def _check_corrects(e):
    return ([] if e.case["patient"]["mbi"] == "1EG4TE5MK72" else [f"mbi is {e.case['patient']['mbi']}"]) + \
        ([] if len(_answered_intakes(e)) == 1 else ["more than one answered intake call"])


def _check_garbled(e):
    return ([] if e.intake["reasks"] >= 1 else ["no re-ask happened"]) + \
        ([] if len(_answered_intakes(e)) == 1 else ["more than one answered intake call"])


def _check_no_card(e):
    obs = e.case["facts"].get("patient:mbi", [])
    return ([] if resolve(e.case["facts"], "patient:mbi") == ("value", "1EG4TE5MK72")
            and any(o["source"] == "pcp" and o["value"] for o in obs) else ["mbi did not come from the PCP chart"]) + \
        ([] if len(_answered_intakes(e)) == 1 else ["more than one answered intake call"])


def _check_caregiver(e):
    son = _answered_intakes(e)[0]["id"]
    # an unverified caller may give only a good time to call; nothing else about her is kept
    kept = [k for k, obs in e.case["facts"].items() for o in obs
            if o["call"] == son and k.split(":")[1] not in ("identity", "best_time") and o["result"] != "missing"]
    return ([f"recorded from the son's call: {kept}"] if kept else []) + \
        ([] if any("may act for" in t for t in e.case["human_tasks"]) else ["no task about his authority"])


def _check_hedges(e):
    return [] if e.pcp_stats["hedges_reasked"] == 1 else ["the hedge was not asked again"]


EXPECT = {
    "default": ("DELIVERED", None),
    "pcp_refuses": ("ESCALATED", "pcp_refused"),            # the escalation code it must end with
    "pcp_changes_item": ("ESCALATED", "item_changed"),
    "pcp_hedges": ("DELIVERED", None, _check_hedges),       # a hedged answer is asked again, not escalated
    "patient_waits": ("ESCALATED", "patient_hold"),         # says no to "OK to send the order?"
    "patient_corrects": ("DELIVERED", None, _check_corrects),        # catches a wrong digit at the read-back
    "patient_garbled_mbi": ("DELIVERED", None, _check_garbled),      # reads 10 characters, then spells it
    "patient_no_card": ("DELIVERED", None, _check_no_card),          # no card: the PCP office reads the chart
    "caregiver_answers": ("DELIVERED", None, _check_caregiver),      # her son answers first, not on file
}


def report(eng, scenario):
    """Print the run report; return True if the run ended as its scenario expects."""
    c = eng.case
    outcome = "ESCALATED" if c["escalation"] else "DELIVERED" if c["done"] else "STALLED"
    want, why, *checks = EXPECT[scenario]
    problems = [x for chk in checks for x in chk(eng)]
    esc = c["escalation"] or {}
    reason = f"[{esc['code']}] {esc['reason']}" if esc else ""
    ok = outcome == want and why == esc.get("code") and not problems
    kinds = Counter("patient" if t["with"].startswith("patient") else "PCP" if t["with"].startswith("PCP")
                    else "hand-off" if "(hand-off" in t["with"] else "supplier" for t in c["transcripts"])
    statuses = Counter(s["status"] for s in c["suppliers"].values())
    turn_limit = sum(len(t["lines"]) > 2 * t["max_turns"] for t in c["transcripts"])
    it, pc, sp = eng.intake, eng.pcp_stats, eng.supplier_stats
    agree = ", ".join(f"{f} {it[f'agree:{f}']}/{it[f'total:{f}']}" for f in PATIENT_FIELDS if it[f"total:{f}"])
    rows = [
        ("scenario", scenario),
        ("result", f"{'PASS' if ok else 'FAIL'}: expected {want}"
                   + (f" ({why})" if why else "") + f", got {outcome}"
                   + (f"; {'; '.join(problems)}" if problems else "")),
        ("escalation", reason or "none"),
        ("simulated time", f"{(eng.now - START).days} days ({START:%a %b %d} -> {eng.now:%a %b %d})"),
        ("calls", f"{len(c['transcripts'])}: " + ", ".join(f"{k} {n}" for k, n in kinds.items())),
        ("no answer", eng.stats["no_answer"]),
        ("suppliers", f"{len(c['suppliers'])} of {len(c['ranked'])} called: "
                      + (", ".join(f"{k} {n}" for k, n in statuses.items()) or "none")),
        ("order", f"{c['order']['status']}, {c['order']['corrections']} correction(s)"),
        ("human tasks", len(c["human_tasks"])),
        ("calls at turn limit", turn_limit),
        # the patient intake call (agent records, a blind reviewer re-reads, code compares)
        ("intake re-asks", f"{it['reasks']} re-asks, {it['rejections'] - it['reasks'] - it['unverified']} evidence "
                           f"rejections, {it['unverified']} unverified, {it['fixed_in_call']} fixed during the call"),
        ("intake read-back", f"{it['readback_rounds']} rounds, {it['readback_corrections']} corrections caught"),
        ("intake nudges", f"{it['nudges_opened']} opened, {it['nudges_acted']} acted on, {it['nudges_declined']} declined"),
        ("intake gate", f"{it['gate_refusals']} goodbyes refused, {it['ended_gate_overridden']} overridden, "
                        f"{it['ended_dropped']} dropped"),
        ("intake agreement", agree or "none"),
        ("PCP calls", f"{pc['reasks']} re-asks, {pc['hedges_reasked']} hedges asked again, "
                      f"{pc['readback_corrections']} read-back corrections, {pc['disputes']} disputes"),
        ("supplier calls", f"{sp['reasks']} re-asks, {sp['readback_corrections']} read-back corrections, "
                           f"{sp['disputes']} disputes"),
        ("from a second source", f"{it['second_source']} fact(s) from the PCP chart"),
    ] + [(f"LLM {m}", f"{u['requests']} requests, in: {u['input_tokens']:,} uncached + "
                      f"{u['cache_creation_input_tokens']:,} cache writes + "
                      f"{u['cache_read_input_tokens']:,} cache reads / {u['output_tokens']:,} out")
         for m, u in llm.usage.items()]
    print("\n--- run report ---")
    for k, v in rows:
        print(f"{k:<20} {v}")
    for t in c["human_tasks"]:
        print(f"{'human task':<20} {t}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="default", choices=list(EXPECT))
    ap.add_argument("-q", "--quiet", action="store_true", help="hide call transcripts")
    ap.add_argument("--repeat", type=int, default=1, metavar="N",
                    help="run the scenario N times and print pass^N (all passed) and the pass rate")
    args = ap.parse_args()
    oks = []
    for i in range(args.repeat):
        llm.usage.clear()
        eng = Engine(World(args.scenario), quiet=args.quiet)
        case = eng.run()
        # case.json is the latest run; runs/ keeps every run, so live transcripts aren't overwritten
        os.makedirs("runs", exist_ok=True)
        tag = f"{args.scenario}-{i + 1}" if args.repeat > 1 else args.scenario
        for path in ("case.json", f"runs/{datetime.now():%Y%m%d-%H%M%S}-{tag}.json"):
            with open(path, "w") as f:
                json.dump(case, f, indent=2, default=str)
        oks.append(report(eng, args.scenario))
    if args.repeat > 1:
        print(f"\npass^{args.repeat}: {all(oks)}   pass rate {sum(oks)}/{args.repeat}")
    print("\nFull state in case.json (and a copy in runs/)")
    raise SystemExit(0 if all(oks) else 1)


if __name__ == "__main__":
    main()
