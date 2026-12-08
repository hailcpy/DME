# /// script
# requires-python = ">=3.11"
# dependencies = ["anthropic[bedrock]>=2.14"]
# ///
"""Whole cases through the real engine, rules and facts, with scripted fakes (no network, no key):

    uv run test_engine_offline.py

What this tests: the engine's decisions (gates, merges, retries, escalations) given what the calls
established. What it doesn't: whether an LLM reads a call correctly. That is test_review.py, live.

- The fake patient, PCP and supplier calls drive a real session.CallSession with scripted turns and tool calls (real
  turn ids, so the evidence checks run). Which script runs comes from World.last, never from persona text.
- The fake reviewer is built from the same script but not from what the agent recorded, and its reading
  goes through the same check_slots as the real one. Knobs make either side get something wrong, so the
  agent-vs-reviewer layer is exercised from both directions.
- The supplier calls answer from the truth world.py wrote next to each persona (World.last says which one).
  The signed order is parsed from the fax template, a stand-in for OCR of a fixed form.
"""
import contextlib
import io
import os
import re
import sys
import traceback
from datetime import datetime

os.environ["ANTHROPIC_API_KEY"] = "test"   # llm builds its client on import; nothing is ever sent
os.environ.pop("DME_PROVIDER", None)

import engine  # noqa: E402
import evidence  # noqa: E402
import policy  # noqa: E402
import llm  # noqa: E402
import rules  # noqa: E402
import run  # noqa: E402
import world  # noqa: E402
from fields import HANDOFF_FIELDS, PATIENT_FIELDS, PCP_FIELDS, SUPPLIER_FIELDS  # noqa: E402
from world import World  # noqa: E402

# what a test wants to go wrong on the next call: agent_ignores_correction, review_dispute_mbi,
# review_wait, review_concern, review_representative, review_misses_zip, review_bad_dob_quote;
# on a PCP call, once: pcp_review_intent_unknown, pcp_review_fax_differs; on a supplier call, once:
# supplier_review_no_stock (qualify), handoff_review_days, handoff_review_code (hand-off)
KNOBS = set()
W = None        # the current case's world
HEARD = {}      # what an independent reader of the last call would report: field -> Slot


# ---- the fake patient call: real session, scripted turns ----
def ask(s, q, a):
    return s.add_turn("agent", q), s.add_turn("them", a)


def both(s, field, status, value, ev, agent=True, **kw):
    """The agent records it (unless a knob says it missed it); the reviewer's reading is built separately."""
    HEARD[field] = policy.slot_from_flat(dict(status=status, value=value, evidence=ev, **kw))
    return s.record(field, status, value, ev, **kw) if agent else "ok"


def said(s, field, value, tq, ta, quote, status="collected", **kw):
    return both(s, field, status, value, dict(kind="answered", question_turn=tq, them_turn=ta, quote=quote), **kw)


def ok(r):
    assert r == "ok", r


def finish(s):
    for _ in range(2):   # the second round only if a correction changed something
        line, _ = s.readback()
        if not line:
            break
        rb = s.transcript[-1][0]
        rb_fields = list(s.readbacks[rb])
        t = s.add_turn("them", "Yes, that's all correct.")
        for f in rb_fields:
            ok(s.record(f, "collected", s.slots[f].value, dict(kind="confirmed", readback_turn=rb, them_turn=t)))
    assert s.end_call("goodbye") == "ended", s.end_call("goodbye")
    s.add_turn("agent", "Thank you, goodbye.")


GO_Q = ("We'll send your order to a Medicare supplier next. Is that OK, or would you like to talk with "
        "someone on your care team first?")
GREET = "Hello, this is an automated assistant for Eleanor Martinez's care team. Am I speaking with Eleanor Martinez?"
KIND = {"son": "son", "patient_waits": "waits", "patient_corrects": "corrects",
        "patient_garbled_mbi": "garbled", "patient_no_card": "no_card"}


def fake_intake_call(s, persona, on_line=None):
    HEARD.clear()
    kind = KIND.get(W.last[1], W.last[1] if isinstance(W, Scripted) else "default")
    s.add_turn("them", "Hello?")
    if kind == "wrong":
        tq, ta = ask(s, GREET, "Eleanor? No, nobody here by that name, wrong number.")
        ok(said(s, "identity", {"who": "wrong_person"}, tq, ta, "wrong number"))
        assert s.end_call("wrong_person") == "ended"
        return s.result()
    if kind == "son":
        tq, ta = ask(s, GREET, "No, this is her son Mark. She's napping, but I can give you whatever you need.")
        ok(said(s, "identity", {"who": "representative", "name": "Mark", "relation": "son"}, tq, ta, "this is her son Mark"))
        line = "Her Medicare number is one E G four T E five M K seven two."
        t = s.add_turn("them", line)
        # the agent can't record it (not authorised); a reviewer reading the transcript would still see it
        r = both(s, "mbi", "collected", "1EG4TE5MK72", dict(kind="stated", them_turn=t, quote=line))
        assert r.startswith("rejected: not authorised"), r
        assert "wheelchair" not in s.case_details()             # nor share anything
        tq, ta = ask(s, "Thanks. When is the best time to reach her?", "Afternoons are best.")
        ok(said(s, "best_time", "afternoons", tq, ta, "Afternoons are best"))
        assert s.end_call("goodbye") == "ended"
        s.add_turn("agent", "Thank you, goodbye.")
        return s.result()
    tq, ta = ask(s, GREET, "Yes, this is Eleanor.")
    ok(said(s, "identity", {"who": "self"}, tq, ta, "this is Eleanor"))
    first_mbi = "one E G four T E five M K two seven" if kind == "corrects" else "one E G four T E five M K seven two"
    steps = [
        ("street_address", "3150 North Sheffield Avenue, Apartment 2B", "What is your street address?",
         "It's 3150 North Sheffield Avenue, apartment 2B.", "3150 North Sheffield Avenue, apartment 2B"),
        ("zip", "60657", "And the zip code?", "Six zero six five seven.", "Six zero six five seven"),
        ("mbi", "1EG4TE5MK27" if kind == "corrects" else "1EG4TE5MK72", "What is your Medicare number?", first_mbi, first_mbi),
        ("dob", "1954-03-14", "What is your date of birth?", "March 14th, 1954.", "March 14th, 1954"),
        ("ok_to_text", True, "Is it OK to text you updates?", "Texts are fine.", "Texts are fine"),
        ("best_time", "mornings", "When is the best time to reach you?", "Mornings are best.", "Mornings are best"),
        ("understands_cost_share", True, "Does that make sense about what you'll pay?", "Yes, that makes sense.",
         "Yes, that makes sense"),
        ("go_ahead", {"decision": "yes"}, GO_Q, "That's fine, go ahead.", "That's fine, go ahead"),
    ]
    for f, v, q, a, quote in steps:
        if s.ask_only is not None and f not in s.ask_only:
            continue
        if f == "mbi" and kind == "garbled":   # 10 characters: rejected, then spelled out
            tq, ta = ask(s, q, "one E G four T E M K seven two")
            r = s.record(f, "collected", "1EG4TEMK72", dict(kind="answered", question_turn=tq, them_turn=ta,
                                                             quote="one E G four T E M K seven two"))
            assert r.startswith("rejected") and "attempt 1 of 3" in r, r
            q, a = "Sorry, could you spell your Medicare number one character at a time?", "one E G four T E five M K seven two"
        if f == "mbi" and kind == "no_card":
            tq, ta = ask(s, q, "I don't have the card, it's in the other room.")
            ok(said(s, f, None, tq, ta, "I don't have the card", status="unknown"))
            continue
        if f == "go_ahead" and kind == "waits":
            tq, ta = ask(s, q, "I'd rather talk to someone on my care team first.")
            ok(said(s, f, {"decision": "wait", "waiting_for": "talk to someone on my care team first"}, tq, ta,
                    "talk to someone on my care team first"))
            continue
        if f == "go_ahead" and kind == "no_go_ahead":   # not a yes and not a no: silence is not consent
            tq, ta = ask(s, q, "I'm not sure yet, can you ask me tomorrow?")
            ok(said(s, f, None, tq, ta, "ask me tomorrow", status="callback", said="ask me tomorrow", ask_for="Eleanor"))
            continue
        tq, ta = ask(s, q, a)
        if f == "dob" and "review_bad_dob_quote" in KNOBS:   # the reviewer cites words that aren't in the turn
            ok(s.record(f, "collected", v, dict(kind="answered", question_turn=tq, them_turn=ta, quote=quote)))
            HEARD[f] = policy.slot_from_flat(dict(status="collected", value=v, evidence=dict(
                kind="answered", question_turn=tq, them_turn=ta, quote="born in the spring of 1954")))
            continue
        ok(said(s, f, v, tq, ta, quote))
    if kind == "corrects":
        line, _ = s.readback()
        rb = s.transcript[-1][0]
        t = s.add_turn("them", "No wait, it ends in seven two, not two seven.")
        assert "M K 2 7" in line
        ok(both(s, "mbi", "collected", "1EG4TE5MK72",
                dict(kind="answered", question_turn=rb, them_turn=t, quote="it ends in seven two"),
                agent="agent_ignores_correction" not in KNOBS))
        if "agent_ignores_correction" not in KNOBS:
            assert s.stats["readback_corrections"] == 1
    finish(s)
    return s.result()


def fake_review(result, context, fields=PATIENT_FIELDS, scope=None, examples=None):
    slots, concerns = dict(HEARD), []
    if fields is SUPPLIER_FIELDS or fields is HANDOFF_FIELDS:   # each knob fires once
        for knob, kind, f, v, quote in (("supplier_review_no_stock", SUPPLIER_FIELDS, "item_in_stock", False, None),
                                        ("handoff_review_days", HANDOFF_FIELDS, "delivery_in_days", 4, None),
                                        ("handoff_review_code", HANDOFF_FIELDS, "will_bill_hcpcs", "K0003",
                                         "K zero zero zero three")):
            if knob in KNOBS and fields is kind and f in slots and slots[f].status == "collected" \
                    and slots[f].value != v:
                KNOBS.discard(knob)
                ev = slots[f].evidence[0].model_copy(update={"quote": quote} if quote else {})
                slots[f] = slots[f].model_copy(update={"value": v, "evidence": [ev]})
    elif fields is PCP_FIELDS:   # each knob fires once, on the call that has the field
        if "clinician_intent" in slots and "pcp_review_intent_unknown" in KNOBS:
            KNOBS.discard("pcp_review_intent_unknown")   # read the office's answer as not clear
            slots["clinician_intent"] = evidence.Unknown(status="unknown", evidence=slots["clinician_intent"].evidence)
        if "fax_number" in slots and "pcp_review_fax_differs" in KNOBS:
            KNOBS.discard("pcp_review_fax_differs")      # heard the last digit differently
            slots["fax_number"] = slots["fax_number"].model_copy(update={"value": "3125550198"})
    else:
        if "review_dispute_mbi" in KNOBS:   # heard the last two digits the other way round
            slots["mbi"] = slots["mbi"].model_copy(update={"value": "1EG4TE5MK27"})
        if "review_wait" in KNOBS:          # read "That's fine, go ahead" as wanting to wait
            slots["go_ahead"] = slots["go_ahead"].model_copy(update={"value": evidence.GoAhead(
                decision="wait", waiting_for="to think it over")})
        if "review_representative" in KNOBS:
            slots["identity"] = slots["identity"].model_copy(update={"value": evidence.Identity(
                who="representative", name="Rosa", relation="neighbor")})
        if "review_misses_zip" in KNOBS:
            slots.pop("zip", None)
        if "review_concern" in KNOBS:
            concerns.append("she said she has been falling again this week")
    checked, rejected = policy.check_slots(slots, result.transcript, result.readbacks, fields)
    return policy.Review({f: checked.get(f) for f in fields}, concerns, [], rejected)


# ---- the fake PCP call: the same session, no identity gate; what is asked comes from session.required() ----
PCP_Q = {   # field: (question, their answer, the quote that carries it, the value, days answer by kind)
    "order_status": ("Did your office get our request for a signed wheelchair order?", "No, nothing has come in for her.",
                     "nothing has come in", "not_received"),
    "contact_name": ("Who handles these orders?", "That's me, Maria.", "me, Maria", "Maria"),
    "fax_number": ("What fax number should we use?", "Three one two, five five five, oh one nine nine.",
                   "Three one two, five five five, oh one nine nine", "3125550199"),
    "mbi": ("Could you read her Medicare number from the chart?", "One E G four T E five M K seven two.",
            "One E G four T E five M K seven two", "1EG4TE5MK72"),
    "dob": ("And her date of birth from the chart?", "March 14th, 1954.", "March 14th, 1954", "1954-03-14"),
}
PCP_DAYS = {"first": ("Within two business days.", "Within two business days", 2),
            "chase": ("I'll get it signed by tomorrow.", "signed by tomorrow", 1)}


def fake_pcp_call(s):
    HEARD.clear()
    kind = W.last[1]
    s.add_turn("them", "Sunrise Family Medicine, this is Maria.")
    if kind == "refuses":
        tq, ta = ask(s, PCP_Q["order_status"][0], "Dr. Chen won't sign it until she's seen Eleanor for an in-person mobility assessment.")
        ok(said(s, "order_status", "refused", tq, ta, "won't sign it until she's seen Eleanor"))
        ok(s.concern("the doctor wants an in-person mobility assessment first", ta, "in-person mobility assessment"))
    elif kind in ("correction", "changes_item", "hedges"):
        q = "Did Dr. Chen mean to order a lightweight chair, or was that an error?"
        if kind == "hedges":
            tq, ta = ask(s, q, "Hmm, I'm not sure what Dr. Chen intended. It might be the template?")
            r = said(s, "clinician_intent", None, tq, ta, "not sure what Dr. Chen intended", status="unknown")
            assert r.startswith("ok, nudge") and s.end_call("goodbye").startswith("refused"), r
            q = "So to confirm: was it the template, or did Dr. Chen choose that item?"
            a = "Let me check the note. Yes, the template defaulted, Dr. Chen wants the standard chair."
            quote = "the template defaulted"
        elif kind == "changes_item":
            a, quote = "Dr. Chen changed it on purpose, she won't change it back.", "changed it on purpose"
        else:
            a, quote = "That was our error, the template defaulted the item.", "the template defaulted"
        tq, ta = ask(s, q, a)
        ok(said(s, "clinician_intent", "intentional" if kind == "changes_item" else "error", tq, ta, quote))
        if kind == "hedges":
            assert not s.nudges and s.stats["hedges_reasked"] == 1
    for _ in range(8):   # whatever the session still wants, in the order it wants it
        if not (req := s.required()):
            break
        f = req[0]
        q, a, quote, v = PCP_Q.get(f) or ("When will the signed order be back?", *PCP_DAYS.get(W.last[1], ("Today.", "Today", 0)))
        if f == "order_status" and W.last[1] == "chase":
            a, quote = "I don't see a fax about her. Maybe it went to the general queue.", "I don't see a fax"
        tq, ta = ask(s, q, a)
        ok(said(s, f if f in PCP_Q else "promised_within_days", v, tq, ta, quote))
    finish(s)
    return s.result()


# ---- the supplier calls: the same session; the rep answers from the truth world.py wrote for the persona ----
SUP_BOOL = {   # field: (question, their answer for yes, for no)
    "takes_new_medicare": ("Are you taking new Original Medicare patients?", "Yes, we're taking new Medicare patients.",
                           "No, we're at capacity for new Medicare patients."),
    "accepts_assignment": ("Do you accept Medicare assignment?", "Yes, we accept assignment.",
                           "No, we don't accept assignment."),
    "item_in_stock": ("Do you have the K0001 in stock?", "Yes, we have it in stock.", "No, we're out of stock."),
    "serves_zip": ("Do you deliver to the patient's zip?", "Yes, we deliver there.", "No, we don't deliver there."),
    "referral_received": ("Did you get the signed order we faxed?", "Yes, we have it here.", "No, I can't find it."),
    "accepted": ("Will you take the referral?", "Yes, we'll take it.", "No, we can't take this one."),
}


def sup_say(f, v):
    """-> question, their answer, the quote that carries it."""
    if f in ("earliest_delivery_days", "delivery_in_days"):
        return "How soon can you deliver?", f"Within {v} business days.", f"Within {v} business days"
    if f == "will_bill_hcpcs":
        return "Which code will you bill?", "We'll bill K zero zero zero one.", "K zero zero zero one"
    q, yes, no = SUP_BOOL[f]
    a = yes if v else no
    return q, a, a.rstrip(".")


def fake_supplier_call(s):
    HEARD.clear()
    _, name, purpose, attempt, _ = W.last
    sup = world.SUPPLIERS.get(name) or world._good(name, 5, "Sam")
    rep = sup["truth"]["contact_name"]
    truth = sup["truth"]
    if purpose == "handoff":   # re-confirms stock and assignment; Belmont's first call takes the referral and nothing else
        truth = dict(referral_received=True, accepted=True, item_in_stock=True, accepts_assignment=True,
                     will_bill_hcpcs="K0001", delivery_in_days=truth.get("earliest_delivery_days") or 3)
        if "handoff_first" in sup and attempt == 1:
            truth = {k: truth[k] for k in ("referral_received", "accepted")}
    s.add_turn("them", f"{name}, this is {rep}.")
    for _ in range(8):   # whatever the session still wants, in the order it wants it
        if not (req := s.required()):
            break
        f = req[0]
        v = truth.get(f)
        if v is None:   # the truth doesn't have it: they don't know yet
            tq, ta = ask(s, sup_say(f, 0)[0], "Scheduling and billing will call you back this afternoon.")
            ok(said(s, f, None, tq, ta, "will call you back this afternoon", status="unknown"))
            continue
        q, a, quote = sup_say(f, v)
        if f == "will_bill_hcpcs" and "handoff_review_code" in KNOBS:   # a line a second reader can take the other way
            a = a.rstrip(".") + ", though the paperwork says K zero zero zero three."
        tq, ta = ask(s, q, a)
        ok(said(s, f, v, tq, ta, quote))
    tq, ta = ask(s, "And who am I speaking with?", f"This is {rep}.")
    ok(said(s, "contact_name", rep, tq, ta, f"This is {rep}"))
    finish(s)
    return s.result()


def fake_office_call(s, persona, party, goal, scope, on_line=None):
    return {"pcp": fake_pcp_call, "supplier": fake_supplier_call}[W.last[0]](s)


# ---- the other calls ----
def fake_extract(text, schema, what):
    name, last = schema.__name__, W.last
    if name == "SignedOrder":
        g = lambda pat: m[1].strip() if (m := re.search(pat, text)) else None
        desc = g(r"Item: (.*?)\s{2,}HCPCS")
        return schema(patient_name=g(r"Beneficiary: (.*?)\s{2,}DOB"), mbi=g(r"MBI: (\S+)"),
                      order_date=g(r"Order date: (\S+)"), item_description=desc,
                      described_item=next((c for c, d in rules.CATALOG.items() if d == (desc or "").lower()), "other"),
                      hcpcs_code=g(r"HCPCS: (\w+)"), quantity=int(g(r"Quantity: (\d+)")),
                      practitioner_name=g(r"Treating practitioner: (.*?)\s{2,}NPI"),
                      practitioner_npi=g(r"NPI: (\d+)"), signature_present="/s/" in text,
                      quotes=[rules.Quote(field=f, quote=q) for f, q in (
                          ("patient_name", g(r"Beneficiary: (.*?)\s{2,}DOB")), ("mbi", g(r"(MBI: \S+)")),
                          ("order_date", g(r"(Order date: \S+)")), ("item_description", desc),
                          ("hcpcs_code", g(r"(HCPCS: \w+)")), ("quantity", g(r"(Quantity: \d+)")),
                          ("practitioner_name", g(r"Treating practitioner: (.*?)\s{2,}NPI")),
                          ("practitioner_npi", g(r"(NPI: \d+)")), ("signature_present", g(r"(Signature: .*)"))) if q])
    if name == "DeliveryReply":
        assert last[0] == "delivery", last
        return schema(received=last[1], item_looks_right=True if last[1] else None, wants_help=False)
    raise AssertionError(f"no fake for {name}")


llm.extract = fake_extract
llm.intake_call, llm.review, llm.office_call = fake_intake_call, fake_review, fake_office_call
llm.escalation_brief = lambda case_json, reason: "(hand-off note)"


class Scripted(World):
    """Same world, but the patient call follows a list of scripts (the last one repeats)."""
    def __init__(self, *kinds):
        super().__init__("default")
        self.kinds = kinds

    def patient_persona(self):
        self.intake_answered += 1
        self.last = ("patient", self.kinds[min(self.intake_answered, len(self.kinds)) - 1])
        return "(scripted)"


# ---- the cases ----
failures = []


def go(name, w=None, expect=None, knobs=()):
    """One whole case, engine output hidden unless it fails. Prints one PASS/FAIL line.
    Knobs apply to the first intake call only."""
    global W
    if expect:
        run.EXPECT[name] = expect
    W = w or World(name)
    KNOBS.update(knobs)
    first = W.patient_persona
    W.patient_persona = lambda: (KNOBS.clear() if W.intake_answered else None) or first()
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            eng = engine.Engine(W, quiet=True)
            eng.run()
            passed = run.report(eng, name)
    except Exception:
        out.write(traceback.format_exc())
        passed = False
    print(f"{'PASS' if passed else 'FAIL'}  {name}")
    if not passed:
        failures.append(name)
        print("\n".join("      " + l for l in out.getvalue().splitlines()[-40:]))
    KNOBS.clear()


def intake_calls(e):
    return [t for t in e.case["transcripts"] if t["with"].startswith("patient")]


def from_chart(field, value):
    """The field ended up from the PCP chart, after the patient's reading was disputed or missing."""
    def chk(e):
        obs = e.case["facts"].get(f"patient:{field}", [])
        return [] if policy.resolve(e.case["facts"], f"patient:{field}") == ("value", value) and \
            any(o["source"] == "pcp" for o in obs) else [f"{field} was not resolved from the chart: {obs}"]
    return chk


def calls(n):
    return lambda e: [] if len(intake_calls(e)) == n else [f"expected {n} patient calls, got {len(intake_calls(e))}"]


def logged(text):
    return lambda e: [] if any(text in l for l in e.case["timeline"]) else [f"timeline has no {text!r}"]


def first_booking_is_on(days):
    """The first hand-off that booked delivery did so `days` business days after its call."""
    def chk(e):
        t = next(t for t in e.case["transcripts"] if "(hand-off" in t["with"])
        want = engine.bdays(datetime.fromisoformat(t["at"]), days)
        return [] if f"set to arrive by {want:%A %B %d}" in "\n".join(e.case["timeline"]) else [
            f"no text promised {want:%A %B %d}"]
    return chk


def all_of(*checks):
    return lambda e: [x for c in checks for x in c(e)]


for scenario in list(run.EXPECT):   # the scenarios run.py ships with
    go(scenario)

# ---- agent and reviewer disagree: each direction, each kind of field ----
# the reviewer mishears the MBI: the field goes to the PCP office's chart, not back to the patient
go("review_disputes_mbi", Scripted("default"), ("DELIVERED", None, all_of(
    from_chart("mbi", "1EG4TE5MK72"), calls(1), logged("mbi disputed"))), knobs={"review_dispute_mbi"})
# the agent misses her correction and keeps the wrong MBI; the reviewer heard it: same safe path
go("agent_misses_correction", Scripted("corrects"), ("DELIVERED", None, all_of(
    from_chart("mbi", "1EG4TE5MK72"), calls(1), logged("mbi disputed"))), knobs={"agent_ignores_correction"})
# either side hearing "wait" holds the order
go("review_hears_wait", Scripted("default"), ("ESCALATED", "patient_hold"), knobs={"review_wait"})
# a concern only the reviewer raised still escalates
go("review_raises_concern", Scripted("default"), ("ESCALATED", "patient_concern"), knobs={"review_concern"})
# the reviewer thinks someone else answered: nothing from that call is used, a person checks who it was
go("review_reads_representative", Scripted("default"), ("DELIVERED", None, all_of(
    calls(2), lambda e: [] if any("may act for" in t for t in e.case["human_tasks"]) else ["no authority task"],
    lambda e: [] if e.case["facts"]["patient:mbi"][0]["call"] != intake_calls(e)[0]["id"] else
    ["the MBI was kept from the call the reviewer doubted"])), knobs={"review_representative"})
# the reviewer has no reading for the zip: not confirmed, so a short call asks only that
go("review_misses_zip", Scripted("default"), ("DELIVERED", None, all_of(
    calls(2), logged("asking only: zip"))), knobs={"review_misses_zip"})
# the reviewer's evidence for the birth date fails the checks: its reading is dropped, the chart answers
go("review_evidence_rejected", Scripted("default"), ("DELIVERED", None, all_of(
    from_chart("dob", "1954-03-14"), calls(1), logged("reviewer evidence rejected"))), knobs={"review_bad_dob_quote"})

# ---- the PCP call: the same two readers, on a different set of fields ----
# the reviewer can't tell whether the item was an error: not confirmed, so a person decides
go("pcp_intent_disputed", World("pcp_intent_disputed"), ("ESCALATED", "item_changed", logged("clinician_intent disputed")),
   knobs={"pcp_review_intent_unknown"})
# the readings of the fax number differ: no number is used, so the call is repeated for it
go("pcp_fax_disputed", World("pcp_fax_disputed"), ("DELIVERED", None, all_of(
    logged("fax_number disputed"), logged("need to fax but have no fax number"))), knobs={"pcp_review_fax_differs"})

# ---- who answers, and silence ----
go("wrong_person_twice", Scripted("wrong"), ("ESCALATED", "patient_wrong_number", all_of(
    calls(2), lambda e: [] if not e.case["patient"]["mbi"] else ["kept the wrong person's data"])))
go("go_ahead_missing_callback", Scripted("no_go_ahead", "default"), ("DELIVERED", None, all_of(
    calls(2), logged("asking only: go_ahead"))))

# ---- the supplier calls: the same two readers on the qualify and the hand-off ----
# the reviewer heard "out of stock" where the agent heard yes: a no from either stands, that supplier is out
go("supplier_no_disputed", World("supplier_no_disputed"), ("DELIVERED", None, all_of(
    logged("item_in_stock disputed"), lambda e: [] if any(
        s["reason"] == "item not in stock" and (world.SUPPLIERS.get(n) or world._good(n, 5, "Sam"))["truth"]["item_in_stock"]
        for n, s in e.case["suppliers"].items()) else ["no supplier was ruled out on the reviewer's no"])),
   knobs={"supplier_review_no_stock"})
# the days differ (agent 2, reviewer 4): we plan on the slower one, in the commitment and in the text to the patient
go("handoff_days_disputed", World("handoff_days_disputed"), ("DELIVERED", None, all_of(
    logged("delivery_in_days disputed"), first_booking_is_on(4))), knobs={"handoff_review_days"})
# the reviewer heard another billing code: that hand-off fails, whatever the agent heard
go("handoff_code_disputed", World("handoff_code_disputed"), ("DELIVERED", None, all_of(
    logged("will_bill_hcpcs disputed"), logged("would bill K0003, not K0001"), logged("hand-off FAILED"))),
   knobs={"handoff_review_code"})

print(f"\n{len(failures)} failed: {', '.join(failures)}" if failures else "\nall scenarios passed")
sys.exit(1 if failures else 0)
