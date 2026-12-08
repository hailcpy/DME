"""Checks for facts.py (no API key needed): uv run --with pydantic test_facts.py"""
import json

from facts import (PATIENT_FIELDS as PF, Answered, Callback, Collected, Confirmed, Declined, GoAhead, Identity, IntakeSession, Review, Stated,
                   Unknown, Unverified, apply_policy, check_evidence, check_slots, coerce, compare, normalize,
                   observe, patient_updates, resolve, slot_from_flat, spoken_chars)

PAT = {"name": "Eleanor Martinez", "age": 72}
DISCLOSE = "Item: standard manual wheelchair, from Dr. Chen at Sunrise Family Medicine. You pay 20% after the deductible."
OK = lambda r: r == "ok"


def bad(fn, *a):
    try:
        fn(*a)
    except ValueError as e:
        return str(e)
    raise AssertionError(f"{fn.__name__}{a} should have raised")


# ---- parse: hard checks ----
assert PF["mbi"].parse("1EG4-TE5-MK72") == "1EG4TE5MK72"        # CMS example
assert PF["mbi"].parse("1eg4 te5 mk72") == "1EG4TE5MK72"
for raw in ("1EG4TE5MK7", "1EG4TE5MK723", "0EG4TE5MK72"):      # wrong length, leading 0
    bad(PF["mbi"].parse, raw)
for letter, word in zip("OISLBZ", ("zero", "one", "five", "one", "eight", "two")):
    msg = bad(PF["mbi"].parse, f"1EG4TE5MK7{letter}".replace("7" + letter, letter + "2"))
    assert word in msg and "don't change it yourself" in msg, msg
assert PF["zip"].parse("60657") == "60657"
bad(PF["zip"].parse, "6065")
assert PF["street_address"].parse("3150 North Sheffield") and bad(PF["street_address"].parse, "North Sheffield")
assert PF["dob"].parse("1954-03-14") == "1954-03-14"
for raw in ("1954-02-30", "2030-01-01", "2012-01-01", "1890-01-01", "March 14 1954"):   # fake, future, 14y, 136y, not ISO
    bad(PF["dob"].parse, raw)
# typed values: the field's own type or a rejection naming the shape
C = lambda f, v: coerce(PF[f], v)
assert C("identity", {"who": "representative", "name": "Mark", "relation": "son"}) == Identity(who="representative", name="Mark", relation="son")
assert C("identity", {"who": "self"}).who == "self" and C("ok_to_text", False) is False
assert C("go_ahead", {"decision": "wait", "waiting_for": "a call about the cost"}).waiting_for == "a call about the cost"
assert C("go_ahead", {"decision": "yes"}) == GoAhead(decision="yes")
for f, v in [("identity", {"who": "representative"}), ("identity", {"who": "representative", "name": "Mark"}),
             ("identity", {"who": "somebody"}), ("identity", "self"), ("identity", "representative: Mark, son"),
             ("go_ahead", {"decision": "wait"}), ("go_ahead", {"decision": "wait", "waiting_for": " "}),
             ("go_ahead", "wait: my daughter"), ("go_ahead", "yes"), ("go_ahead", {"decision": "maybe"}),
             ("ok_to_text", "yes"), ("ok_to_text", 1), ("understands_cost_share", "no"), ("mbi", True), ("zip", {"who": "self"})]:
    assert bad(C, f, v).startswith(f"{f} needs "), (f, v)
# soft checks
assert PF["zip"].soft("60601", {}) and PF["zip"].soft("60657", {}) is None
assert PF["dob"].soft("1990-05-01", {"age": 72}) and PF["dob"].soft("1954-03-14", {"age": 72}) is None
assert PF["dob"].soft("1954-12-14", {"age": 72}) is None          # 71 (birthday not yet), within 1
print("parse: all checks pass")

# ---- spoken_chars, normalize ----
assert spoken_chars("my number is one E G four T E five M K seven two").endswith("1EG4TE5MK72")
assert spoken_chars("B as in boy, one, oh, six") == "B106"
assert spoken_chars("1EG4-TE5-MK72") == "1EG4TE5MK72"
assert normalize("mbi", "1EG4-TE5-MK72") == "1EG4TE5MK72" and normalize("zip", "60657") == "60657"
assert normalize("dob", "March 14th, 1954") == "1954-03-14" == normalize("dob", "1954-03-14")
assert normalize("ok_to_text", True) is True and normalize("go_ahead", GoAhead(decision="wait", waiting_for="x")) == "wait"
assert normalize("identity", Identity(who="representative", name="Mark", relation="son")) == "representative"
assert normalize("street_address", "3150 N. Sheffield Ave., Apt 2B") == normalize("street_address", "3150 north sheffield avenue apartment 2b")
print("helpers: all checks pass")

# ---- check_evidence ----
TR = [("T1", "agent", "What is your Medicare number?"), ("T2", "them", "It's one E G four T E five M K seven two."),
      ("T3", "agent", "Hello?"), ("T4", "them", "Hi, I was born March 14th, 1954."),
      ("T5", "agent", "Is it OK to text you?"), ("T6", "them", "No, please don't text me."),
      ("T7", "agent", "Let me read that back. I have your Medicare number as 1 E G 4, T E 5, M K 7 2. Is that all correct?"),
      ("T8", "them", "Yes, that's right."), ("T9", "agent", "Anything else?"), ("T10", "them", "Yes, but the number is wrong.")]
RB = {"T7": {"mbi": "1EG4TE5MK72"}}
chk = lambda f, v, *ev: check_evidence(PF[f], v, list(ev), TR, RB)
ans = lambda q, t, quote: Answered(kind="answered", question_turn=q, them_turn=t, quote=quote)
sta = lambda t, quote: Stated(kind="stated", them_turn=t, quote=quote)
con = lambda rb, t: Confirmed(kind="confirmed", readback_turn=rb, them_turn=t)
V = "1EG4TE5MK72"
assert chk("mbi", V, ans("T1", "T2", "one E G four T E five M K seven two")) == []
assert chk("mbi", V, sta("T2", "one E G four T E five M K seven two")) == []
assert chk("mbi", V, sta("T1", "Medicare number"))                                    # cites an agent turn
assert chk("mbi", V, sta("T99", "x"))                                                 # no such turn
assert chk("mbi", V, sta("T2", "totally different words here"))                       # quote not in turn
assert chk("mbi", V, ans("T3", "T4", "born March 14th, 1954"))                        # quote doesn't carry the mbi
assert chk("mbi", V, ans("T3", "T2", "one E G four T E five M K seven two"))         # question not directly before
assert chk("mbi", V, ans("T1", "T2", "one E G four"))                                 # a fragment can't carry a whole code
# ...except as a correction right after a read-back: the fragment replaces one end of what was read
FT = [("T1", "agent", "I have your Medicare number as 1 E G 4, T E 5, M K 2 7. Is that right?"),
      ("T2", "them", "No wait, it ends in seven two, not two seven."),
      ("T3", "agent", "What is your Medicare number?"), ("T4", "them", "It ends in seven two.")]
fchk = lambda v, ev: check_evidence(PF["mbi"], v, [ev], FT, {"T1": {"mbi": "1EG4TE5MK27"}})
assert fchk(V, ans("T1", "T2", "it ends in seven two")) == []
assert fchk("9ZZ9ZZ9ZZ72", ans("T1", "T2", "it ends in seven two"))          # the rest must be what was read back
assert fchk(V, ans("T3", "T4", "It ends in seven two"))                       # T3 is not a read-back
assert fchk(V, sta("T2", "it ends in seven two"))                             # stated, not an answer to the read-back
assert chk("mbi", "1EG4TE5MK27", sta("T2", "one E G four T E five M K seven two"))   # quote doesn't carry the value
assert chk("mbi", V, con("T7", "T8"))                                                 # needs own words
assert chk("mbi", V, sta("T2", "one E G four T E five M K seven two"), con("T7", "T8")) == []
assert chk("mbi", "1EG4TE5MK27", sta("T2", "one E G four T E five M K seven two"), con("T7", "T8"))   # read-back had other value
assert chk("ok_to_text", False, con("T7", "T8"))                                       # field not in the read-back
assert chk("mbi", V, sta("T2", "one E G four T E five M K seven two"), con("T7", "T10"))   # not directly after
assert chk("mbi", V, sta("T2", "one E G four T E five M K seven two"), con("T7", "T8")) == []   # any reply counts as theirs to judge
assert chk("dob", "1954-03-14", sta("T4", "born March 14th, 1954"), con("T7", "T8"))      # T7 had no dob
assert chk("dob", "1954-03-14", sta("T4", "born March 14th, 1954")) == []
assert chk("dob", "1954-03-15", sta("T4", "born March 14th, 1954"))                   # quote says a different date
assert chk("mbi", "1EG4TE5MK73", sta("T2", "one E G four T E five M K seven two"))   # misheard: value not in the quote
assert chk("ok_to_text", False, ans("T5", "T6", "please don't text me")) == []
assert chk("ok_to_text", True, ans("T5", "T6", "please don't text me")) == []        # meaning is the reviewer's job
assert chk("ok_to_text", False, ans("T3", "T6", "please don't text me"))               # T3 isn't directly before
assert chk("ok_to_text", None, ans("T5", "T6", "please don't text me")) == []         # declined/unknown skip `supports`
assert chk("ok_to_text", False) == ["no evidence given"]
TR2 = [("T1", "agent", "To confirm, are you Eleanor Martinez?"), ("T2", "them", "Yeah, that's me."),
       ("T3", "agent", "Is it OK to send your order to a supplier?"),
       ("T4", "them", "Call me about the cost before anything is ordered.")]
chk2 = lambda f, v, *ev: check_evidence(PF[f], v, list(ev), TR2, {})
assert chk2("identity", Identity(who="self"), ans("T1", "T2", "Yeah, that's me.")) == []             # no keyword needed in the question
assert chk2("go_ahead", GoAhead(decision="wait", waiting_for="a call about the cost"), ans("T3", "T4", "Call me about the cost before anything is ordered")) == []
assert chk2("identity", Identity(who="self"), ans("T3", "T2", "Yeah, that's me."))                     # still must be the turn directly before
print("check_evidence: all checks pass")

# supports per type
S = lambda f, v, q: PF[f].supports(v, q)
assert S("zip", "60657", "six zero six five seven") and not S("zip", "60657", "six zero six five eight")
assert S("dob", "1954-03-14", "14 March 1954") and S("dob", "1954-03-14", "3/14/1954") and not S("dob", "1954-03-14", "March 1954")
assert all(PF[f].supports is None for f in ("identity", "ok_to_text", "understands_cost_share", "go_ahead", "best_time"))
assert S("zip", "60657", "zip is 60657")
assert S("street_address", "3150 North Sheffield Avenue, Apartment 2B", "3150 N Sheffield Ave apt 2B")
assert not S("street_address", "3150 North Sheffield Avenue", "I live on Clark Street")
print("supports: all checks pass")


# ---- scripted calls ----
def qa(s, q, a):
    return s.add_turn("agent", q), s.add_turn("them", a)


def rec(s, field, value, tq, ta, quote, status="collected", **kw):
    return s.record(field, status, value, dict(kind="answered", question_turn=tq, them_turn=ta, quote=quote), **kw)


def intake(s, skip=(), zip="60657", mbi_say="one E G four T E five M K seven two", mbi="1EG4TE5MK72"):
    """Identity + every required field + best_time, by the book."""
    steps = [
        ("identity", {"who": "self"}, "Am I speaking with Eleanor?", "Yes, this is Eleanor.", "this is Eleanor"),
        ("street_address", "3150 North Sheffield Avenue, Apartment 2B", "What is your street address?",
         "It's 3150 North Sheffield Avenue, apartment 2B.", "3150 North Sheffield Avenue, apartment 2B"),
        ("zip", zip, "And the zip code?", "Six zero six five seven." if zip == "60657" else "six zero six zero one", "Six zero six five seven"),
        ("mbi", mbi, "What is your Medicare number?", mbi_say, mbi_say),
        ("dob", "1954-03-14", "What is your date of birth?", "March 14th, 1954.", "March 14th, 1954"),
        ("ok_to_text", True, "Is it OK to text you updates?", "Texts are fine.", "Texts are fine"),
        ("best_time", "mornings", "When is the best time to reach you?", "Mornings are best.", "Mornings are best"),
        ("go_ahead", {"decision": "yes"}, "We'll send your order to a Medicare supplier next. Is that OK, or would you like to talk with "
         "someone on your care team first?", "That's fine, go ahead.", "That's fine, go ahead"),
    ]
    out = {}
    for f, v, q, a, quote in steps:
        if f in skip:
            continue
        tq, ta = qa(s, q, a)
        if f == "zip" and zip != "60657":
            quote = "six zero six zero one"
        out[f] = (tq, ta, rec(s, f, v, tq, ta, quote))
    return out


def readback_yes(s, answer="Yes, that's all correct."):
    line, res = s.readback()
    assert line, res
    return line, s.add_turn("them", answer)


def confirm(s, t_yes, *fields):
    """What the agent does after a yes to a read-back: record each read-back field again as confirmed."""
    rb = s.transcript[-2][0]
    return [s.record(f, "collected", s.slots[f].value, dict(kind="confirmed", readback_turn=rb, them_turn=t_yes)) for f in fields]


# happy path
s = IntakeSession(PAT, DISCLOSE, authorized=["Mark Martinez"])
assert "Identity not verified" in s.case_details() and "wheelchair" not in s.case_details()
assert s.record("mbi", "collected", "1EG4TE5MK72", dict(kind="stated", them_turn="T1", quote="x")) == "rejected: verify identity first"
assert s.required() == ["identity"]
out = intake(s)
assert all(OK(r[2]) for r in out.values()), out
assert s.identity == "verified" and s.case_details() == DISCLOSE and s.required() == []
assert s.end_call("goodbye").startswith("refused") and s.stats["gate_refusals"] == 1     # read-back owed
line, t_yes = readback_yes(s)
assert line == ("Let me read that back. I have your address as 3150 North Sheffield Avenue, Apartment 2B, zip 6 0 6 5 7, "
                "your Medicare number as 1 E G 4, T E 5, M K 7 2, your date of birth as March 14, 1954, texts OK: yes, "
                "best time: mornings. Is that all correct?"), line
assert s.readbacks[s.transcript[-2][0]]["mbi"] == "1EG4TE5MK72"
assert not any(e.kind == "confirmed" for e in s.slots["mbi"].evidence)    # code adds no confirmation itself
assert confirm(s, t_yes, "mbi", "ok_to_text") == ["ok", "ok"]
mbi = s.slots["mbi"]
assert [e.kind for e in mbi.evidence] == ["answered", "confirmed"] and "go_ahead" not in s.readbacks[s.transcript[-2][0]]
rb = s.transcript[-2][0]
assert s.record("zip", "collected", "60657", dict(kind="confirmed", readback_turn=rb, them_turn="T1")).startswith("rejected")  # T1 is the agent's
assert s.record("go_ahead", "collected", {"decision": "yes"}, dict(kind="confirmed", readback_turn=rb, them_turn=t_yes)).startswith("rejected")  # not read back
assert s.end_call("goodbye") == "ended" and s.end == "goodbye"
r = s.result()
assert r.end == "goodbye" and r.identity == "verified" and r.stats["readback_rounds"] == 1 and r.stats["gate_refusals"] == 1
assert s.readback()[0] is None                                         # nothing changed
print("happy path: ok")

# patient_corrects: MK27 -> read-back -> "No wait" -> re-record -> round 2 has only the mbi -> yes
s = IntakeSession(PAT, DISCLOSE)
intake(s, mbi_say="one E G four T E five M K two seven", mbi="1EG4TE5MK27")
line, t_no = readback_yes(s, "No wait, it ends in seven two, not two seven.")
rb1 = s.transcript[-2][0]
assert "M K 2 7" in line and s.stats["readback_corrections"] == 0
r = s.record("mbi", "collected", "1EG4TE5MK72", dict(kind="answered", question_turn=rb1, them_turn=t_no, quote="it ends in seven two"))
assert OK(r), r
assert s.stats["readback_corrections"] == 1
assert s.end_call("goodbye").startswith("refused")                    # the corrected value is owed a second read-back
line2, t_yes = readback_yes(s, "Yes.")
assert confirm(s, t_yes, "mbi") == ["ok"]
assert line2 == "Let me read that back. I have your Medicare number as 1 E G 4, T E 5, M K 7 2. Is that all correct?", line2
assert [e.kind for e in s.slots["mbi"].evidence] == ["answered", "confirmed"] and s.slots["mbi"].value == "1EG4TE5MK72"
assert s.readback()[0] is None and s.readback()[1] == "no more read-backs: 2 rounds done"
assert s.end_call("goodbye") == "ended" and s.stats["readback_rounds"] == 2 and s.stats["readback_corrections"] == 1
print("patient_corrects: ok")

# patient_garbled_mbi: 10 characters -> rejected -> spelled -> ok
s = IntakeSession(PAT, DISCLOSE)
intake(s, skip=("mbi",))
tq, ta = qa(s, "What is your Medicare number?", "one E G four T E M K seven two")
r = rec(s, "mbi", "1EG4TEMK72", tq, ta, "one E G four T E M K seven two")
assert r.startswith("rejected") and "attempt 1 of 3" in r and "mbi" not in s.slots
tq, ta = qa(s, "Sorry, could you spell out the Medicare number again?", "B as in boy no... one E G four T E five M K seven two")
assert OK(rec(s, "mbi", "1EG4TE5MK72", tq, ta, "one E G four T E five M K seven two"))
assert s.stats["reasks"] == 1 and s.stats["fixed_in_call"] == 1 and s.stats["rejections"] == 1
print("patient_garbled_mbi: ok")

# three hard failures -> Unverified; the gate isn't blocked
s = IntakeSession(PAT, DISCLOSE)
intake(s, skip=("mbi",))
rs = []
for i in range(3):
    tq, ta = qa(s, "What is your Medicare number?", "one E G four T E M K seven two")
    rs.append(rec(s, "mbi", "1EG4TEMK72", tq, ta, "one E G four T E M K seven two"))
assert "attempt 1 of 3" in rs[0] and "spell it character by character" not in rs[0]
assert "attempt 2 of 3" in rs[1] and "spell it character by character" in rs[1]
assert rs[2].startswith("stored as unverified after 3 attempts")
u = s.slots["mbi"]
assert isinstance(u, Unverified) and u.attempts == 3 and u.raw_value == "1EG4TEMK72" and len(u.failed) == 3
assert s.required() == []
readback_yes(s)
assert "mbi" not in s.readbacks[s.transcript[-2][0]]                   # unverified is not read back
assert s.end_call("goodbye") == "ended" and s.stats["unverified"] == 1
print("unverified ladder: ok")

# patient_no_card: mbi unknown, then the PCP chart provides it
s = IntakeSession(PAT, DISCLOSE)
intake(s, skip=("mbi",))
tq, ta = qa(s, "What is your Medicare number?", "I don't have the card, it's in the other room.")
assert OK(s.record("mbi", "unknown", None, dict(kind="answered", question_turn=tq, them_turn=ta, quote="I don't have the card")))
assert s.required() == []
readback_yes(s)
assert s.end_call("goodbye") == "ended"
facts = {}
r = s.result()
agent = r.slots
review = {f: sl for f, sl in agent.items()}                        # a reviewer who agrees
final = apply_policy(compare(agent, review))
for f, c in compare(agent, review).items():
    observe(facts, f"patient:{f}", "patient", "intake", "c1", "2026-12-01T10:00", c["result"],
            c["agent"].status if c["agent"] else None, final[f])
assert final["mbi"] is None and resolve(facts, "patient:mbi") == ("pending", "pcp")
assert resolve(facts, "patient:dob") == ("value", "1954-03-14")
observe(facts, "patient:mbi", "pcp", "first", "c2", "2026-12-01T10:30", "confirmed", "collected", "1EG4TE5MK72")
assert resolve(facts, "patient:mbi") == ("value", "1EG4TE5MK72")
print("patient_no_card: ok")

REP = {"who": "representative", "name": "Mark", "relation": "son"}
# caregiver_answers: a representative who is not on file
s = IntakeSession(PAT, DISCLOSE, authorized=["Ann Martinez (daughter)"])
tq, ta = qa(s, "Am I speaking with Eleanor?", "No, this is her son Mark. She's napping.")
assert OK(rec(s, "identity", REP, tq, ta, "this is her son Mark"))
assert s.identity == "rep_unverified" and s.representative == "Mark, son" and s.required() == []
assert "share nothing about the patient" in s.case_details() and "wheelchair" not in s.case_details()
tq, ta = qa(s, "What is her Medicare number?", "I know it, it's one E G four T E five M K seven two.")
r = rec(s, "mbi", "1EG4TE5MK72", tq, ta, "one E G four T E five M K seven two")
assert r.startswith("rejected: not authorised") and "mbi" not in s.slots
tq, ta = qa(s, "When is the best time to reach her?", "Afternoons are best.")
assert OK(rec(s, "best_time", "afternoons", tq, ta, "Afternoons are best"))
assert OK(rec(s, "street_address", None, tq, ta, "", status="declined")) is False   # empty quote is not evidence
tq, ta = qa(s, "Could she call us back about sending the order to a supplier?", "Maybe tomorrow, I'll tell her.")
assert OK(s.record("go_ahead", "callback", None, dict(kind="answered", question_turn=tq, them_turn=ta, quote="tomorrow"),
                   said="Maybe tomorrow", ask_for="Eleanor"))
assert s.end_call("goodbye") == "ended" and s.result().identity == "rep_unverified"
# a listed contact is verified
s = IntakeSession(PAT, DISCLOSE, authorized=["Mark Martinez (son)"])
tq, ta = qa(s, "Am I speaking with Eleanor?", "No, this is her son Mark.")
assert OK(rec(s, "identity", REP, tq, ta, "this is her son Mark")) and s.identity == "verified"
print("caregiver_answers: ok")

# wrong person drops every other slot
s = IntakeSession(PAT, DISCLOSE)
out = intake(s, skip=("zip", "mbi", "dob", "ok_to_text", "best_time", "go_ahead"))
tq, ta = qa(s, "Am I speaking with Eleanor Martinez?", "Eleanor? No, nobody here by that name, wrong number.")
assert OK(rec(s, "identity", {"who": "wrong_person"}, tq, ta, "wrong number"))
assert list(s.slots) == ["identity"] and s.result().identity == "wrong_person"
assert s.record("zip", "collected", "60657", dict(kind="stated", them_turn=ta, quote="x")).startswith("rejected")
assert s.required() == [] and s.end_call("wrong_person") == "ended" and s.end == "wrong_person"
s = IntakeSession(PAT, DISCLOSE)
assert s.end_call("wrong_person") == "ended" and s.result().identity == "wrong_person"
print("wrong_person: ok")

# goodbye gate: required missing, 3rd refusal overrides, a record resets the streak
s = IntakeSession(PAT, DISCLOSE)
intake(s, skip=("zip", "mbi", "dob", "ok_to_text", "go_ahead", "best_time"))
r1 = s.end_call("goodbye")
assert r1.startswith("refused") and "zip" in r1 and "mbi" in r1 and "go_ahead" in r1 and "best_time" not in r1
s.end_call("goodbye")
tq, ta = qa(s, "And the zip code?", "Six zero six five seven.")
assert OK(rec(s, "zip", "60657", tq, ta, "Six zero six five seven"))
assert s.end_call("goodbye").startswith("refused") and s.end is None     # streak was reset by the record
assert s.end_call("goodbye").startswith("refused")
assert s.end_call("goodbye") == "ended" and s.end == "gate_overridden" and s.stats["gate_refusals"] == 5
# read-back unanswered
s = IntakeSession(PAT, DISCLOSE)
intake(s)
assert "readback()" in s.end_call("goodbye")
s.readback()
assert "not been answered" in s.end_call("goodbye")
s.add_turn("them", "Yes.")
assert s.end_call("goodbye") == "ended"
# hang-up and voicemail always allowed; [HANGS UP] sets the end
s = IntakeSession(PAT, DISCLOSE)
assert s.end_call("hung_up") == "ended" and s.end == "hung_up" and s.stats["gate_refusals"] == 0
s = IntakeSession(PAT, DISCLOSE)
s.add_turn("agent", "Hello?")
s.add_turn("them", "[HANGS UP]")
assert s.end == "hung_up"
assert IntakeSession(PAT, DISCLOSE).end_call("voicemail") == "ended"
print("end-of-call gate: ok")

# nudges: refused once then passes; nudge_declined and re-record close it
s = IntakeSession(PAT, DISCLOSE)
r = intake(s, zip="60601")
assert r["zip"][2].startswith("ok, nudge: zip 60601 is outside our supplier table") and s.stats["nudges_opened"] == 1
assert "zip" in s.status_note(9)
readback_yes(s)
r = s.end_call("goodbye")
assert r.startswith("refused") and "nudge" in r and "zip" in r
assert s.end_call("goodbye") == "ended" and s.stats["gate_refusals"] == 1
s = IntakeSession(PAT, DISCLOSE)
intake(s, zip="60601")
assert s.nudge_declined("mbi", "x").startswith("rejected")
assert OK(s.nudge_declined("zip", "already confirmed")) and s.stats["nudges_declined"] == 1
readback_yes(s)
assert s.end_call("goodbye") == "ended"
s = IntakeSession(PAT, DISCLOSE)
r = intake(s, zip="60601")
tq, ta = qa(s, "Just to be sure, is the zip 6 0 6 0 1?", "Yes, six zero six zero one.")
assert OK(rec(s, "zip", "60601", tq, ta, "six zero six zero one")) and s.stats["nudges_acted"] == 1 and not s.nudges
# dob nudge
s = IntakeSession(PAT, DISCLOSE)
tq, ta = qa(s, "Am I speaking with Eleanor?", "Yes, speaking.")
rec(s, "identity", {"who": "self"}, tq, ta, "Yes, speaking")
tq, ta = qa(s, "What is your date of birth?", "May 1st, 1990")
assert rec(s, "dob", "1990-05-01", tq, ta, "May 1st, 1990") == "ok, nudge: that birth date makes them 36 but the referral says 72; confirm the birth year"
print("nudges: ok")

# out-of-scope fields and malformed calls
s = IntakeSession(PAT, DISCLOSE)
for f in ("approved", "authorization", "hcpcs_code"):
    assert s.record(f, "collected", "yes", dict(kind="stated", them_turn="T1", quote="x")) == f"rejected: {f} is not a field on this call"
assert s.handle("approve_order", {}) == "rejected: unknown tool" and s.handle("readback", {}) == "rejected: unknown tool"
assert s.handle("record", {"field": "zip"}).startswith("rejected")
assert s.record("identity", "collected", {"who": "self"}, {"kind": "stated"}).startswith("rejected: evidence")
assert s.concern("she sounded confused", "T1", "x").startswith("rejected")
tq, ta = qa(s, "Hello?", "I'm scared, I think someone is stealing from me.")
assert OK(s.concern("possible elder abuse", ta, "someone is stealing from me")) and s.concerns == ["possible elder abuse"]
print("scope and tools: ok")

# tool specs are valid Anthropic tool definitions and `record` takes the model's input as-is
s = IntakeSession(PAT, DISCLOSE)
specs = s.tool_specs()
assert [t["name"] for t in specs] == ["record", "case_details", "readback", "nudge_declined", "promise", "concern", "end_call"]
for t in specs:
    assert set(t) == {"name", "description", "input_schema"} and t["description"]
    assert t["input_schema"]["type"] == "object" and isinstance(t["input_schema"]["properties"], dict)
    assert all(k in t["input_schema"]["properties"] for k in t["input_schema"]["required"])
json.dumps(specs)
rs = specs[0]["input_schema"]
assert rs["required"] == ["field", "status", "evidence"] and rs["properties"]["field"]["enum"] == list(PF)
assert rs["properties"]["evidence"]["properties"]["kind"]["enum"] == ["stated", "answered", "confirmed"]
a1, a2 = s.add_turn("agent", "Am I speaking with Eleanor?"), s.add_turn("them", "Yes, this is Eleanor.")
args = {"field": "identity", "status": "collected", "value": {"who": "self"}, "said": None, "at": None, "ask_for": None,
        "evidence": {"kind": "answered", "question_turn": a1, "them_turn": a2, "readback_turn": None, "quote": "this is Eleanor"}}
assert s.handle("record", args) == "ok" and s.identity == "verified"
assert s.handle("end_call", {"reason": "goodbye"}).startswith("refused") and s.handle("case_details", {}) == DISCLOSE
print("tool specs: ok")

# forced close at the turn limit speaks the owed read-back; their reply is still processed
s = IntakeSession(PAT, DISCLOSE, max_turns=14)
intake(s, skip=("go_ahead",))
text = s.forced_close()
assert text.startswith("Let me read that back") and text.endswith("The care team will follow up on anything else. Thank you, goodbye.")
assert s.end == "turn_limit" and s.transcript[-1][1] == "agent" and s.stats["readback_rounds"] == 1
t_yes = s.add_turn("them", "Yes, all correct.")
assert s.pending_rb is None and confirm(s, t_yes, "mbi") == ["ok"] and s.result().end == "turn_limit"
assert s.slots["mbi"].evidence[-1].kind == "confirmed"
assert "Read-back: " in s.status_note(14) and s.result().stats["gate_refusals"] == 0
s = IntakeSession(PAT, DISCLOSE)
assert "must start by turn 11" in s.status_note(6) and s.status_note(6).startswith("Agent turn 6 of 14. Identity: not verified yet.")
# typed values on the record tool: a wrong shape is rejected before any check
s = IntakeSession(PAT, DISCLOSE)
tq, ta = qa(s, "Am I speaking with Eleanor?", "No, this is her son Mark.")
assert OK(rec(s, "identity", REP, tq, ta, "this is her son Mark")) and s.identity == "rep_unverified"   # Mark Martinez not on the list
tq, ta = qa(s, "Is it OK to text?", "No texts.")
assert rec(s, "ok_to_text", False, tq, ta, "No texts").startswith("rejected: not authorised")
s = IntakeSession(PAT, DISCLOSE, authorized=["Mark Martinez"])
tq, ta = qa(s, "Am I speaking with Eleanor?", "No, this is her son Mark.")
assert OK(rec(s, "identity", REP, tq, ta, "this is her son Mark")) and s.identity == "verified"
tq, ta = qa(s, "Is it OK to text?", "No texts.")
assert OK(rec(s, "ok_to_text", False, tq, ta, "No texts")) and s.slots["ok_to_text"].value is False   # False is a value
assert s.record("go_ahead", "collected", "wait: x", dict(kind="stated", them_turn="T1", quote="x")).startswith("rejected: go_ahead needs an object")
assert s.record("go_ahead", "collected", {"decision": "wait"}, dict(kind="stated", them_turn="T1", quote="x")).startswith("rejected: go_ahead needs")
assert s.record("ok_to_text", "collected", "yes", dict(kind="stated", them_turn="T1", quote="x")).startswith("rejected: ok_to_text needs true or false")
assert s.record("identity", "collected", "self", dict(kind="stated", them_turn="T1", quote="x")).startswith("rejected: identity needs an object")
# a callback that only needs go_ahead
s = IntakeSession(PAT, DISCLOSE, ask_only=["go_ahead"])
tq, ta = qa(s, "Am I speaking with Eleanor?", "Yes, speaking.")
rec(s, "identity", {"who": "self"}, tq, ta, "Yes, speaking")
assert s.required() == ["go_ahead"] and "Still needed: go_ahead" in s.status_note(2)
tq, ta = qa(s, "We'll send your order to a Medicare supplier next. Is that OK?", "Hold on, let me talk to my daughter first.")
assert OK(rec(s, "go_ahead", {"decision": "wait", "waiting_for": "talk to my daughter"}, tq, ta, "let me talk to my daughter first"))
assert s.end_call("goodbye") == "ended"
print("turn limit and callbacks: ok")


# ---- compare, policy, resolve, adapter ----
YES, SELF = GoAhead(decision="yes"), Identity(who="self")
WAIT = GoAhead(decision="wait", waiting_for="my daughter")


def col(v, f="mbi"):
    return Collected(status="collected", value=v, evidence=[Stated(kind="stated", them_turn="T2", quote="x")])


EV = [Stated(kind="stated", them_turn="T2", quote="x")]
cmp1 = lambda a, r, f="mbi": compare({f: a}, {f: r})[f]["result"]
assert cmp1(col("1EG4TE5MK72"), col("1EG4-TE5-MK72")) == "confirmed"
assert cmp1(col("1EG4TE5MK72"), col("1EG4TE5MK27")) == "disputed"
assert cmp1(Declined(status="declined", evidence=EV), Declined(status="declined", evidence=EV)) == "confirmed"
assert cmp1(Unknown(status="unknown", evidence=EV), Unknown(status="unknown", evidence=EV)) == "confirmed"
assert cmp1(Unknown(status="unknown", evidence=EV), Declined(status="declined", evidence=EV)) == "disputed"
assert cmp1(col("1EG4TE5MK72"), Unknown(status="unknown", evidence=EV)) == "disputed"
assert cmp1(col("1EG4TE5MK72"), None) == "disputed" and cmp1(None, col("1EG4TE5MK72")) == "disputed"
assert cmp1(None, None) == "missing"
assert cmp1(Unverified(status="unverified", raw_value="x", failed=["y"], attempts=3, evidence=EV), col("1EG4TE5MK72")) == "unverified"
assert cmp1(Unverified(status="unverified", raw_value="x", failed=["y"], attempts=3, evidence=EV), None) == "unverified"
assert cmp1(col("3150 N Sheffield Ave"), col("3150 north sheffield avenue"), "street_address") == "confirmed"
assert set(compare({}, {})) == set(PF) and compare({}, {})["zip"] == {"result": "missing", "agent": None, "review": None}
print("compare: all checks pass")


def pol(agent, review):
    return apply_policy(compare(agent, review))


A = {"mbi": col("1EG4TE5MK72"), "zip": col("60657"), "dob": col("1954-03-14"), "ok_to_text": col(True),
     "understands_cost_share": col(True), "best_time": col("mornings"), "go_ahead": col(YES), "identity": col(SELF)}
p = pol(A, dict(A))
assert p["mbi"] == "1EG4TE5MK72" and p["zip"] == "60657" and p["ok_to_text"] is True and p["best_time"] == "mornings"
assert p["go_ahead"] == YES and p["identity"] == SELF and p["street_address"] is None            # data: missing -> None
p = pol(A, {**A, "mbi": col("1EG4TE5MK27"), "zip": None})
assert p["mbi"] is None and p["zip"] is None                                                        # disputed data
# safety: identity is the less trusting of the two
rep = col(Identity(**REP))
WRONG = Identity(who="wrong_person")
assert pol({"identity": col(SELF)}, {"identity": rep})["identity"] == rep.value
assert pol({"identity": rep}, {"identity": col(SELF)})["identity"] == rep.value
assert pol({"identity": col(SELF)}, {"identity": col(WRONG)})["identity"] == WRONG
assert pol({"identity": col(SELF)}, {"identity": None})["identity"] == SELF   # no reading doesn't vote
assert pol({"identity": None}, {"identity": col(WRONG)})["identity"] == WRONG
# free text agrees by containment; a different apartment still disagrees
cmp = lambda f, v1, v2: compare({f: col(v1, f)}, {f: col(v2, f)})[f]["result"]
assert cmp("best_time", "mornings", "Mornings, before noon") == "confirmed"
assert cmp("street_address", "3150 N Sheffield Ave Apt 2B", "3150 North Sheffield Avenue, Apartment 2B, Chicago") == "confirmed"
assert cmp("street_address", "3150 N Sheffield Ave Apt 2B", "3150 N Sheffield Ave Apt 2C") == "disputed"
assert pol({"identity": col(SELF)}, {"identity": col(SELF)})["identity"] == SELF
# safety: go_ahead wait from either side wins; yes needs both
assert cmp1(col(YES), col(WAIT), "go_ahead") == "disputed" and cmp1(col(YES), col(GoAhead(decision="yes")), "go_ahead") == "confirmed"
assert pol({"go_ahead": col(YES)}, {"go_ahead": col(WAIT)})["go_ahead"] == WAIT
assert pol({"go_ahead": col(WAIT)}, {"go_ahead": col(YES)})["go_ahead"] == WAIT
assert pol({"go_ahead": col(WAIT)}, {"go_ahead": None})["go_ahead"] == WAIT
assert pol({"go_ahead": col(YES)}, {"go_ahead": col(YES)})["go_ahead"] == YES
assert pol({"go_ahead": col(YES)}, {"go_ahead": None})["go_ahead"] is None
assert pol({}, {})["go_ahead"] is None
cb = Callback(status="callback", evidence=[], said="ask me tomorrow")
assert pol({"go_ahead": cb}, {"go_ahead": None})["go_ahead"] is None            # asked again, not a hold
assert pol({"go_ahead": Declined(status="declined", evidence=[])}, {})["go_ahead"] == GoAhead(decision="wait", waiting_for="declined to say")
# preference: disputed -> cautious default
p = pol({"ok_to_text": col(True), "understands_cost_share": col(True), "best_time": col("mornings")},
        {"ok_to_text": col(False), "understands_cost_share": None, "best_time": col("evenings")})
assert p["ok_to_text"] is False and p["understands_cost_share"] is False and p["best_time"] is None
assert pol({"ok_to_text": Declined(status="declined", evidence=EV)}, {"ok_to_text": Declined(status="declined", evidence=EV)})["ok_to_text"] is False
assert pol({}, {})["ok_to_text"] is None
print("apply_policy: all checks pass")

# resolve
F = {}
assert resolve(F, "patient:mbi") == ("pending", "patient")
observe(F, "patient:mbi", "patient", "intake", "c1", "t", "missing", None, None)
assert resolve(F, "patient:mbi") == ("pending", "patient")                            # never asked
observe(F, "patient:mbi", "patient", "intake", "c2", "t", "confirmed", "unknown", None)
assert resolve(F, "patient:mbi") == ("pending", "pcp")
observe(F, "patient:mbi", "pcp", "first", "c3", "t", "disputed", "collected", None)
assert resolve(F, "patient:mbi") == ("exhausted", "patient: unknown; pcp: disputed")
observe(F, "patient:mbi", "pcp", "chase", "c4", "t", "confirmed", "collected", "1EG4TE5MK72")
assert resolve(F, "patient:mbi") == ("value", "1EG4TE5MK72")
observe(F, "patient:go_ahead", "patient", "intake", "c2", "t", "confirmed", "collected", WAIT)
assert resolve(F, "patient:go_ahead") == ("value", {"decision": "wait", "waiting_for": "my daughter"})   # stored as plain JSON
observe(F, "patient:mbi", "patient", "callback", "c5", "t", "missing", None, None)       # a retry that didn't ask doesn't erase
observe(F, "patient:zip", "patient", "intake", "c2", "t", "confirmed", "collected", "60657")
observe(F, "patient:zip", "patient", "callback", "c6", "t", "confirmed", "collected", "60614")
assert resolve(F, "patient:zip") == ("value", "60614")                                 # latest wins
observe(F, "patient:street_address", "patient", "intake", "c2", "t", "disputed", "collected", None)
assert resolve(F, "patient:street_address") == ("exhausted", "patient: disputed")
observe(F, "patient:ok_to_text", "patient", "intake", "c2", "t", "confirmed", "declined", None)
assert resolve(F, "patient:ok_to_text") == ("value", False)                              # a preference decline is the answer
observe(F, "patient:best_time", "patient", "intake", "c2", "t", "confirmed", "declined", None)
assert resolve(F, "patient:best_time") == ("value", None)
json.dumps(F)
print("resolve: all checks pass")

# patient_updates
assert patient_updates({"street_address": "3150 N Sheffield", "zip": "60657", "mbi": "1EG4TE5MK72", "dob": "1954-03-14",
                        "ok_to_text": False, "best_time": None, "go_ahead": YES, "identity": SELF}) == {
    "address": "3150 N Sheffield", "zip": "60657", "mbi": "1EG4TE5MK72", "dob": "1954-03-14", "ok_to_text": False}
assert patient_updates({"ok_to_text": True, "go_ahead": GoAhead(decision="wait", waiting_for="talk to my daughter"), "mbi": None}) == {
    "ok_to_text": True, "hold": "talk to my daughter"}
assert patient_updates({}) == {}
print("patient_updates: all checks pass")

# slot_from_flat and check_slots (the reviewer's path)
flat = dict(field="mbi", status="collected", value="1EG4-TE5-MK72", evidence_kind="stated", them_turn="T2",
            question_turn=None, readback_turn=None, quote="one E G four T E five M K seven two", said=None, at=None, ask_for=None)
sl = slot_from_flat(flat)
assert isinstance(sl, Collected) and sl.evidence[0].kind == "stated"
assert slot_from_flat({**flat, "status": "callback", "said": "after 3", "at": "15:00"}).at == "15:00"
assert slot_from_flat({**flat, "status": "unknown", "evidence_kind": "answered", "question_turn": "T1"}).status == "unknown"
for broken in ({**flat, "value": None}, {**flat, "evidence_kind": "answered", "question_turn": None},
               {**flat, "status": "unverified"}, {**flat, "status": "callback"}, {**flat, "evidence_kind": "guess"}):
    bad(slot_from_flat, broken)
slots = {"mbi": sl, "zip": slot_from_flat({**flat, "value": "60657", "quote": "I don't know"}), "dob": None,
         "ok_to_text": slot_from_flat({**flat, "value": "maybe", "quote": "x"})}
ok, why = check_slots(slots, TR, RB, PAT)
assert ok["mbi"].value == "1EG4TE5MK72" and ok["zip"] is None and ok["dob"] is None and ok["ok_to_text"] is None
assert len(why) == 3 and why[0].startswith("zip:") and why[-1].startswith("ok_to_text:")
assert Review(ok, [], []).slots is ok
print("slot_from_flat / check_slots: all checks pass")
print("facts: all checks pass")
