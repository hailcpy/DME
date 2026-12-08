# /// script
# requires-python = ">=3.11"
# dependencies = ["anthropic[bedrock]>=2.14"]
# ///
"""The case engine: a deterministic event loop on a simulated clock.

Every step is an event on a queue. Handlers make calls (via llm.py), turn the
results into typed facts, apply rules.py, and schedule what comes next,
including the follow-up for every commitment someone makes. Silence is just
a deadline that fires. The run ends when the item is delivered or when
a rule says a human is needed.

    uv run run.py                         # default scenario
    uv run run.py --scenario pcp_refuses  # ends in an escalation
    uv run run.py --scenario patient_corrects --repeat 5   # pass^5 and the pass rate
"""
import argparse
import heapq
import itertools
import json
import os
from collections import Counter
from datetime import datetime, timedelta

import facts
import llm
import rules
from rules import DeliveryReply, SignedOrder
from world import World

START = datetime(2026, 11, 30, 9, 0)  # a Monday morning

# The case as the brief hands it over. The engine reads everything about the patient, the item
# and the PCP from here, so another case is another dict. world.py is the mocked world seeded
# for this one (its personas and fax are written for Eleanor's wheelchair).
REFERRAL = {
    "patient": {"name": "Eleanor Martinez", "age": 72, "phone": "(773) 555-0142",
                "coverage": "Original Medicare Part B, no supplemental plan",
                "authorized_contacts": []},   # people who may act for her, e.g. "Mark Martinez (son)"
    "item": "K0001",   # a rules.CATALOG code
    "pcp": {"name": "Dr. Sarah Chen", "practice": "Sunrise Family Medicine", "phone": "(312) 555-0198"},
    # MOCK intake notes: the brief says intake is handled and documented but gives no card for it.
    # Consistent with world.PATIENT_PERSONA.
    "situation": "Limited mobility since a fall; can walk only a few steps. Dr. Chen recommended a standard "
                 "manual wheelchair at the visit.",
    "status": "PCP visit completed 3 days ago, verbal order noted in chart, written order not yet submitted",
    # who the agent calls for, so it can answer "who do I call back / where do I fax?".
    # MOCK values (555 numbers). It reaches the humans on the care team: inbound calls aren't built.
    "care_team": {"name": "the patient's care coordination team", "phone": "(312) 555-0140",
                  "fax": "(312) 555-0141"},
}


def _show(s):
    """A slot as the log shows it: its status, or its value when collected."""
    return ("none" if s is None else s.status if s.status != "collected" else
            s.value.model_dump(exclude_none=True) if hasattr(s.value, "model_dump") else s.value)


def biz(t):
    """Roll a time forward into business hours (Mon-Fri, 9-17)."""
    while t.weekday() >= 5 or t.hour >= 17:
        t = (t + timedelta(days=1)).replace(hour=9, minute=0)
    return t.replace(hour=9, minute=0) if t.hour < 9 else t


def bdays(t, n):
    """n business days from t (negative goes back), at 10:00."""
    step = 1 if n >= 0 else -1
    while n:
        t += timedelta(days=step)
        n -= step * (t.weekday() < 5)
    return t.replace(hour=10, minute=0)


class Escalate(Exception):
    """code: a stable name for why (the report and tests check it); msg: the detail for a person."""
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


class Engine:
    def __init__(self, world, referral=REFERRAL, quiet=False):
        self.world, self.quiet = world, quiet
        self.item = referral["item"]
        ct = referral["care_team"]
        self.care_team = (f"Callback for the care team (give it if asked who to call back or where to "
                          f"send things): {ct['name']}, phone {ct['phone']}, fax {ct['fax']}.")
        self.item_name = rules.CATALOG[self.item]
        self.what = f"{self.item_name} (HCPCS {self.item})"   # how calls and texts name it
        self.now, self.q, self.seq = START, [], itertools.count()
        self.sourcing_pending = False
        self.stats = Counter()           # for the run report
        self.intake = Counter()          # the patient call's own numbers: re-asks, read-backs, agreement
        self.pcp_stats = Counter()       # the same for the PCP calls
        self.supplier_stats = Counter()  # and for the qualify and hand-off calls
        self.authorized = referral["patient"].get("authorized_contacts", [])
        self.intake_attempt = 0
        self.radius = rules.MAX_MILES    # widened to everyone if nobody inside can serve the patient
        self.allow_slow = False          # slow suppliers only once nobody faster exists
        self.suppliers = {s["supplier_name"]: s for s in rules.load_suppliers()}
        self.case = {
            # phone comes with the referral: it's how we reach the patient
            "patient": {**referral["patient"], "zip": None, "mbi": None, "dob": None,
                        "best_time": None, "address": None, "ok_to_text": None, "go_ahead": None},
            "equipment": {"description": self.item_name, "hcpcs": self.item},
            "pcp": {**referral["pcp"], "contact": None, "fax": None},
            "status": referral["status"],
            "situation": referral["situation"],
            "order": {"status": "not_requested", "pcp_calls": 0, "corrections": 0,
                      "fields": None, "problems": [], "ask_chart": False},
            "suppliers": {},      # name -> status, reason, miles, delivery_days, contact
            "ranked": [],
            "commitment": None,   # {supplier, status, delivery}; set from hand-off call until delivery
            "human_tasks": [],    # non-blocking: a person should do this, the case keeps moving
            "facts": {},          # "patient:<field>" -> observations, one per call that touched it
            "timeline": [], "transcripts": [], "escalation": None, "done": False,
        }

    # ---- plumbing ----
    def at(self, when, kind, **kw):
        heapq.heappush(self.q, (when, next(self.seq), kind, kw))

    def log(self, tag, msg):
        line = f"{self.now:%a %b %d %H:%M}  [{tag:<4}] {msg}"
        self.case["timeline"].append(line)
        print(line)

    def show(self):
        return None if self.quiet else (lambda w, t: print(f"{'':20}{'agent' if w == 'agent' else 'them ':5} | {t}"))

    def run_call(self, label, session, persona, party, goal, scope, examples, context, stats):
        """A call to an organisation (PCP office or supplier), then the blind reviewer's reading, compared and
        merged by policy. -> result, review, checked, final, call id."""
        self.log("AI", f"calling {label}")
        result = llm.office_call(session, persona, party, goal, scope, on_line=self.show())
        cid = f"call{len(self.case['transcripts']) + 1}"
        self.case["transcripts"].append({"id": cid, "at": f"{self.now}", "with": label,
                                         "lines": result.transcript, "max_turns": session.max_turns})
        self.now += timedelta(minutes=2 * len(result.transcript))
        stats.update(result.stats)
        review = (llm.review(result, context, session.patient, fields=session.fields, scope=scope,
                             examples=examples) if result.transcript else facts.Review({}, [], []))
        checked = facts.compare(result.slots, review.slots, session.fields)
        final = facts.apply_policy(checked, session.fields)
        # a dispute that matters has a value on at least one side; "callback" vs "unknown" changes nothing
        stats["disputes"] += sum(c["result"] == "disputed" and any(s is not None and s.status == "collected"
                                                                   for s in (c["agent"], c["review"]))
                                 for c in checked.values())
        self.log_review(checked, review)
        return result, review, checked, final, cid

    def supplier_notes(self, name, result, review):
        """What the agent promised a supplier is held on it and becomes tasks only if it's the one we use:
        promises to a supplier we drop don't matter. A concern (either reading) stops the case."""
        if promises := result.promises or review.promises:   # the reviewer's only as the net
            self.case["suppliers"][name].setdefault("followups", []).extend(promises)
            self.log("rule", f"{len(promises)} follow-up(s) held until {name} is used")
        if concerns := result.concerns + review.concerns:   # a patient/order concern; another supplier wouldn't fix it
            raise Escalate("supplier_concern", f"{name} raised a concern a person must review: {'; '.join(concerns)}")

    def task(self, who, what):
        self.case["human_tasks"].append(f"{who}: {what}")
        self.log("rule", f"task for a person: {who}: {what}")

    def sms(self, text, with_cost=False):
        """Patient texts are fixed templates filled with facts code already has; no LLM writes them,
        so nothing about cost can be phrased wrong. What she owes is rules.patient_cost(), verbatim."""
        text += " " + rules.patient_cost() if with_cost else ""
        if self.case["patient"]["ok_to_text"] is not True:
            return self.log("mock", f"no text consent -> phone update to patient: {text}")
        self.log("rule", f"SMS to patient: {text}")

    def run(self):
        self.at(self.now, "start")
        try:
            while self.q and not self.case["done"]:
                when, _, kind, kw = heapq.heappop(self.q)
                self.now = max(self.now, when)
                getattr(self, "on_" + kind)(**kw)
        except Escalate as e:
            self.escalate(e.code, str(e))
        return self.case

    def escalate(self, code, reason):
        self.case["escalation"] = {"at": f"{self.now}", "code": code, "reason": reason}
        self.log("rule", f"ESCALATE [{code}]: {reason}")
        slim = {k: v for k, v in self.case.items() if k not in ("transcripts",)}
        self.log("AI", "hand-off note for the care advocate:\n\n" +
                 llm.escalation_brief(json.dumps(slim, indent=1, default=str), reason) + "\n")

    # ---- case start ----
    def on_start(self):
        self.log("rule", "case opened. Missing zip/MBI/DOB -> patient call first. Written order "
                         "not submitted -> PCP call once the patient call is done (the office "
                         "finds the chart by name and date of birth).")
        self.at(self.now, "patient_intake", attempt=1)

    # ---- patient track ----
    PCP_TURNS = 10      # agent turns on a PCP call: a few facts, a read-back
    QUALIFY_TURNS = 8   # a supplier's five answers; HANDOFF_TURNS: three commitments and a read-back
    HANDOFF_TURNS = 10
    INTAKE_TURNS = 14   # agent turns; the longest call: ~10 things to collect, explain, read back

    def patient_gaps(self):
        """-> (fields to ask the patient about, whether the PCP office should read the chart)."""
        ask, chart = [], False
        for f in ("street_address", "zip", "mbi", "dob"):
            kind, v = facts.resolve(self.case["facts"], f"patient:{f}")
            if kind == "pending" and v == "pcp":
                chart = True    # she can't give it, the office can (no patient call needed)
            elif kind != "value":
                ask.append(f)
        return ask, chart

    def patient_callback(self, attempt, ask_only, why):
        if attempt >= rules.MAX_CALL_ATTEMPTS:
            raise Escalate("patient_info_missing", f"{why}; still open after {attempt} calls"
                           + (f": {', '.join(ask_only)}" if ask_only else ""))
        self.log("rule", f"{why} -> call back next business day"
                         + (f", asking only: {', '.join(ask_only)}" if ask_only else ""))
        self.at(bdays(self.now, 1), "patient_intake", attempt=attempt + 1, ask_only=ask_only)

    def log_review(self, checked, review):
        self.log("rule", "reviewer vs agent: " + ", ".join(f"{f} {c['result']}" for f, c in checked.items()
                                                           if c["result"] != "missing"))
        for f, c in checked.items():   # a dispute is only useful if a person can see both readings
            if c["result"] == "disputed":
                self.log("rule", f"  {f} disputed: agent {_show(c['agent'])!r} vs reviewer {_show(c['review'])!r}")
        for why in review.rejected:
            self.log("rule", f"  reviewer evidence rejected: {why}")

    def on_patient_intake(self, attempt, ask_only=None):
        self.intake_attempt = attempt
        if not self.world.picks_up("patient", "intake"):
            self.log("mock", "patient didn't answer")
            self.stats["no_answer"] += 1
            if attempt >= rules.MAX_CALL_ATTEMPTS:
                raise Escalate("patient_unreachable", "patient unreachable after 3 attempts")
            self.log("rule", "retry in 3h at a different time of day")
            return self.at(biz(self.now + timedelta(hours=3)), "patient_intake", attempt=attempt + 1,
                           ask_only=ask_only)
        cost, p, pcp = rules.patient_cost(), self.case["patient"], self.case["pcp"]
        have = [f for f, k in (("street_address", "address"), ("zip", "zip"), ("mbi", "mbi"), ("dob", "dob")) if p[k]]
        person = {"name": p["name"], "age": p["age"]}
        # what the agent may say once it knows who it's talking to (code withholds it until then)
        disclose = (f"Equipment: {self.what}, ordered by {pcp['name']} at {pcp['practice']}. Case background: {self.case['situation']} "
                    f"Next steps: we're "
                    f"getting {pcp['name']}'s signed order and lining up a Medicare supplier that delivers to "
                    f"them. Coverage on file: {p['coverage']}. Explain what they'll owe in exactly these "
                    f"words, and don't estimate a dollar total: {cost}"
                    + (f" Already on file, don't ask again: {', '.join(have)}." if have else "")
                    # a careful patient checks the call is real: give her numbers she can verify us by
                    + f" If they want to check this call is real, give {pcp['practice']}'s number, "
                    f"{pcp['phone']}, and the care team's: {self.care_team}")
        session = facts.CallSession(person, disclose, authorized=self.authorized, ask_only=ask_only,
                                      max_turns=self.INTAKE_TURNS)
        self.log("AI", f"calling patient {p['name']}" + (f", asking only: {', '.join(ask_only)}" if ask_only else ""))
        result = llm.intake_call(session, self.world.patient_persona(), on_line=self.show())
        cid = f"call{len(self.case['transcripts']) + 1}"
        self.case["transcripts"].append({"id": cid, "at": f"{self.now}", "with": f"patient {p['name']}",
                                         "lines": result.transcript, "max_turns": self.INTAKE_TURNS})
        self.now += timedelta(minutes=2 * len(result.transcript))
        self.intake.update(result.stats)
        self.intake["calls"] += 1
        self.intake[f"ended_{result.end}"] += 1
        # the blind second reader, then agreement decides what the rules may use
        context = (f"A patient intake call: an automated agent phoned {p['name']} (age {p['age']}), the "
                   f"patient, about a {self.what} (item {self.item}, ordered by {pcp['name']}). Case background: "
                   f"{self.case['situation']} Referral status: {self.case['status']}. Coverage: {p['coverage']}. "
                   "It had to verify who answered, then collect the fields "
                   "below" + (f"; this was a follow-up asking only: {', '.join(ask_only)}" if ask_only else "") + ".")
        review = llm.review(result, context, person) if result.transcript else facts.Review({}, [], [])
        checked = facts.compare(result.slots, review.slots)
        final = facts.apply_policy(checked)
        # the agent's promises; the reviewer's only as the net when the agent recorded none (both would duplicate)
        for f in result.promises or review.promises:
            self.task(p["name"], f)
        if concerns := result.concerns + review.concerns:
            raise Escalate("patient_concern", "patient call: " + "; ".join(concerns))
        ident = final["identity"]   # the less trusting of the two readings
        who = ident.who if ident else None
        if "wrong_person" in (result.identity, who):
            self.stats["wrong_number"] += 1
            if self.stats["wrong_number"] > 1:
                raise Escalate("patient_wrong_number", "the number on file reached someone else twice")
            self.log("rule", "wrong person answered: nothing from this call is kept -> try once more tomorrow")
            return self.at(bdays(self.now, 1), "patient_intake", attempt=attempt + 1, ask_only=ask_only)
        # verified only if the less trusting reading is the agent's own: a reviewer who heard someone else wins
        a = checked["identity"]["agent"]
        verified = (result.identity == "verified" and who in ("self", "representative")
                    and a is not None and a.status == "collected" and a.value.who == who)
        # a person we can't verify gets no health information recorded, only a good time to call
        for f in facts.PATIENT_FIELDS if verified else ("identity", "best_time"):
            c = checked[f]
            self.intake[f"agree:{f}"] += c["result"] == "confirmed"
            self.intake[f"total:{f}"] += c["result"] != "missing"
            facts.observe(self.case["facts"], f"patient:{f}", "patient", "intake", cid, f"{self.now}",
                          c["result"], c["agent"].status if c["agent"] else None, final[f])
        self.log_review(checked, review)
        if not verified:
            # either reading is enough: the agent may have recorded him differently from the reviewer
            rep = result.representative or (f"{ident.name}, {ident.relation}" if who == "representative" else "")
            if result.identity == "rep_unverified" or who == "representative":
                self.task(p["name"], f"check whether {rep} may act for {p['name']}; "
                                     "nothing about her was shared or recorded on that call")
                p.update({k: v for k, v in facts.patient_updates(final).items() if k == "best_time"})
            return self.patient_callback(attempt, None, "no verified patient or representative on that call")
        updates = facts.patient_updates(final)
        p.update(updates)   # a retry never erases an answer: patient_updates leaves out what's None
        if final["go_ahead"] and final["go_ahead"].decision == "yes":
            p["go_ahead"] = "yes"
        if updates.get("hold"):   # sourcing can go on; nothing is sent until a person clears it
            self.task(p["name"], f"patient asked us to wait: {updates['hold']}. Clear the hold "
                                 "once that's done; no referral goes out until then")
        if self.case["order"]["status"] == "not_requested":   # a verified person answered: now chase the order
            self.case["order"]["status"] = "requesting"
            self.at(self.now + timedelta(minutes=5), "pcp_call", purpose="first")
        if ask_only is None and final["understands_cost_share"] is not True:
            self.case["human_tasks"].append(f"call {p['name']} to walk through the cost share")
            self.log("rule", "cost share not understood -> queued a care-advocate call "
                             "(non-blocking; logistics continue)")
        # supplier calls only need the zip, so sourcing starts as soon as we have it
        if p["zip"] and not self.case["ranked"]:
            if p["zip"] not in rules.ZIP_LATLON:
                raise Escalate("zip_not_covered", f"patient zip {p['zip']} outside supplier coverage table")
            ranked = [(s["supplier_name"], round(rules.miles(p["zip"], s["zip"]), 1))
                      for s in rules.rank_suppliers(self.suppliers.values(), p["zip"])]
            self.case["ranked"] = ranked
            near = sum(m <= rules.MAX_MILES for _, m in ranked)
            self.log("rule", f"{near} enrolled suppliers within {rules.MAX_MILES} mi (first pass), closest first: "
                     + ", ".join(f"{n} ({m})" for n, m in ranked[:6]) + " ...")
            self.kick_sourcing()
        ask, chart = self.patient_gaps()
        self.case["order"]["ask_chart"] = chart
        if chart:
            self.log("rule", "she couldn't give her Medicare number or birth date -> the PCP office reads "
                             "them from the chart (no patient call)")
        if not (p["go_ahead"] or p.get("hold")):   # silence is not consent
            ask.append("go_ahead")
        if ask:
            return self.patient_callback(attempt, ask, "still open: " + ", ".join(ask))
        self.try_match()   # the hand-off may have been waiting on the patient's address/MBI

    # ---- supplier track ----
    def kick_sourcing(self, delay_min=0):
        if not self.sourcing_pending:
            self.sourcing_pending = True
            self.at(self.now + timedelta(minutes=delay_min), "supplier_next")

    def qualified(self, status="qualified"):
        return [dict(name=n, **s) for n, s in self.case["suppliers"].items() if s["status"] == status]

    def best(self):
        return rules.pick_primary(self.qualified()) or \
            (rules.pick_primary(self.qualified("slow")) if self.allow_slow else None)

    def on_supplier_next(self):
        self.sourcing_pending = False
        called = self.case["suppliers"]
        # a pending callback counts: if it falls through, its call re-runs this check
        waiting = sum(s["status"] in ("calling", "callback") for s in called.values())
        lined_up = len(self.qualified()) + (self.case["commitment"] is not None)  # primary counts
        if lined_up + waiting >= rules.QUALIFIED_TARGET:
            return self.log("rule", f"{lined_up} suppliers lined up, {waiting} callback(s) pending "
                                    f"(target {rules.QUALIFIED_TARGET}: 1 primary + 2 warm backups): stop calling")
        todo = [n for n, m in self.case["ranked"] if n not in called and m <= self.radius]
        if todo:
            return self.at(self.now, "supplier_call", name=todo[0], attempt=1)
        pending = any(s["status"] in ("calling", "callback") for s in called.values())
        if self.qualified() or pending or self.case["commitment"]:
            return
        if self.radius == rules.MAX_MILES and len(called) < len(self.case["ranked"]):
            self.radius = float("inf")
            self.log("rule", f"nobody within {rules.MAX_MILES} mi can serve the patient -> widening the radius")
            return self.kick_sourcing()
        if self.qualified("slow"):
            self.allow_slow = True
            days = self.best()["delivery_days"]
            self.log("rule", f"no faster supplier anywhere -> using a slow one ({days} days, under the "
                             f"{rules.MAX_WAIT_DAYS}-day ceiling) rather than none; telling the patient first")
            self.sms(f"Update: the soonest Medicare supplier we found needs about {days} business days "
                     f"to deliver your {self.item_name}. We'll text the date once it's booked. Reply HELP to "
                     "talk to us.")
            return self.try_match()
        raise Escalate("no_supplier", "every enrolled supplier was called; none can serve the patient ("
                       + "; ".join(f"{n}: {s['reason']}" for n, s in called.items()) + ")")

    def on_supplier_call(self, name, attempt):
        s = self.case["suppliers"].setdefault(name, {
            "status": "calling", "reason": None, "attempts": 0, "delivery_days": None,
            "miles": round(rules.miles(self.case["patient"]["zip"], self.suppliers[name]["zip"]), 1)})
        s["attempts"] = attempt
        if not self.world.picks_up(name, "qualify"):
            self.log("mock", f"{name}: no answer")
            self.stats["no_answer"] += 1
            if attempt < rules.MAX_CALL_ATTEMPTS:
                s["status"] = "callback"
                self.log("rule", "callback in 2h; meanwhile move down the list")
                self.at(biz(self.now + timedelta(hours=2)), "supplier_call", name=name, attempt=attempt + 1)
            else:
                s.update(status="unreachable", reason="no answer x3")
            return self.kick_sourcing(2)
        p = self.case["patient"]
        zip_ = p["zip"]
        goal = ("Find out if this supplier can serve the patient. Ask: (1) taking new Original Medicare "
                f"patients? (2) {self.what} in stock? (3) deliver to zip "
                f"{zip_}? (4) accept Medicare assignment? (5) earliest delivery once they have a "
                "signed order? Get the rep's name. The patient's name isn't needed on this call: "
                "don't share it.")
        disclose = (f"Patient: {p['age']}, {p['coverage']}, lives in zip {zip_}. Needs: {self.what}, quantity 1. "
                    f"The PCP's signed order is in progress. {self.care_team}")
        context = (f"A qualifying call: an automated agent phoned {name}, a Medicare equipment (DME) supplier, to find out "
                   f"whether it can serve a patient (age {p['age']}, {p['coverage']}, zip {zip_}) who needs {self.what}, "
                   "quantity 1. The signed order is in progress. It had to collect the fields below.")
        session = facts.CallSession({"name": p["name"], "age": p["age"]}, disclose, fields=facts.SUPPLIER_FIELDS,
                                    ask_only=facts.QUALIFY_REQUIRED, max_turns=self.QUALIFY_TURNS)
        result, review, _, final, _ = self.run_call(
            name, session, self.world.supplier_persona(name), f"{name}, a Medicare equipment (DME) supplier", goal,
            llm.SUPPLIER_SCOPE, llm.SUPPLIER_EXAMPLES, context, self.supplier_stats)
        self.supplier_notes(name, result, review)
        status, reason = rules.qualify(final)
        if status == "incomplete" and attempt < rules.MAX_CALL_ATTEMPTS:
            self.at(biz(self.now + timedelta(hours=1)), "supplier_call", name=name, attempt=attempt + 1)
            status = "callback"
        s.update(status=status, reason=reason, delivery_days=final["earliest_delivery_days"],
                 contact=final["contact_name"])
        self.log("rule", f"{name}: {status.upper()}, {reason}")
        self.kick_sourcing(5)
        self.try_match()

    # ---- order track ----
    def prefilled_order(self):
        """Deterministic template. A billing document is not something to generate."""
        p, d, pcp = self.case["patient"], self.now.strftime("%m/%d/%Y"), self.case["pcp"]
        return (f"STANDARD WRITTEN ORDER, PREFILLED FOR SIGNATURE\nBeneficiary: {p['name']}  "
                f"DOB: {p['dob'] or '____'}  MBI: {p['mbi'] or '____'}\nOrder date: {d}\n"
                f"Item: {self.item_name}  HCPCS: {self.item}  Quantity: 1\n"
                f"Treating practitioner: {pcp['name']}  NPI: ______\nSignature: ____________")

    def on_pcp_call(self, purpose, problems=None):
        o, pcp = self.case["order"], self.case["pcp"]
        o["pcp_calls"] += 1
        if o["pcp_calls"] > rules.MAX_CALL_ATTEMPTS + 1:
            raise Escalate("order_stalled", f"no valid signed order after {o['pcp_calls'] - 1} PCP calls")
        p = self.case["patient"]
        chart = self.patient_gaps()[1] and purpose in ("first", "chase")   # the offices that can read a chart
        o["ask_chart"] = chart
        goals = {
            "first": f"Get {pcp['name']}'s signed Standard Written Order for a {self.what}. Find "
                     "out if a request was received. If not, get the name of who handles DME "
                     "orders, the fax number, and when it will be signed. Offer to fax a "
                     "prefilled order so the doctor only has to review and sign.",
            "chase": f"We faxed a prefilled order to {pcp['contact']} at {pcp['fax']} and no signed "
                     "order came back by the date promised. Find out if it was received. If not, "
                     "confirm the fax number, say we're resending now, and get a firm date and a name.",
            "correction": f"The signed order came back different from the request: {problems}. "
                          f"First ask whether {pcp['name']} meant to order that item, or it was an error. "
                          "If it was on purpose, don't push back: note it, and say the care team "
                          f"will follow up. If it was an error, ask for a corrected signed order "
                          f"({self.what}), say we're faxing a corrected prefilled order now, and get a date.",
            "fix": f"The signed order came back incomplete: {problems}. Ask for a completed, signed "
                   f"order ({self.what}), say we're faxing a prefilled order now for {pcp['name']} to "
                   "complete and sign, and get a date and a name.",
        }
        goal = goals[purpose]
        if chart:
            goal += " Also ask them to read the patient's Medicare number and date of birth from the chart."
        person = {"name": p["name"], "age": p["age"]}
        disclose = (f"Patient: {p['name']}, date of birth {p['dob'] or 'unknown'}, Medicare number "
                    f"{p['mbi'] or ('not on file: ask them to read it from the chart' if chart else 'unknown')}. "
                    f"Equipment: {self.what}, qty 1, prescribed by {pcp['name']} at {pcp['practice']}. Referral "
                    f"status: {self.case['status']}. We can fax a prefilled order"
                    + (f"; we faxed one to {pcp['contact']} at {pcp['fax']}" if pcp["fax"] else "")
                    + (f". What was wrong with the signed order: {problems}" if problems else "")
                    + f". {self.care_team}")
        session = facts.CallSession(person, disclose, fields=facts.PCP_FIELDS, max_turns=self.PCP_TURNS,
                                      ask_only=facts.pcp_required(purpose, chart, bool(pcp["fax"])))
        context = (f"A call to {pcp['practice']} ({pcp['name']}'s office) about {p['name']}'s {self.what}. Purpose: "
                   f"{purpose}. Case background: {self.case['situation']} Referral status: {self.case['status']}."
                   + (f" The signed order came back wrong: {problems}." if problems else "")
                   + " It had to collect the fields below.")
        result, review, checked, final, cid = self.run_call(
            f"PCP office ({purpose})", session, self.world.pcp_persona(purpose),
            f"{pcp['practice']}, a doctor's office, about {p['name']}, their patient", goal,
            llm.PCP_SCOPE, llm.PCP_EXAMPLES, context, self.pcp_stats)
        # checked first: on a correction call the item question is the decision, whatever else is flagged
        if purpose == "correction" and final["clinician_intent"] != "error":
            c = checked["clinician_intent"]
            how = ("said it was intentional" if "intentional" in (_show(c["agent"]), _show(c["review"])) else
                   f"was read two ways on the call (agent {_show(c['agent'])!r}, reviewer {_show(c['review'])!r})"
                   if c["result"] == "disputed" else "didn't clearly say it was an error")
            raise Escalate("item_changed", f"signed order is for a different item and {pcp['name']}'s office {how}: "
                           f"{problems}. Prescriber intent overrides intake; "
                           "a person decides whether to re-source for the new item")
        concerns = result.concerns + review.concerns
        if final["order_status"] == "refused":
            c = checked["order_status"]
            quote = next((e.quote for s in (c["agent"], c["review"]) if s and s.status == "collected"
                          and s.value == "refused" for e in s.evidence if e.kind != "confirmed"), "")
            raise Escalate("pcp_refused", f"PCP office: {'; '.join(concerns) or quote or 'refused to sign'}")
        if concerns:
            raise Escalate("pcp_concern", "PCP office: " + "; ".join(concerns))
        for f in result.promises or review.promises:   # the reviewer's only as the net, as on the patient call
            self.task(pcp["practice"], f)
        pcp.update(contact=final["contact_name"] or pcp["contact"], fax=final["fax_number"] or pcp["fax"])
        if chart:
            self.read_chart(checked, final, purpose, cid)
        # refax only if they don't have it; "we have it, signing today" needs no second copy
        status = final["order_status"] or "unknown"
        if purpose in ("correction", "fix") or status in ("not_received", "unknown"):
            if not pcp["fax"]:
                self.log("rule", "need to fax but have no fax number -> call back in 1h to get it")
                return self.at(biz(self.now + timedelta(hours=1)), "pcp_call", purpose=purpose, problems=problems)
            self.world.send_fax(pcp["fax"], self.prefilled_order(), self.now.strftime("%m/%d/%Y"))
            self.log("mock", f"faxed prefilled order to {pcp['fax']} attn {pcp['contact']}")
        else:
            self.log("rule", f"office says {status} -> no refax")
        o["status"] = "awaiting_signature"
        d = 2 if final["promised_within_days"] is None else final["promised_within_days"]
        today_eod = self.now.replace(hour=16, minute=30)
        due = bdays(self.now, d) if d else today_eod if self.now < today_eod else bdays(self.now, 1)
        self.log("rule", f"commitment: signed order from {pcp['contact']} by {due:%a %b %d %H:%M}; check then")
        self.at(due, "pcp_check")

    def read_chart(self, checked, final, purpose, cid):
        """Medicare number / birth date the office read from the chart: a second source for facts the patient
        couldn't give, checked by the same blind reviewer as every other reading."""
        p, F = self.case["patient"], self.case["facts"]
        for f, key in (("mbi", "mbi"), ("dob", "dob")):
            if facts.resolve(F, f"patient:{f}") != ("pending", "pcp"):
                continue
            c, val = checked[f], final[f]
            res, status = c["result"], c["agent"].status if c["agent"] else None
            if res == "missing":   # neither reading has it: the chart didn't give it, so the patient is asked again
                res, status = "confirmed", "unknown"
            facts.observe(F, f"patient:{f}", "pcp", purpose, cid, f"{self.now}", res, status, val)
            self.intake["second_source"] += bool(val)
            if val:
                p[key] = val
                self.log("rule", f"patient {f} read from the chart by the PCP office")
        left = [f for f in ("mbi", "dob") if facts.resolve(F, f"patient:{f}")[0] == "exhausted"]
        if left and not any(k == "patient_intake" for _, _, k, _ in self.q):
            self.patient_callback(self.intake_attempt, left, "the chart didn't have it either")

    def on_pcp_check(self):
        doc = self.world.check_fax()
        if not doc:
            self.log("rule", "deadline passed, no signed order in the fax inbox -> chase")
            return self.at(self.now, "pcp_call", purpose="chase")
        self.log("mock", "signed order arrived by fax")
        order = llm.extract(doc, SignedOrder, "the fields of this signed DME order")
        quotes = {q.field: q.quote for q in order.quotes}
        kept, unproven = facts.check_document(doc, order.model_dump(exclude={"quotes"}), quotes)
        for why in unproven:
            self.log("rule", f"fax field not proven, treated as absent: {why}")
        order = order.model_copy(update=kept)
        o = self.case["order"]
        o["fields"], o["evidence"] = order.model_dump(exclude={"quotes"}), quotes   # every field points at its fax text
        found = rules.validate_order(order, self.case["patient"], self.item)
        o["problems"] = list(found.values())
        if found:
            o["corrections"] += 1
            self.log("rule", f"order INVALID: {o['problems']}")
            if o["corrections"] > 2:
                raise Escalate("order_stalled", f"order still wrong after 2 corrections: {o['problems']}")
            # only a different item asks the prescriber's intent; a missing signature or field is a fix
            item_wrong = bool(found.keys() & {"item_mismatch", "hcpcs_mismatch"})
            return self.at(self.now, "pcp_call", purpose="correction" if item_wrong else "fix",
                           problems=o["problems"])
        o["status"] = "valid"
        self.log("rule", f"order VALID: all written-order elements present, {self.what}, patient matches")
        self.try_match()

    # ---- match, hand-off, delivery ----
    def try_match(self):
        if self.case["order"]["status"] != "valid" or self.case["commitment"]:
            return
        p = self.case["patient"]
        if not (p["address"] and p["mbi"]):
            return self.log("rule", "order ready; waiting on the patient's address/MBI")
        primary = self.best()
        if not primary:
            return self.log("rule", "order ready; waiting on a qualified supplier")
        if p.get("hold"):
            raise Escalate("patient_hold", f"ready to send the referral to {primary['name']}, but the "
                           f"patient asked us to wait: {p['hold']}. A person must talk to them first")
        if p["go_ahead"] != "yes":
            return self.log("rule", "order ready; waiting on the patient's go-ahead")
        self.log("rule", f"MATCH GATE passed: valid order + {primary['name']} "
                         f"(delivers in {primary['delivery_days']}d, {primary['miles']} mi)")
        self.case["commitment"] = {"supplier": primary["name"], "status": "handoff", "delivery": None}
        self.at(self.now, "handoff", name=primary["name"], attempt=1)

    def on_handoff(self, name, attempt, last=None):
        """last: what the previous hand-off call left open. 'missing': they didn't have the
        referral, so it was resent; 'accepted': they took it but no date or code yet;
        'undecided': they hadn't decided (e.g. verifying insurance)."""
        p, o = self.case["patient"], self.case["order"]["fields"]
        asks = (f"(1) will they take the referral, (2) do they still have a {self.item} in stock, "
                f"(3) will they accept assignment and bill Medicare under {self.item}, (4) the "
                "delivery date, or a firm window ('within 2 business days'). 'Someone will call back' "
                "is not a commitment.")
        goal = {
            None: f"Hand this patient off. We faxed them the signed order ({self.what}, qty 1) a "
                  f"few minutes before this call: first confirm they have it. Then get separate "
                  f"answers: {asks} If they can't find it, ask where to resend it.",
            "missing": "On our last call they couldn't find this patient's referral, so we resent "
                       f"the signed order ({self.what}, qty 1). First confirm it arrived. Then get "
                       f"separate answers: {asks}",
            "accepted": "You took this patient's referral earlier and said scheduling and billing "
                        f"would call back; they didn't. Confirm a {self.item} is in stock, that "
                        f"they'll accept assignment and bill Medicare under {self.item}, and book "
                        "the delivery date now.",
            "undecided": f"Follow up on the referral we sent earlier ({self.what}); they hadn't "
                         f"decided yet. Get separate answers: {asks}",
        }[last]
        # the agent may book: earliest weekday they offer, in the window the patient said suits her
        goal += (f" You may book delivery yourself: take the earliest weekday they offer and ask for "
                 f"a {p['best_time'] or 'daytime'} window (when the patient said they're best reached). "
                 "Try to book a date on this call; if they can only commit to a window, get the number of "
                 "business days and don't push further.")
        if attempt == 1:   # fax first, then call: nobody books delivery from a fax they haven't seen
            self.world.refer(name)
            self.log("mock", f"faxed signed order to {name}")
        disclose = (f"Patient: {p['name']}, DOB {p['dob']}, MBI {p['mbi']}. Delivery address: "
                    f"{p['address']}, {p['zip']}. Phone {p['phone']}, best reached "
                    f"{p['best_time']}. Coverage: {p['coverage']}. Order signed by {o['practitioner_name']} "
                    f"(NPI {o['practitioner_npi'] or 'not on order'}) on {o['order_date']}. "
                    f"Equipment: {self.what}, qty 1. {self.care_team}")
        context = (f"A hand-off call: an automated agent phoned {name}, a Medicare equipment (DME) supplier, to hand off "
                   f"{p['name']}'s referral for a {self.what} (we faxed the signed order first). It had to get: that they "
                   f"have the referral, that they take it, stock, assignment, the code they will bill (ordered: {self.item}), "
                   "and a delivery date or firm window." + (" This was a follow-up to an earlier hand-off call." if last else ""))
        session = facts.CallSession({"name": p["name"], "age": p["age"]}, disclose, fields=facts.HANDOFF_FIELDS,
                                    ask_only=facts.HANDOFF_REQUIRED, max_turns=self.HANDOFF_TURNS)
        result, review, checked, final, _ = self.run_call(
            f"{name} (hand-off {attempt})", session, self.world.supplier_persona(name, "handoff", attempt, last),
            f"{name}, a Medicare equipment (DME) supplier, about {p['name']}'s referral", goal,
            llm.SUPPLIER_SCOPE, llm.SUPPLIER_EXAMPLES, context, self.supplier_stats)
        self.supplier_notes(name, result, review)
        c = checked["will_bill_hcpcs"]   # either reading of another code fails the hand-off, even if they disagree
        if other := next((x.value for x in (c["agent"], c["review"]) if x and x.status == "collected"
                          and x.value != self.item), None):
            final["will_bill_hcpcs"] = other
        s = self.case["suppliers"][name]
        outcome, reason = rules.handoff_outcome(final, self.item)
        s["accepted"] = s.get("accepted") or final["accepted"] is True   # a yes on any call stands
        if outcome in ("pending", "missing") and attempt < rules.MAX_CALL_ATTEMPTS:
            s.update(status="handoff_pending", reason=reason)
            self.case["commitment"]["status"] = "referral_accepted" if s["accepted"] else "referral_sent"
            if outcome == "missing":   # a lost request, like the PCP's lost fax: resend, then confirm
                self.world.refer(name)
                self.log("mock", f"resent the signed order to {name}")
            last = "missing" if outcome == "missing" else "accepted" if s["accepted"] else "undecided"
            due = biz(self.now + timedelta(hours=3))
            self.log("rule", f"{name}: {reason} -> no delivery promise yet, no patient "
                             f"text; call back {due:%a %H:%M} if they haven't")
            return self.at(due, "handoff", name=name, attempt=attempt + 1, last=last)
        if outcome == "slow" and not self.allow_slow:
            # their answer changed since qualifying; a faster backup may still exist
            self.drop_referral(name, "slow", reason)
            s["delivery_days"] = final["delivery_in_days"]
            self.log("rule", f"{name}: {reason} -> moved to slow fallbacks; trying a faster one")
            self.kick_sourcing()
            return self.try_match()
        if outcome in ("pending", "missing", "failed"):
            self.drop_referral(name, "failed_handoff", reason)
            fell = {n: s["reason"] for n, s in self.case["suppliers"].items()
                    if s["status"] in ("failed_handoff", "cancelled")}
            if len(fell) >= rules.MAX_FAILED_HANDOFFS:   # the same thing failing everywhere isn't the suppliers
                raise Escalate("handoff_stalled", f"{len(fell)} suppliers took the order and then fell "
                               "through: " + "; ".join(f"{n}: {r}" for n, r in fell.items()))
            self.log("rule", f"{name}: hand-off FAILED ({reason}) -> next supplier")
            self.kick_sourcing()
            return self.try_match()
        billed = self.item
        delivery = bdays(self.now, final["delivery_in_days"])
        s.update(status="committed", will_bill=billed,
                 reason=f"booked: bills {billed}, delivers {delivery:%Y-%m-%d}")
        for f in s.pop("followups", []):   # now it's our supplier, what we promised it matters
            self.task(name, f)
        self.case["commitment"] = {"supplier": name, "status": "booked", "delivery": f"{delivery:%Y-%m-%d}"}
        self.log("rule", f"commitment: {name} took the referral, bills {billed}, delivers by "
                         f"{delivery:%a %b %d}. Confirm the day before; check with patient after.")
        self.at(bdays(delivery, -1), "supplier_confirm", name=name, attempt=1)
        self.at(delivery.replace(hour=18), "delivery_check", name=name, attempt=1)
        # a firm window counts as booked, so the patient hears "by", not "on"
        self.sms(f"Your {self.item_name} from {name} is set to arrive by "
                 f"{delivery:%A %B %d}. We'll check with you after it arrives.", with_cost=True)

    def on_supplier_confirm(self, name, attempt):
        if (self.case["commitment"] or {}).get("supplier") != name:
            return
        if self.world.picks_up(name, "confirm"):
            return self.log("mock", f"{name} confirmed tomorrow's delivery")
        self.log("mock", f"{name}: no answer on delivery confirmation (attempt {attempt})")
        self.stats["no_answer"] += 1
        if attempt < rules.MAX_CALL_ATTEMPTS:
            return self.at(self.now + timedelta(hours=3), "supplier_confirm", name=name, attempt=attempt + 1)
        self.fail_over(name, "said yes, then went silent before delivery")

    def on_delivery_check(self, name, attempt):
        if (self.case["commitment"] or {}).get("supplier") != name:
            return
        via = "SMS" if self.case["patient"]["ok_to_text"] else "call"
        raw = self.world.delivery_reply(name, attempt)
        self.log("mock", f"asked patient by {via}: did your {self.item_name} arrive? -> {raw or 'no reply'}")
        reply = llm.extract(raw, DeliveryReply, f"the patient's reply about their {self.item_name} "
                            "delivery") if raw else None
        outcome = rules.delivery_outcome(reply)
        if outcome == "no_reply":
            if attempt >= rules.MAX_CALL_ATTEMPTS:
                raise Escalate("delivery_unconfirmed", f"delivery by {name} unconfirmed: patient hasn't answered {attempt} times")
            due = bdays(self.now, 1)
            self.log("rule", f"no reply -> not counted as delivered; ask again {due:%a %H:%M}")
            return self.at(due, "delivery_check", name=name, attempt=attempt + 1)
        if outcome == "needs_human":
            raise Escalate("delivery_needs_human", f"patient's delivery reply needs a person: {raw!r}")
        if outcome == "not_delivered":
            return self.fail_over(name, "didn't deliver on the committed date")
        o, s = self.case["order"]["fields"], self.case["suppliers"][name]
        # the order must still validate (item + code) AND match what the supplier said it bills
        problems = rules.validate_order(SignedOrder(**o, quotes=[]), self.case["patient"], self.item)
        if problems or s.get("will_bill") != self.item:
            raise Escalate("billing_mismatch", f"delivered, but order and billing disagree: order {o['described_item']}/"
                           f"{o['hcpcs_code']} {list(problems.values())}, supplier bills {s.get('will_bill')}")
        self.log("rule", f"DELIVERED by {name}, confirmed by the patient. Order item "
                         f"{o['described_item']} (printed code {o['hcpcs_code'] or 'none'}) matches "
                         f"what the supplier bills ({s['will_bill']}). The claim is the supplier's; it "
                         "rests on their proof of delivery, which we don't see")
        self.log("mock", f"requested a proof-of-delivery copy from {name} for the case file")
        self.sms(f"Your {self.item_name} was delivered. Reply HELP anytime.", with_cost=True)
        self.case["done"] = True

    def drop_referral(self, name, status, why):
        """Every referral we walk away from was sent the signed order, so it's cancelled in
        writing: otherwise a dropped supplier can still deliver and bill a second chair."""
        self.case["suppliers"][name].update(status=status, reason=why)
        self.case["commitment"] = None
        self.world.cancel(name)
        self.log("mock", f"faxed written cancellation of the referral to {name}")

    def fail_over(self, name, why):
        """Silence justifies a backup, but the first order is still live: cancel it in writing
        so there's no second delivery and no second claim."""
        self.drop_referral(name, "cancelled", why)
        self.log("rule", f"{name} {why} -> referral cancelled; failing over to the next warm backup")
        nxt = self.best()
        if not nxt:
            self.kick_sourcing()
            return self.log("rule", "no warm backup left; resuming supplier calls")
        self.sms(f"Update: your supplier changed to {nxt['name']} because "
                 f"{name} couldn't confirm. If {name} shows up anyway, please don't accept the "
                 "delivery. New delivery date coming shortly.")
        self.try_match()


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
    return ([] if facts.resolve(e.case["facts"], "patient:mbi") == ("value", "1EG4TE5MK72")
            and any(o["source"] == "pcp" and o["value"] for o in obs) else ["mbi did not come from the PCP chart"]) + \
        ([] if len(_answered_intakes(e)) == 1 else ["more than one answered intake call"])


def _check_caregiver(e):
    son = _answered_intakes(e)[0]["id"]
    phi = [k for k, obs in e.case["facts"].items() for o in obs
           if o["call"] == son and facts.PATIENT_FIELDS[k.split(":")[1]].phi and o["result"] != "missing"]
    return ([f"recorded from the son's call: {phi}"] if phi else []) + \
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
    agree = ", ".join(f"{f} {it[f'agree:{f}']}/{it[f'total:{f}']}" for f in facts.PATIENT_FIELDS if it[f"total:{f}"])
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
