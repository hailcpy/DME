# /// script
# requires-python = ">=3.11"
# dependencies = ["anthropic>=2.14"]
# ///
"""The case engine: a deterministic event loop on a simulated clock.

Every step is an event on a queue. Handlers make calls (via llm.py), turn the
results into typed facts, apply rules.py, and schedule what comes next,
including the follow-up for every commitment someone makes. Silence is just
a deadline that fires. The run ends when the item is delivered or when
a rule says a human is needed.

    uv run run.py                         # default scenario
    uv run run.py --scenario pcp_refuses  # ends in an escalation
"""
import argparse
import heapq
import itertools
import json
import os
from collections import Counter
from datetime import datetime, timedelta

import llm
import rules
from rules import DeliveryReply, HandoffCall, PatientCall, PcpCall, SignedOrder, SupplierCall
from world import World

START = datetime(2026, 11, 30, 9, 0)  # a Monday morning

# The case as the brief hands it over. The engine reads everything about the patient, the item
# and the PCP from here, so another case is another dict. world.py is the mocked world seeded
# for this one (its personas and fax are written for Eleanor's wheelchair).
REFERRAL = {
    "patient": {"name": "Eleanor Martinez", "age": 72, "phone": "(773) 555-0142",
                "coverage": "Original Medicare Part B, no supplemental plan"},
    "item": "K0001",   # a rules.CATALOG code
    "pcp": {"name": "Dr. Sarah Chen", "practice": "Sunrise Family Medicine", "phone": "(312) 555-0198"},
    "status": "PCP visit completed 3 days ago, verbal order noted in chart, written order not yet submitted",
    # who the agent calls for, so it can answer "who do I call back / where do I fax?".
    # MOCK values (555 numbers). It reaches the humans on the care team: inbound calls aren't built.
    "care_team": {"name": "the patient's care coordination team", "phone": "(312) 555-0140",
                  "fax": "(312) 555-0141"},
}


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
        self.radius = rules.MAX_MILES    # widened to everyone if nobody inside can serve the patient
        self.allow_slow = False          # slow suppliers only once nobody faster exists
        self.suppliers = {s["supplier_name"]: s for s in rules.load_suppliers()}
        self.case = {
            # phone comes with the referral: it's how we reach the patient
            "patient": {**referral["patient"], "zip": None, "mbi": None, "dob": None,
                        "best_time": None, "address": None, "ok_to_text": None},
            "equipment": {"description": self.item_name, "hcpcs": self.item},
            "pcp": {**referral["pcp"], "contact": None, "fax": None},
            "status": referral["status"],
            "order": {"status": "not_requested", "pcp_calls": 0, "corrections": 0,
                      "fields": None, "problems": []},
            "suppliers": {},      # name -> status, reason, miles, delivery_days, contact
            "ranked": [],
            "commitment": None,   # {supplier, status, delivery}; set from hand-off call until delivery
            "human_tasks": [],    # non-blocking: a person should do this, the case keeps moving
            "timeline": [], "transcripts": [], "escalation": None, "done": False,
        }

    # ---- plumbing ----
    def at(self, when, kind, **kw):
        heapq.heappush(self.q, (when, next(self.seq), kind, kw))

    def log(self, tag, msg):
        line = f"{self.now:%a %b %d %H:%M}  [{tag:<4}] {msg}"
        self.case["timeline"].append(line)
        print(line)

    def call(self, label, goal, facts, persona, max_turns=llm.MAX_AGENT_TURNS):
        self.log("AI", f"calling {label}")
        show = None if self.quiet else (lambda w, t: print(f"{'':20}{'agent' if w == 'agent' else 'them ':5} | {t}"))
        transcript = llm.phone_call(goal, facts + " " + self.care_team, persona, on_line=show,
                                    max_turns=max_turns)
        self.case["transcripts"].append({"at": f"{self.now}", "with": label, "lines": transcript,
                                         "max_turns": max_turns})
        self.now += timedelta(minutes=2 * len(transcript))
        return llm.as_text(transcript)

    def extract_call(self, text, schema, what, who, supplier=False):
        """Facts from a call transcript. Every follow-up the agent promised becomes a
        non-blocking task for a person. A supplier's are held on that supplier and become
        tasks only if it's the one we use: promises to a supplier we drop don't matter."""
        out = llm.extract(text, schema, what)
        self.log("AI", f"extracted: {out.model_dump(exclude_none=True)}")
        if supplier and out.followups_promised:
            self.case["suppliers"][who].setdefault("followups", []).extend(out.followups_promised)
            self.log("rule", f"{len(out.followups_promised)} follow-up(s) held until {who} is used")
        elif not supplier:
            for f in out.followups_promised:
                self.task(who, f)
        return out

    def task(self, who, what):
        self.case["human_tasks"].append(f"{who}: {what}")
        self.log("rule", f"task for a person: {who}: {what}")

    def sms(self, facts, fallback, with_cost=False):
        if self.case["patient"]["ok_to_text"] is not True:
            text = fallback + (" " + rules.patient_cost() if with_cost else "")
            return self.log("mock", f"no text consent -> phone update to patient: {text}")
        text, note = llm.patient_sms(facts, fallback, with_cost)
        if note:
            self.stats["sms_rejected"] += 1
            self.log("rule", note)
        self.log("AI", f"SMS to patient: {text}")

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
    def on_patient_intake(self, attempt):
        if not self.world.picks_up("patient", "intake"):
            self.log("mock", "patient didn't answer")
            self.stats["no_answer"] += 1
            if attempt >= rules.MAX_CALL_ATTEMPTS:
                raise Escalate("patient_unreachable", "patient unreachable after 3 attempts")
            self.log("rule", "retry in 3h at a different time of day")
            return self.at(biz(self.now + timedelta(hours=3)), "patient_intake", attempt=attempt + 1)
        cost, p, pcp = rules.patient_cost(), self.case["patient"], self.case["pcp"]
        text = self.call(
            f"patient {p['name']}",
            f"Confirm you're speaking with {p['name']}. Collect their delivery street address, zip "
            f"code, Medicare number (MBI) and date of birth, which the {self.item_name} order needs. "
            f"Ask the best time to reach them. Explain next steps: we're getting {pcp['name']}'s "
            "signed order and lining up a Medicare supplier that delivers to them. Ask if it's OK "
            "to text updates to this number. Explain what they'll owe, in "
            f"these words: {cost} Don't estimate a dollar total. Ask if that makes sense to them. "
            "Right after that, before the read-back, ask plainly and wait for the answer: 'We'll "
            "send your order to a Medicare supplier next. Is that OK, or would you like to talk "
            "with someone on your care team first?'",
            f"Patient: {p['name']}, {p['age']}, {p['coverage']}. Equipment: {self.item_name}. "
            f"PCP: {pcp['name']}, {pcp['practice']}, phone {pcp['phone']}. Cost: {cost}",
            self.world.patient_persona(),
            max_turns=12)   # the longest call: ~10 things to collect, explain and ask
        out = self.extract_call(text, PatientCall, "the outcome of this patient intake call", p["name"])
        if out.hold_request:   # sourcing can go on; nothing is sent until a person clears it
            p["hold"] = out.hold_request
            self.task(p["name"], f"patient asked us to wait: {out.hold_request}. Clear the hold "
                                 "once that's done; no referral goes out until then")
        if out.needs_human:
            raise Escalate("patient_concern", f"patient call: {out.needs_human_reason}")
        got = dict(zip=out.zip_code, mbi=out.mbi, dob=out.date_of_birth, ok_to_text=out.ok_to_text,
                   best_time=out.best_time_to_reach, address=out.street_address)
        p.update({k: v for k, v in got.items() if v is not None})  # a retry never erases an answer
        if self.case["order"]["status"] == "not_requested":   # she answered: now chase the order
            self.case["order"]["status"] = "requesting"
            self.at(self.now + timedelta(minutes=5), "pcp_call", purpose="first")
        if out.understands_cost_share is not True:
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
        if not (p["zip"] and p["mbi"] and p["address"]):
            if attempt >= rules.MAX_CALL_ATTEMPTS:
                raise Escalate("patient_info_missing", "couldn't collect address/zip/MBI from patient")
            self.log("rule", "missing address, zip or MBI -> call back tomorrow morning")
            return self.at(bdays(self.now, 1), "patient_intake", attempt=attempt + 1)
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
                     "talk to us.",
                     f"Update: the soonest supplier we found needs about {days} business days. "
                     "We'll text the date. Reply HELP to talk to us.")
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
        zip_ = self.case["patient"]["zip"]
        text = self.call(
            name,
            "Find out if this supplier can serve the patient. Ask: (1) taking new Original Medicare "
            f"patients? (2) {self.what} in stock? (3) deliver to zip "
            f"{zip_}? (4) accept Medicare assignment? (5) earliest delivery once they have a "
            "signed order? Get the rep's name. The patient's name isn't needed on this call: "
            "don't share it.",
            f"Patient: {self.case['patient']['age']}, {self.case['patient']['coverage']}, lives in "
            f"zip {zip_}. Needs: {self.what}, quantity 1. The PCP's signed order is in progress.",
            self.world.supplier_persona(name))
        out = self.extract_call(text, SupplierCall, "what this DME supplier said on the call", name,
                                supplier=True)
        if out.needs_human:  # a patient/order concern; another supplier wouldn't fix it
            raise Escalate("supplier_concern", f"{name} raised a concern a person must review: {out.needs_human_reason}")
        status, reason = rules.qualify(out)
        if status == "incomplete" and attempt < rules.MAX_CALL_ATTEMPTS:
            self.at(biz(self.now + timedelta(hours=1)), "supplier_call", name=name, attempt=attempt + 1)
            status = "callback"
        s.update(status=status, reason=reason, delivery_days=out.earliest_delivery_days,
                 contact=out.contact_name)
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
        text = self.call(
            f"PCP office ({purpose})", goals[purpose],
            f"Patient: {p['name']}, DOB {p['dob'] or 'unknown'}, MBI {p['mbi'] or 'unknown'}. "
            f"PCP: {pcp['name']}. Referral status: {self.case['status']}. Equipment: {self.what}, "
            "qty 1. We can fax a prefilled order.",
            self.world.pcp_persona(purpose))
        out = self.extract_call(text, PcpCall, f"what the PCP office said about the {self.item_name} "
                                "order", pcp["practice"])
        # checked first: on a correction call the item question is the decision, whatever else is flagged
        if purpose == "correction" and out.clinician_changed_item is not False:
            raise Escalate("item_changed", f"signed order is for a different item and {pcp['name']}'s office didn't "
                           f"say it was an error: {problems}. Prescriber intent overrides intake; "
                           "a person decides whether to re-source for the new item")
        if out.order_status == "refused":
            raise Escalate("pcp_refused", f"PCP office: {out.needs_human_reason or 'refused to sign'}")
        if out.needs_human:
            raise Escalate("pcp_concern", f"PCP office: {out.needs_human_reason}")
        pcp.update(contact=out.contact_name or pcp["contact"], fax=out.fax_number or pcp["fax"])
        # refax only if they don't have it; "we have it, signing today" needs no second copy
        if purpose in ("correction", "fix") or out.order_status in ("not_received", "unknown"):
            if not pcp["fax"]:
                self.log("rule", "need to fax but have no fax number -> call back in 1h to get it")
                return self.at(biz(self.now + timedelta(hours=1)), "pcp_call", purpose=purpose, problems=problems)
            self.world.send_fax(pcp["fax"], self.prefilled_order(), self.now.strftime("%m/%d/%Y"))
            self.log("mock", f"faxed prefilled order to {pcp['fax']} attn {pcp['contact']}")
        else:
            self.log("rule", f"office says {out.order_status} -> no refax")
        o["status"] = "awaiting_signature"
        d = 2 if out.promised_within_days is None else out.promised_within_days
        today_eod = self.now.replace(hour=16, minute=30)
        due = bdays(self.now, d) if d else today_eod if self.now < today_eod else bdays(self.now, 1)
        self.log("rule", f"commitment: signed order from {pcp['contact']} by {due:%a %b %d %H:%M}; check then")
        self.at(due, "pcp_check")

    def on_pcp_check(self):
        doc = self.world.check_fax()
        if not doc:
            self.log("rule", "deadline passed, no signed order in the fax inbox -> chase")
            return self.at(self.now, "pcp_call", purpose="chase")
        self.log("mock", "signed order arrived by fax")
        order = llm.extract(doc, SignedOrder, "the fields of this signed DME order")
        o = self.case["order"]
        o["fields"] = order.model_dump()
        o["problems"] = rules.validate_order(order, self.case["patient"], self.item)
        if o["problems"]:
            o["corrections"] += 1
            self.log("rule", f"order INVALID: {o['problems']}")
            if o["corrections"] > 2:
                raise Escalate("order_stalled", f"order still wrong after 2 corrections: {o['problems']}")
            # only a different item asks the prescriber's intent; a missing signature or field is a fix
            item_wrong = any(p.startswith(("item is", "HCPCS is")) for p in o["problems"])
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
        text = self.call(
            f"{name} (hand-off {attempt})", goal,
            f"Patient: {p['name']}, DOB {p['dob']}, MBI {p['mbi']}. Delivery address: "
            f"{p['address']}, {p['zip']}. Phone {p['phone']}, best reached "
            f"{p['best_time']}. Coverage: {p['coverage']}. Order signed by {o['practitioner_name']} (NPI {o['practitioner_npi'] or 'not on order'}) "
            f"on {o['order_date']}.",
            self.world.supplier_persona(name, "handoff", attempt, last))
        out = self.extract_call(text, HandoffCall, "the outcome of this supplier hand-off call", name,
                                supplier=True)
        if out.needs_human:  # a patient/order concern; another supplier wouldn't fix it
            raise Escalate("supplier_concern", f"{name} raised a concern a person must review: {out.needs_human_reason}")
        s = self.case["suppliers"][name]
        outcome, reason = rules.handoff_outcome(out, self.item)
        s["accepted"] = s.get("accepted") or out.accepted is True   # a yes on any call stands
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
            s["delivery_days"] = out.delivery_in_days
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
        delivery = bdays(self.now, out.delivery_in_days)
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
                 f"{delivery:%A %B %d}. We'll check with you after it arrives.",
                 f"Your {self.item_name} from {name} is set to arrive by {delivery:%A %B %d}.", with_cost=True)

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
        problems = rules.validate_order(SignedOrder(**o), self.case["patient"], self.item)
        if problems or s.get("will_bill") != self.item:
            raise Escalate("billing_mismatch", f"delivered, but order and billing disagree: order {o['described_item']}/"
                           f"{o['hcpcs_code']} {problems}, supplier bills {s.get('will_bill')}")
        self.log("rule", f"DELIVERED by {name}, confirmed by the patient. Order item "
                         f"{o['described_item']} (printed code {o['hcpcs_code'] or 'none'}) matches "
                         f"what the supplier bills ({s['will_bill']}). The claim is the supplier's; it "
                         "rests on their proof of delivery, which we don't see")
        self.log("mock", f"requested a proof-of-delivery copy from {name} for the case file")
        done = f"Your {self.item_name} was delivered. Reply HELP anytime."
        self.sms(done, done, with_cost=True)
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
                 "delivery. New delivery date coming shortly.",
                 f"Update: your supplier is now {nxt['name']}. If {name} comes, please don't "
                 "accept it. New date coming soon.")
        self.try_match()


# What each scenario must end in, so a run can say PASS or FAIL instead of just its outcome.
EXPECT = {
    "default": ("DELIVERED", None),
    "pcp_refuses": ("ESCALATED", "pcp_refused"),            # the escalation code it must end with
    "pcp_changes_item": ("ESCALATED", "item_changed"),
    "patient_waits": ("ESCALATED", "patient_hold"),         # says no to "OK to send the order?"
}


def report(eng, scenario):
    """Print the run report; return True if the run ended as its scenario expects."""
    c = eng.case
    outcome = "ESCALATED" if c["escalation"] else "DELIVERED" if c["done"] else "STALLED"
    want, why = EXPECT[scenario]
    esc = c["escalation"] or {}
    reason = f"[{esc['code']}] {esc['reason']}" if esc else ""
    ok = outcome == want and why == esc.get("code")
    kinds = Counter("patient" if t["with"].startswith("patient") else "PCP" if t["with"].startswith("PCP")
                    else "hand-off" if "(hand-off" in t["with"] else "supplier" for t in c["transcripts"])
    statuses = Counter(s["status"] for s in c["suppliers"].values())
    turn_limit = sum(len(t["lines"]) > 2 * t.get("max_turns", llm.MAX_AGENT_TURNS)
                     for t in c["transcripts"])
    rows = [
        ("scenario", scenario),
        ("result", f"{'PASS' if ok else 'FAIL'}: expected {want}"
                   + (f" ({why})" if why else "") + f", got {outcome}"),
        ("escalation", reason or "none"),
        ("simulated time", f"{(eng.now - START).days} days ({START:%a %b %d} -> {eng.now:%a %b %d})"),
        ("calls", f"{len(c['transcripts'])}: " + ", ".join(f"{k} {n}" for k, n in kinds.items())),
        ("no answer", eng.stats["no_answer"]),
        ("suppliers", f"{len(c['suppliers'])} of {len(c['ranked'])} called: "
                      + (", ".join(f"{k} {n}" for k, n in statuses.items()) or "none")),
        ("order", f"{c['order']['status']}, {c['order']['corrections']} correction(s)"),
        ("human tasks", len(c["human_tasks"])),
        ("sms drafts rejected", eng.stats["sms_rejected"]),
        ("calls at turn limit", turn_limit),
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
    args = ap.parse_args()
    eng = Engine(World(args.scenario), quiet=args.quiet)
    case = eng.run()
    # case.json is the latest run; runs/ keeps every run, so live transcripts aren't overwritten
    os.makedirs("runs", exist_ok=True)
    for path in ("case.json", f"runs/{datetime.now():%Y%m%d-%H%M%S}-{args.scenario}.json"):
        with open(path, "w") as f:
            json.dump(case, f, indent=2, default=str)
    ok = report(eng, args.scenario)
    print("\nFull state in case.json (and a copy in runs/)")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
