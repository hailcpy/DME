"""MOCKED external world. Nothing here exists in production.

Stands in for: the phone network (who picks up), the people on the other end
(LLM personas with hidden facts), the PCP office fax machine, and delivery.
Each persona is seeded with one of the failure modes from the brief so the
demo exercises every recovery path. In production this file is replaced by
telephony (e.g. Twilio + a realtime voice model), an eFax inbox, and OCR.
"""

GOOD_SUPPLIER = ("You answer phones at {name}, a Medicare-enrolled DME supplier in Chicago. "
                 "You take new Original Medicare patients, accept assignment, have standard "
                 "manual wheelchairs (K0001) in stock, deliver across Chicago, and can deliver "
                 "in {days} business days once you have a signed order. With the signed order in hand "
                 "you can book a delivery date on the call. Your name is {rep}.")

SUPPLIERS = {
    "Halsted Home Health Supply": dict(
        persona="You answer phones at Halsted Home Health Supply. Your name is Dana. You are "
                "Medicare-enrolled but NOT accepting new Medicare patients right now (at "
                "capacity until next quarter). Be friendly and clear about it."),
    "Lakeshore Home Medical Equipment": dict(
        persona=GOOD_SUPPLIER.format(name="Lakeshore Home Medical Equipment", days=2, rep="Rick")
        + " You are eager and say yes quickly.",
        pickups={"qualify": [False, True], "confirm": [False] * 9}),  # the ghost
    "Lincoln Park DME Services": dict(
        persona="You answer phones at Lincoln Park DME Services. Your name is Priya. You take "
                "Medicare and accept assignment, but you are OUT of standard manual wheelchairs "
                "(K0001); backorder is about 3 weeks. You do have lightweight (K0003) chairs, "
                "and you mention it."),
    "Northside CarePlus Equipment": dict(
        persona="You answer phones at Northside CarePlus Equipment. Your name is Tom. You have "
                "K0001 in stock and deliver in 3 days, but you are a NON-participating "
                "supplier: you do not accept Medicare assignment, so the patient pays you up "
                "front and gets reimbursed. Only say this if asked about assignment."),
    "Belmont Medical Equipment": dict(
        persona=GOOD_SUPPLIER.format(name="Belmont Medical Equipment", days=3, rep="Angela"),
        # first hand-off call: takes the referral, but only that (1 of 3 promises)
        handoff_first=" On this call you can take the referral, but you can't book delivery or "
                      "confirm billing codes: say scheduling and billing will call back this "
                      "afternoon. Don't give a date or a code."),
    "Prairie State Medical Supply": dict(
        persona=GOOD_SUPPLIER.format(name="Prairie State Medical Supply", days=4, rep="Luis")),
}

PCP_PERSONAS = {
    "first": "You are Maria, the medical assistant at Sunrise Family Medicine (Dr. Sarah Chen). "
             "Dr. Chen saw Eleanor Martinez 3 days ago; the chart has a verbal note about a "
             "wheelchair, but no order request has come in to you. Ask them to fax a prefilled "
             "order to (312) 555-0199, attention Maria. Say Dr. Chen signs orders within 2 "
             "business days.",
    "chase": "You are Maria at Sunrise Family Medicine. You do NOT see any fax about Eleanor "
             "Martinez's wheelchair. Maybe it went to the general queue. Confirm the fax "
             "number (312) 555-0199 and say you'll watch for it and get it signed by tomorrow.",
    "correction": "You are Maria at Sunrise Family Medicine. You sent Eleanor Martinez's signed "
                  "wheelchair order yesterday. When told about an error, apologize; the EHR "
                  "template defaulted the item. Agree to have Dr. Chen correct it and refax "
                  "today.",
    "fix": "You are Maria at Sunrise Family Medicine. You sent Eleanor Martinez's signed "
           "wheelchair order yesterday. When told something is missing from it, apologize and "
           "agree to have Dr. Chen complete it and refax today.",
    "changes_item": "You are Maria at Sunrise Family Medicine. You sent Eleanor Martinez's signed "
                    "wheelchair order yesterday. It says lightweight wheelchair (K0003) on purpose: "
                    "Dr. Chen changed it after the visit because Eleanor will be pushing herself "
                    "and a standard chair is too heavy for her. Dr. Chen won't change it back.",
    "refuses": "You are Maria at Sunrise Family Medicine. Dr. Chen reviewed Eleanor Martinez's "
               "chart and will NOT sign a wheelchair order yet: she wants Eleanor back for an "
               "in-person mobility assessment first, because she's unsure a walker wouldn't be "
               "enough. You can't book that over this call; the patient has to call.",
}

PATIENT_PERSONA = ("You are Eleanor Martinez, 72, in Chicago (Lakeview, zip 60657). Since a fall "
                   "you can't walk more than a few steps; Dr. Chen said you need a wheelchair. "
                   "You live at 3150 N Sheffield Ave, Apt 2B. Your Medicare number is 1EG4-TE5-MK72, DOB March 14, 1954. Best time to "
                   "reach you is mornings. You are a bit worried about cost. Speak simply.")
# her answer when asked whether we can send the order to a supplier now
GO_AHEAD = {"default": " Even though you're worried about cost, you want the chair soon: if "
                       "asked whether to go ahead, say yes, and ask for a call about the cost.",
            "patient_waits": " If asked whether to go ahead, say no: you want someone to call you "
                             "about the cost before anything is ordered."}

ORDER_DOC = """SUNRISE FAMILY MEDICINE, 2200 N Lincoln Ave, Chicago IL. Fax (312) 555-0199
STANDARD WRITTEN ORDER - DURABLE MEDICAL EQUIPMENT
Beneficiary: Eleanor Martinez    DOB: 03/14/1954    MBI: 1EG4-TE5-MK72
Order date: {date}
Item: {item}    HCPCS: {code}    Quantity: 1
Length of need: 99 months
Treating practitioner: Sarah Chen, MD    NPI: 1457389026
Signature: /s/ Sarah Chen, MD (electronically signed {date})"""


class World:
    def __init__(self, scenario="default"):
        self.scenario = scenario
        self._pickup_count = {}
        self.pcp_calls = 0
        self.faxes_sent = 0
        self.fax_inbox = []
        self.cancelled = set()

    def picks_up(self, party, purpose):
        """Scripted phone outcomes: True = answered."""
        script = {"patient": {"intake": [False, True]}}.get(party) or \
            SUPPLIERS.get(party, {}).get("pickups", {})
        n = self._pickup_count[(party, purpose)] = self._pickup_count.get((party, purpose), 0) + 1
        seq = script.get(purpose, [True])
        return seq[min(n, len(seq)) - 1]

    def patient_persona(self):
        return PATIENT_PERSONA + GO_AHEAD.get(self.scenario, GO_AHEAD["default"])

    def supplier_persona(self, name, purpose=None, attempt=1, last=None):
        s = SUPPLIERS.get(name, {})
        base = s.get("persona") or GOOD_SUPPLIER.format(name=name, days=5, rep="Sam")
        if purpose == "handoff" and attempt > 1:   # the same office, so it remembers the last call
            return base + {
                "missing": " Earlier today you couldn't find this patient's referral. It has "
                           "just arrived again by fax and you have the signed order now.",
                "accepted": " You took this patient's referral on an earlier call today and have "
                            "the signed order on file; scheduling and billing didn't call back yet.",
            }.get(last, " You got this patient's referral earlier today and have since finished "
                        "reviewing it.")
        if purpose == "handoff":   # we fax before we call, so the order is in front of them
            return base + (" The signed order for this patient arrived by fax a few minutes ago "
                           "and you have it in front of you.") + s.get("handoff_first", "")
        return base

    def pcp_persona(self, purpose):
        self.pcp_calls += 1
        if self.scenario == "pcp_refuses":
            return PCP_PERSONAS["refuses"]
        if self.scenario == "pcp_changes_item" and purpose == "correction":
            return PCP_PERSONAS["changes_item"]
        return PCP_PERSONAS[purpose]

    def send_fax(self, to, doc, today):
        """A fax to the wrong (or no) number goes nowhere. First fax 'falls in a hole'.
        Second gets signed with the wrong code. A fax after a correction call comes back right."""
        if "".join(c for c in (to or "") if c.isdigit()) != "3125550199":
            return
        self.faxes_sent += 1
        if self.faxes_sent == 1:
            return
        wrong = self.faxes_sent == 2
        self.fax_inbox.append(ORDER_DOC.format(
            date=today, item="Lightweight wheelchair" if wrong else "Standard manual wheelchair",
            code="K0003" if wrong else "K0001"))

    def check_fax(self):
        return self.fax_inbox.pop(0) if self.fax_inbox else None

    def cancel(self, supplier):
        self.cancelled.add(supplier)

    def refer(self, supplier):   # (re)sending the signed order makes the referral live again
        self.cancelled.discard(supplier)

    def delivery_reply(self, supplier, attempt):
        """Eleanor's SMS reply to 'did your wheelchair arrive?' None = no reply.
        Default: silent the first evening, answers the next morning."""
        if supplier == "Lakeshore Home Medical Equipment" or supplier in self.cancelled:
            return "No, nobody came today."
        return [None, "Yes it came, a regular wheelchair. Thank you dear!"][min(attempt, 2) - 1]
