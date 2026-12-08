"""Deterministic core. No LLM in this file.

Everything that decides what happens to the case lives here: which supplier
to call, whether a supplier qualifies, whether an order is valid enough to
bill, what the patient owes, and when to hand the case to a human.
The LLM only produces the typed facts below (from calls and faxes); these
functions decide what those facts mean.
"""
import csv
import math
import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Policy assumptions (the brief sets no limits). Both are soft: they order the work, they
# don't rule anyone out while that would leave the patient with nothing.
MAX_MILES = 10                     # first-pass radius; widened only if nobody inside can serve the patient
MAX_DELIVERY_DAYS = 7              # slower = "slow": a last-resort fallback, not disqualified
MAX_WAIT_DAYS = 14                 # hard ceiling: longer only if the patient agrees, so a person asks
QUALIFIED_TARGET = 3               # 1 primary + 2 warm backups
MAX_CALL_ATTEMPTS = 3              # per party, per purpose, before escalating
MAX_FAILED_HANDOFFS = 3            # suppliers that took the order and fell through, then a person looks
PART_B_DEDUCTIBLE = 283            # 2026 Part B deductible, verify against CMS each year

# HCPCS codes the system knows, with what each one is. The case's item is one of these codes
# (it comes with the referral). The rest are what an order could say instead. Adding an item
# is one line. ponytail: hand-picked subset, load the CMS HCPCS file for every code. Some items
# also need extra paperwork (CPAP: sleep study; oxygen: blood-gas test; power chairs: face-to-
# face exam + prior auth); add a per-code requirements list when a second item goes live.
CATALOG = {
    "K0001": "standard manual wheelchair",
    "K0002": "standard hemi (low seat) wheelchair",
    "K0003": "lightweight wheelchair",
    "K0004": "high-strength lightweight wheelchair",
    "K0005": "ultralightweight wheelchair",
    "K0006": "heavy-duty wheelchair",
    "K0823": "power wheelchair, group 2",
    "E1038": "transport chair",
    "E0135": "folding walker",
    "E0143": "folding wheeled walker",
    "E0601": "CPAP device",
    "E0250": "hospital bed, fixed height",
    "E1390": "oxygen concentrator",
}
ItemCode = Literal[tuple(CATALOG) + ("other",)]

# Zip centroids for the directory + patient zips. ponytail: lookup table, swap for a geocoder.
ZIP_LATLON = {
    "60657": (41.940, -87.655), "60614": (41.922, -87.652), "60618": (41.946, -87.704),
    "60640": (41.972, -87.663), "60654": (41.892, -87.637), "60605": (41.867, -87.627),
    "60608": (41.849, -87.671), "60714": (42.030, -87.811), "60201": (42.055, -87.693),
}


# ---- Typed facts the LLM extracts. These are the contract between AI and rules. ----
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _CallFacts(_Strict):
    """What every phone call reports besides its own facts."""
    # each one becomes a task for a person, so "the care team will follow up" is never dropped
    followups_promised: list[str] = Field(description=(
        "Each thing the AGENT promised that a person on the care team must do: a question it "
        "couldn't answer, information it said would be sent that it didn't have. One short item "
        "each, saying what is owed and to whom. Leave out routine steps the system does itself: "
        "faxing or sending the signed order, sending the patient's details (name, date of birth, "
        "Medicare number, address) with the referral, booking or scheduling delivery, calling "
        "back to check status, telling the patient the delivery date or other status updates. "
        "Empty list if none."))
    needs_human: bool
    needs_human_reason: str | None


class SupplierCall(_CallFacts):
    # one field: either "no" rules the supplier out, and the reason a person needs is in the transcript
    serves_medicare: bool | None = Field(description=(
        "True only if they take new Medicare patients AND accept Medicare assignment. False if "
        "either answer is no. Null if either wasn't clearly answered."))
    item_in_stock: bool | None
    serves_patient_zip: bool | None
    earliest_delivery_days: int | None
    contact_name: str | None


class PcpCall(_CallFacts):
    order_status: Literal["not_received", "received_pending_signature", "signed_and_sent",
                          "refused", "unknown"]
    clinician_changed_item: bool | None  # True = the different item on the order was on purpose
    contact_name: str | None
    fax_number: str | None
    promised_within_days: int | None
    # asked for only when the patient couldn't give them; the engine parses what comes back
    patient_mbi: str | None = Field(description=(
        "The patient's Medicare number, only if the office read it from the chart on this call. "
        "Null otherwise."))
    patient_dob: str | None = Field(description=(
        "The patient's date of birth, only if the office read it from the chart on this call. "
        "Null otherwise."))


class SignedOrder(_Strict):
    patient_name: str | None
    mbi: str | None
    order_date: str | None
    item_description: str | None
    # the LLM classifies the description; the rule compares it with the case's item
    described_item: ItemCode | None = Field(description=(
        "Which code the item DESCRIPTION names, judged from the words alone, ignoring any printed "
        "code: " + "; ".join(f"{c} = {d}" for c, d in CATALOG.items()) + "; other = none of these"))
    hcpcs_code: str | None
    quantity: int | None
    practitioner_name: str | None
    practitioner_npi: str | None
    signature_present: bool


class HandoffCall(_CallFacts):
    # descriptions, not comments: the extractor only sees what's in the schema
    referral_received: bool | None = Field(description=(
        "False if they said they can't find, or never got, the referral or signed order. "
        "True if they have it. Null if it didn't come up."))
    accepted: bool | None = Field(description=(   # promise 1 of 3
        "True: they said they'll take the referral, even if they still need paperwork from us. "
        "False: they explicitly declined or can't serve this patient. Null: not decided yet, "
        "e.g. 'accepted pending insurance verification', 'I can't find the referral, resend it'."))
    item_in_stock: bool | None            # re-checked: a backup's answers can be a week old
    accepts_medicare_assignment: bool | None
    will_bill_hcpcs: str | None = Field(description=(   # promise 2
        "The billing code they confirmed they will bill for this order. Null if not confirmed."))
    delivery_in_days: int | None = Field(description=(  # promise 3
        "Business days until delivery they committed to on this call: a date they booked, or a "
        "firm window now that they have the signed order ('we'll deliver within 2 business "
        "days'), even if their own internal checks (eligibility, verifying the Medicare number) "
        "still have to run. Null if they committed to no timeframe ('scheduling will call you', "
        "'once we review it'), or only to one that starts after something they don't have yet."))
    contact_name: str | None


class PatientCall(_CallFacts):
    ok_to_text: bool | None               # consent to SMS updates at the number we called
    street_address: str | None
    zip_code: str | None
    mbi: str | None
    date_of_birth: str | None
    best_time_to_reach: str | None
    understands_cost_share: bool | None
    hold_request: str | None = Field(description=(
        "The agent asks whether it's OK to send the order to a supplier now. If the patient "
        "said no, or wants to talk with someone first, or otherwise asked us to wait before "
        "anything is sent: what they are waiting for, in a few words. Null if they agreed to "
        "go ahead. A cost question or worry alone, with a yes to going ahead, is not a hold."))


class DeliveryReply(_Strict):
    """The patient's reply to 'did your item arrive?'"""
    received: bool | None
    item_looks_right: bool | None         # the item that was ordered, not something else
    wants_help: bool                      # HELP, a question, a complaint, or anything worrying


# ---- Rules ----
def load_suppliers(path=os.path.join(os.path.dirname(__file__), "suppliers.csv")):
    with open(path, newline="") as f:
        return [dict(r, zip=r["address"].strip()[-5:]) for r in csv.DictReader(f)]


def miles(zip_a, zip_b):
    (la1, lo1), (la2, lo2) = ZIP_LATLON[zip_a], ZIP_LATLON[zip_b]
    dx = (lo2 - lo1) * 69.17 * math.cos(math.radians((la1 + la2) / 2))
    return math.hypot(dx, (la2 - la1) * 69.17)


def rank_suppliers(suppliers, patient_zip):
    """Closest first. Address is all the directory gives us. The engine calls within
    MAX_MILES first and only widens if nobody there can serve the patient."""
    return sorted(suppliers, key=lambda s: (miles(patient_zip, s["zip"]), s["supplier_name"]))


def qualify(call: SupplierCall):
    """-> ("qualified" | "disqualified" | "incomplete", reason)"""
    if call.serves_medicare is False:
        return "disqualified", "not taking new Medicare patients, or won't accept assignment"
    if call.item_in_stock is False:
        return "disqualified", "item not in stock"
    if call.serves_patient_zip is False:
        return "disqualified", "does not deliver to patient's area"
    missing = [k for k, v in call.model_dump().items()
               if v is None and k not in ("contact_name", "needs_human_reason")]
    if missing:
        return "incomplete", "didn't get: " + ", ".join(missing)
    if call.earliest_delivery_days > MAX_WAIT_DAYS:
        return "disqualified", (f"delivery in {call.earliest_delivery_days} days > {MAX_WAIT_DAYS}; "
                                "only with the patient's OK")
    if call.earliest_delivery_days > MAX_DELIVERY_DAYS:
        return "slow", f"delivers in {call.earliest_delivery_days} days; fallback only"
    return "qualified", f"delivers in {call.earliest_delivery_days} days"


def handoff_outcome(h: HandoffCall, item):
    """-> ("booked" | "pending" | "missing" | "slow" | "failed", reason). The hand-off re-confirms
    everything qualification found, because a warm backup's answers may be days old."""
    billed = (h.will_bill_hcpcs or "").upper() or None
    if h.accepted is False:
        return "failed", "declined the referral"
    if h.item_in_stock is False:
        return "failed", f"{item} no longer in stock"
    if h.accepts_medicare_assignment is False:
        return "failed", "won't accept assignment"
    if billed not in (None, item):
        return "failed", f"would bill {billed}, not {item}"
    if h.referral_received is False:   # a lost request: resend it, don't treat it as undecided
        return "missing", "they don't have the referral or signed order"
    missing = [k for k, v in (("referral", h.accepted), ("stock", h.item_in_stock), ("assignment", h.accepts_medicare_assignment),
                              ("billing code", billed), ("delivery date", h.delivery_in_days)) if v is None]
    if missing:
        return "pending", "not confirmed: " + ", ".join(missing)
    if h.delivery_in_days > MAX_WAIT_DAYS:
        return "failed", f"delivery now {h.delivery_in_days} days > {MAX_WAIT_DAYS}"
    if h.delivery_in_days > MAX_DELIVERY_DAYS:
        return "slow", f"delivery now {h.delivery_in_days} days, was quoted faster"
    return "booked", f"bills {billed}, delivers in {h.delivery_in_days} days"


def pick_primary(qualified):
    """Earliest delivery wins, distance breaks ties. qualified: list of supplier dicts."""
    return min(qualified, key=lambda s: (s["delivery_days"], s["miles"])) if qualified else None


def validate_order(order: SignedOrder, patient, item):
    """Standard Written Order elements CMS requires before a claim, plus a match with the
    case's item (a CATALOG code).
    CMS accepts a description OR a HCPCS code, so the description is what must match;
    a code, if present, must agree. CMS accepts patient name OR MBI and practitioner name OR
    NPI, so one of each pair is enough; any that is present must match.
    Returns {problem code: message}; code branches on the codes, people read the messages."""
    problems = {}
    for field in ("order_date", "item_description", "quantity"):
        if not getattr(order, field):
            problems[f"missing_{field}"] = f"missing {field}"
    if not (order.patient_name or order.mbi):
        problems["missing_patient_id"] = "missing patient name and MBI (needs one)"
    if not (order.practitioner_name or order.practitioner_npi):
        problems["missing_practitioner_id"] = "missing practitioner name and NPI (needs one)"
    if not order.signature_present:
        problems["missing_signature"] = "practitioner signature missing"
    if order.item_description and order.described_item != item:
        problems["item_mismatch"] = (f"item is '{order.item_description}' ({order.described_item}), "
                                     f"expected {CATALOG[item]} ({item})")
    if order.hcpcs_code and order.hcpcs_code.upper() != item:
        problems["hcpcs_mismatch"] = f"HCPCS is {order.hcpcs_code}, expected {item} ({CATALOG[item]})"
    if order.patient_name and order.patient_name.lower() != patient["name"].lower():
        problems["patient_name_mismatch"] = f"patient name '{order.patient_name}' doesn't match '{patient['name']}'"
    norm = lambda s: (s or "").replace("-", "").upper()
    if order.mbi and patient.get("mbi") and norm(order.mbi) != norm(patient["mbi"]):
        problems["mbi_mismatch"] = "MBI doesn't match patient record"
    if order.quantity not in (None, 1):
        problems["bad_quantity"] = f"quantity {order.quantity}, expected 1"
    return problems


def delivery_outcome(reply: DeliveryReply | None):
    """-> "confirmed" | "no_reply" | "not_delivered" | "needs_human". Only the patient's own yes,
    with the right item and no ask for help, counts as delivered."""
    if reply is None:
        return "no_reply"
    if reply.wants_help or reply.item_looks_right is False:
        return "needs_human"
    if reply.received is False:
        return "not_delivered"
    if reply.received and reply.item_looks_right is not False:
        return "confirmed"
    return "needs_human"   # an answer we can't read as yes or no


def patient_cost():
    """What the patient owes, as the conditional rule. The dollar amount depends on the approved
    amount and how much of their deductible is left, which we don't know, so we state no total.
    ponytail: add an estimate once the DMEPOS fee schedule (by state and item) and their remaining
    deductible are wired in."""
    return (f"After you meet your yearly Medicare Part B deductible (${PART_B_DEDUCTIBLE} in "
            "2026), Medicare pays 80% of the approved amount and you pay 20%. We only use a "
            "supplier that accepts Medicare assignment, so it can't charge you more than that, "
            "and it bills Medicare directly.")
