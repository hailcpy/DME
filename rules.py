"""Deterministic core. No LLM in this file.

Everything that decides what happens to the case lives here: which supplier
to call, whether a supplier qualifies, whether an order is valid enough to
bill, what the patient owes, and when to hand the case to a human.
The LLM only produces typed facts (recorded on calls, extracted from faxes and texts); these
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


# ---- Typed facts the LLM extracts from faxes and SMS. (Calls record theirs through session.py.) ----
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Quote(_Strict):
    field: str
    quote: str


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
    # the audit trail for a document: code checks each quote is in the fax and carries the value
    quotes: list[Quote] = Field(description=(
        "One entry for every field above that has a value (except described_item, and signature_present only "
        "when true): the field name and the exact text of the fax that carries it, copied character for "
        "character, e.g. field 'mbi', quote 'MBI: 1EG4-TE5-MK72'."))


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


def qualify(f: dict):
    """f: the final qualify-call values (fields.SUPPLIER_FIELDS), None = not established.
    -> ("qualified" | "disqualified" | "slow" | "incomplete", reason)"""
    if f["takes_new_medicare"] is False or f["accepts_assignment"] is False:
        return "disqualified", "not taking new Medicare patients, or won't accept assignment"
    if f["item_in_stock"] is False:
        return "disqualified", "item not in stock"
    if f["serves_zip"] is False:
        return "disqualified", "does not deliver to patient's area"
    missing = [k for k in ("takes_new_medicare", "accepts_assignment", "item_in_stock", "serves_zip",
                           "earliest_delivery_days") if f[k] is None]
    if missing:
        return "incomplete", "didn't get: " + ", ".join(missing)
    days = f["earliest_delivery_days"]
    if days > MAX_WAIT_DAYS:
        return "disqualified", f"delivery in {days} days > {MAX_WAIT_DAYS}; only with the patient's OK"
    if days > MAX_DELIVERY_DAYS:
        return "slow", f"delivers in {days} days; fallback only"
    return "qualified", f"delivers in {days} days"


def handoff_outcome(f: dict, item):
    """f: the final hand-off values (fields.HANDOFF_FIELDS).
    -> ("booked" | "pending" | "missing" | "slow" | "failed", reason). The hand-off re-confirms
    everything qualification found, because a warm backup's answers may be days old."""
    billed = (f["will_bill_hcpcs"] or "").upper() or None
    days = f["delivery_in_days"]
    if f["accepted"] is False:
        return "failed", "declined the referral"
    if f["item_in_stock"] is False:
        return "failed", f"{item} no longer in stock"
    if f["accepts_assignment"] is False:
        return "failed", "won't accept assignment"
    if billed not in (None, item):
        return "failed", f"would bill {billed}, not {item}"
    if f["referral_received"] is False:   # a lost request: resend it, don't treat it as undecided
        return "missing", "they don't have the referral or signed order"
    missing = [k for k, v in (("referral", f["accepted"]), ("stock", f["item_in_stock"]), ("assignment", f["accepts_assignment"]),
                              ("billing code", billed), ("delivery date", days)) if v is None]
    if missing:
        return "pending", "not confirmed: " + ", ".join(missing)
    if days > MAX_WAIT_DAYS:
        return "failed", f"delivery now {days} days > {MAX_WAIT_DAYS}"
    if days > MAX_DELIVERY_DAYS:
        return "slow", f"delivery now {days} days, was quoted faster"
    return "booked", f"bills {billed}, delivers in {days} days"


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
