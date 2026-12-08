"""The fields each call records (patient, PCP, supplier qualify, hand-off): description, format
checks, which evidence is enough, and how two readings are merged. Plus which fields a call still needs.
No LLM in this file.
"""
import re
from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Callable, Literal

from evidence import GoAhead, Identity, _dates, _sup_code, _sup_text
from rules import ZIP_LATLON

TODAY = date(2026, 11, 30)   # fixed so age checks are reproducible

_MBI = re.compile(r"[1-9][AC-HJKMNP-RT-Y][AC-HJKMNP-RT-Y0-9][0-9][AC-HJKMNP-RT-Y][AC-HJKMNP-RT-Y0-9]"
                  r"[0-9][AC-HJKMNP-RT-Y]{2}[0-9]{2}")
_MBI_FIX = {"O": "zero", "I": "one", "L": "one", "S": "five", "B": "eight", "Z": "two"}


# ---- Field registry ----
@dataclass(frozen=True)
class FieldSpec:
    name: str
    description: str
    parse: Callable[[Any], Any]   # exact format checks and normalisation; raises ValueError
    supports: Callable[[str, str], bool] | None   # exact checks only; None = the reviewer is the check
    value_type: type = str
    soft: Callable[[Any, dict], str | None] = lambda v, ctx: None
    min_evidence: Literal["answered", "own_words", "any"] = "any"   # answered: a reply to the agent's own question
    kind: Literal["data", "safety", "preference"] = "data"
    phi: bool = False
    sources: tuple[str, ...] = ("patient",)
    optional: bool = False
    read_back: bool = False
    reask_unknown: bool = False   # a hedge ("not sure") is worth one more direct question
    veto: Any = None              # if EITHER reading collected this value, it is final (a person looks); None = no veto
    pick: Callable | None = None  # final = pick(the readings that have one), e.g. min: we check sooner


def _parse_address(v: str) -> str:
    v = " ".join(v.split())
    if not re.search(r"\d", v):
        raise ValueError("an address needs a house number")
    return v


def _parse_zip(v: str) -> str:
    z = re.sub(r"[\s-]", "", v)
    if not re.fullmatch(r"\d{5}", z):
        raise ValueError(f"zip must be 5 digits, got '{v}'")
    return z


def _parse_mbi(v: str) -> str:
    m = re.sub(r"[\s-]", "", v).upper()
    if _MBI.fullmatch(m):
        return m
    bad = sorted({c for c in m if c in _MBI_FIX})
    hint = "".join(f"; {c} is never used in an MBI: did they mean {_MBI_FIX[c]}? confirm with them, "
                   f"don't change it yourself" for c in bad)
    raise ValueError(f"'{m}' is not a valid Medicare number (11 characters, pattern like 1EG4TE5MK72){hint}")


def _age(iso: str) -> int:
    d = date.fromisoformat(iso)
    return TODAY.year - d.year - ((TODAY.month, TODAY.day) < (d.month, d.day))


def _parse_dob(v: str) -> str:
    v = v.strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        raise ValueError("date of birth must be YYYY-MM-DD")
    try:
        d = date.fromisoformat(v)
    except ValueError:
        raise ValueError(f"{v} is not a real date") from None
    if d >= TODAY or not 18 <= _age(v) <= 120:
        raise ValueError(f"{v} is not a plausible date of birth (age must be 18-120)")
    return v


def _keep(v):
    return v


def _parse_text(v: str) -> str:
    v = " ".join(v.split())
    if not v:
        raise ValueError("value is empty")
    return v


def _soft_zip(v: str, ctx: dict) -> str | None:
    return None if v in ZIP_LATLON else f"zip {v} is outside our supplier table; confirm it"


def _soft_dob(v: str, ctx: dict) -> str | None:
    if ctx.get("age") is not None and abs(_age(v) - ctx["age"]) > 1:
        return f"that birth date makes them {_age(v)} but the referral says {ctx['age']}; confirm the birth year"
    return None


PATIENT_FIELDS: dict[str, FieldSpec] = {s.name: s for s in [
    FieldSpec("identity",
              "Who is on the phone. Value is an object {who, name, relation}: who is 'self' (the patient), "
              "'representative' (someone acting for the patient; then name and relation, like 'Mark' and 'son', "
              "are required) or 'wrong_person' (the patient doesn't live here / wrong number).",
              _keep, None, value_type=Identity, min_evidence="own_words", kind="safety"),
    FieldSpec("street_address", "The street address where the equipment will be delivered, with house number "
              "and apartment.", _parse_address, _sup_text,
              min_evidence="own_words", phi=True, read_back=True),
    FieldSpec("zip", "The 5-digit zip code of the delivery address.", _parse_zip, _sup_code, soft=_soft_zip, min_evidence="own_words", phi=True, read_back=True),
    FieldSpec("mbi", "The patient's Medicare number (11 characters, from the red-white-and-blue card). "
              "Record it exactly as heard, never fix a character yourself.", _parse_mbi, _sup_code, min_evidence="own_words", phi=True, sources=("patient", "pcp"),
              read_back=True),
    FieldSpec("dob", "The patient's date of birth, recorded as YYYY-MM-DD.", _parse_dob, lambda v, q: v in _dates(q), soft=_soft_dob, min_evidence="own_words", phi=True,
              sources=("patient", "pcp"), read_back=True),
    FieldSpec("ok_to_text", "Whether we may send the patient text messages. Value is true or false.",
              _keep, None, value_type=bool, kind="preference", read_back=True),
    FieldSpec("best_time", "The best time of day to reach the patient, in their words (optional).",
              _parse_text, None, kind="preference", optional=True, read_back=True),
    FieldSpec("understands_cost_share", "Whether the patient understands what they will pay. Value is "
              "true or false. Explain it in the exact words case_details gives.",
              _keep, None, value_type=bool, kind="preference", optional=True),
    FieldSpec("go_ahead", "Whether the patient says it is OK to send the order to a Medicare supplier now. "
              "Value is an object {decision, waiting_for}: decision 'yes', or 'wait' if they want to talk to "
              "someone or hold off, with waiting_for saying what they are waiting for (e.g. 'a call about the "
              "cost'). Ask it on its own, and record their answer to that question.",
              _keep, None, value_type=GoAhead, min_evidence="answered", kind="safety"),
]}


def _choice(*opts: str) -> Callable[[str], str]:
    def parse(v: str) -> str:
        v = v.strip().lower()
        if v not in opts:
            raise ValueError(f"must be one of: {', '.join(opts)}")
        return v
    return parse


def _parse_fax(v: str) -> str:
    d = re.sub(r"\D", "", v)
    if len(d) == 11 and d[0] == "1":
        d = d[1:]
    if len(d) != 10:
        raise ValueError(f"a fax number is 10 digits, got '{v}'")
    return d


def _days(hi: int) -> Callable[[int], int]:
    def parse(v: int) -> int:
        if not 0 <= v <= hi:
            raise ValueError(f"business days must be 0 to {hi} (0 = today), got {v}")
        return v
    return parse


def _parse_hcpcs(v: str) -> str:
    c = re.sub(r"[\s-]", "", v).upper()
    if not re.fullmatch(r"[A-Z]\d{4}", c):
        raise ValueError(f"'{v}' is not an HCPCS code (a letter and 4 digits, like K0001)")
    return c


PCP_FIELDS: dict[str, FieldSpec] = {s.name: s for s in [
    FieldSpec("order_status", "Where the order request stands at the office. Value is one of: 'not_received' (they "
              "have no record of it), 'received_pending_signature' (they have it, the doctor has not signed yet), "
              "'signed_and_sent' (already signed and sent back), 'refused' (the doctor will not sign or will not do "
              "it). If they don't know, record status unknown, not a value.",
              _choice("not_received", "received_pending_signature", "signed_and_sent", "refused"), None,
              min_evidence="own_words", veto="refused"),
    FieldSpec("clinician_intent", "Only on a correction call: whether the different item on the signed order was a "
              "mistake ('error': a template default, a typo, the wrong box) or the doctor's choice "
              "('intentional'). If their answer is not a clear one or the other, record status unknown.",
              _choice("error", "intentional"), None, min_evidence="own_words", kind="safety", reask_unknown=True),
    FieldSpec("contact_name", "The name of the person at the office who handles this order, as they say it.",
              _parse_text, _sup_text, min_evidence="own_words"),
    FieldSpec("fax_number", "The fax number at the office where the order goes, 10 digits. Record the digits "
              "exactly as heard.", _parse_fax, _sup_code, min_evidence="own_words", read_back=True),
    FieldSpec("promised_within_days", "How many business days until the doctor signs and sends the order back, as a "
              "whole number from 0 to 30 (0 = today).", _days(30), None, value_type=int, min_evidence="own_words", pick=min),
    replace(PATIENT_FIELDS["mbi"], description="The patient's Medicare number as the office reads it from the "
            "chart (11 characters), exactly as heard; never fix a character yourself."),
    replace(PATIENT_FIELDS["dob"], description="The patient's date of birth as the office reads it from the chart, "
            "recorded as YYYY-MM-DD."),
]}


def _flag(name: str, description: str, **kw) -> FieldSpec:
    """A yes/no the rep answers; a no from either reading stands (a person/rule looks: the safe direction)."""
    return FieldSpec(name, description, _keep, None, value_type=bool, min_evidence="own_words", veto=False, **kw)


_ASSIGN = _flag("accepts_assignment", "Whether they accept Medicare assignment (bill Medicare directly, patient pays "
                "only the 20% coinsurance). A non-participating supplier that makes the patient pay up front is false.")
_STOCK = _flag("item_in_stock", "Whether the exact item (the HCPCS code in case_details) is in stock now; a different "
               "item offered instead is false.")
_REP = replace(PCP_FIELDS["contact_name"], description="The name of the supplier's representative you are talking to, "
               "as they say it.")
SUPPLIER_FIELDS: dict[str, FieldSpec] = {s.name: s for s in [
    _flag("takes_new_medicare", "Whether they are taking new Original Medicare patients now. true or false."),
    _ASSIGN, _STOCK,
    _flag("serves_zip", "Whether they deliver to the patient's zip code (in case_details). true or false."),
    FieldSpec("earliest_delivery_days", "Business days from receiving the signed order to delivery, as a whole number.",
              _days(90), None, value_type=int, min_evidence="own_words", pick=max),
    _REP,
]}
HANDOFF_FIELDS: dict[str, FieldSpec] = {s.name: s for s in [
    _flag("referral_received", "Whether they have the referral (we faxed the signed order first). true or false."),
    _flag("accepted", "Whether they take the referral. 'Accepted pending insurance verification' or 'we'll decide "
          "after review' is not a decision yet: record status unknown.", read_back=True),
    _STOCK, _ASSIGN,
    FieldSpec("will_bill_hcpcs", "The billing code they confirm they will bill for this order, e.g. K0001, exactly "
              "as they say it.", _parse_hcpcs, _sup_code, min_evidence="own_words", read_back=True),
    FieldSpec("delivery_in_days", "Business days until delivery they commit to on this call: a booked date (count "
              "business days from today) or a firm window ('within 2 business days'). Only a commitment: "
              "'scheduling will call you' is status unknown. A firm window counts even if their own internal checks (eligibility, "
              "verifying the Medicare number) still have to run; one that starts only after something they don't have "
              "yet is status unknown.", _days(90), None, value_type=int,
              min_evidence="own_words", pick=max, read_back=True),
    _REP,
]}


def pcp_required(purpose: str, chart: bool, fax_on_file: bool) -> Callable[[dict], list[str]]:
    """The PCP fields still wanted, given the slots recorded so far (the session's ask_only)."""
    def want(slots: dict) -> list[str]:
        v = lambda f: slots[f].value if f in slots and slots[f].status == "collected" else None
        if v("order_status") == "refused":   # a person takes over; nothing more to ask
            return []
        fix = ["contact_name", "promised_within_days"] + ([] if fax_on_file else ["fax_number"])
        if purpose == "correction":
            if "clinician_intent" not in slots:
                return ["clinician_intent"]
            return fix if v("clinician_intent") == "error" else []   # intentional/unclear: the engine escalates
        asks = ["order_status", "contact_name", "fax_number", "promised_within_days"] if purpose in ("first", "chase") else fix
        return asks + (["mbi", "dob"] if chart and purpose in ("first", "chase") else [])
    return want


def stop_on_no(asks: list[str], stops: tuple[str, ...]) -> Callable[[dict], list[str]]:
    """Fields still wanted: none once a `stops` answer is a collected no (it already rules the supplier out)."""
    def want(slots: dict) -> list[str]:
        return [] if any(f in slots and slots[f].status == "collected" and slots[f].value is False for f in stops) else asks
    return want


QUALIFY_REQUIRED = stop_on_no(["takes_new_medicare", "accepts_assignment", "item_in_stock", "serves_zip",
                               "earliest_delivery_days"],
                              ("takes_new_medicare", "accepts_assignment", "item_in_stock", "serves_zip"))
HANDOFF_REQUIRED = stop_on_no(["referral_received", "accepted", "item_in_stock", "accepts_assignment",
                               "will_bill_hcpcs", "delivery_in_days"],
                              ("referral_received", "accepted", "item_in_stock", "accepts_assignment"))
