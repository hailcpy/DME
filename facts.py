"""Facts recorded during the patient intake call, and the checks around them. No LLM in this file.

The call agent records facts through tools; this module decides whether each one is acceptable
(evidence in the person's own words, hard and soft checks), runs the call's gates, compares the
agent's slots with a blind reviewer's, and merges results across calls. See PLAN_IN_CALL_RECORDING.md.
"""
import re
from collections import Counter
from dataclasses import dataclass, field as dc_field
from datetime import date
from typing import Annotated, Any, Callable, Literal

from pydantic import BaseModel, Field, TypeAdapter, ValidationError, model_validator

from rules import ZIP_LATLON

TODAY = date(2026, 11, 30)   # fixed so age checks are reproducible
FIELD_NAMES = ("identity", "street_address", "zip", "mbi", "dob", "ok_to_text", "best_time",
               "understands_cost_share", "go_ahead")


# ---- Typed values ----
class Identity(BaseModel):
    who: Literal["self", "representative", "wrong_person"]
    name: str | None = None        # representative only
    relation: str | None = None    # representative only

    @model_validator(mode="after")
    def _rep_needs_both(self):
        if self.who == "representative" and not ((self.name or "").strip() and (self.relation or "").strip()):
            raise ValueError("a representative needs a name and a relation")
        return self


class GoAhead(BaseModel):
    decision: Literal["yes", "wait"]
    waiting_for: str | None = None   # what she is waiting for, e.g. "a call about the cost"

    @model_validator(mode="after")
    def _wait_needs_reason(self):
        if self.decision == "wait" and not (self.waiting_for or "").strip():
            raise ValueError("a wait needs waiting_for")
        return self


_SHAPES = {str: "a string", bool: "true or false (a JSON boolean)",
           Identity: "an object {who: self|representative|wrong_person, name, relation}; a representative needs name and relation",
           GoAhead: "an object {decision: yes|wait, waiting_for}; wait needs waiting_for, what they are waiting for"}
_TYPES = {t: TypeAdapter(t) for t in _SHAPES}


# ---- Evidence and slots ----
class Stated(BaseModel):
    kind: Literal["stated"]
    them_turn: str
    quote: str


class Answered(BaseModel):
    kind: Literal["answered"]
    question_turn: str
    them_turn: str
    quote: str


class Confirmed(BaseModel):
    kind: Literal["confirmed"]
    readback_turn: str
    them_turn: str


Evidence = Annotated[Stated | Answered | Confirmed, Field(discriminator="kind")]


class Collected(BaseModel):
    status: Literal["collected"]
    value: str | bool | Identity | GoAhead
    evidence: list[Evidence]


class Declined(BaseModel):
    status: Literal["declined"]
    evidence: list[Evidence]


class Unknown(BaseModel):
    status: Literal["unknown"]
    evidence: list[Evidence]


class Callback(BaseModel):
    status: Literal["callback"]
    evidence: list[Evidence]
    said: str
    at: str | None = None
    ask_for: str | None = None


class Unverified(BaseModel):
    status: Literal["unverified"]
    raw_value: str
    failed: list[str]
    attempts: int
    evidence: list[Evidence]


Slot = Annotated[Collected | Declined | Unknown | Callback | Unverified, Field(discriminator="status")]
_EV, _SLOT = TypeAdapter(Evidence), TypeAdapter(Slot)


# ---- Text helpers ----
_ABBREV = {"n": "north", "s": "south", "e": "east", "w": "west", "ave": "avenue", "st": "street",
           "apt": "apartment", "rd": "road", "blvd": "boulevard", "dr": "drive"}
_NUM = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
        "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december"]
_MON = "|".join(m[:3] + r"(?:" + m[3:] + r")?" if len(m) > 3 else m for m in _MONTHS)
_MBI = re.compile(r"[1-9][AC-HJKMNP-RT-Y][AC-HJKMNP-RT-Y0-9][0-9][AC-HJKMNP-RT-Y][AC-HJKMNP-RT-Y0-9]"
                  r"[0-9][AC-HJKMNP-RT-Y]{2}[0-9]{2}")
_MBI_FIX = {"O": "zero", "I": "one", "L": "one", "S": "five", "B": "eight", "Z": "two"}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace("’", "'"))


def _norm(text: str) -> str:
    return " ".join(_tokens(text))


def _words(text: str) -> list[str]:
    """Word tokens for free-text matching: abbreviations expanded, plural 's' dropped."""
    out = [_ABBREV.get(t, t) for t in _tokens(text)]
    return [t[:-1] if len(t) > 4 and t.endswith("s") else t for t in out]


def spoken_chars(text: str) -> str:
    return "".join(_char_tokens(text)).upper()


def _char_tokens(text: str) -> list[str]:
    t = re.sub(r"\b([a-z0-9])\s+as in\s+[a-z]+", r"\1", text.lower())
    return [_NUM.get(w, w) for w in _tokens(t)]


def _runs(text: str) -> list[str]:
    """Runs of 2+ single characters ("seven two" -> "72"): a partial reading of a code."""
    runs, cur = [], ""
    for t in _char_tokens(text) + [""]:
        if len(t) == 1:
            cur += t
        else:
            if len(cur) >= 2:
                runs.append(cur.upper())
            cur = ""
    return runs


def _dates(text: str) -> set[str]:
    t = text.lower()
    out = set()
    pats = [(rf"\b({_MON})\.? (\d{{1,2}})(?:st|nd|rd|th)?,? (\d{{4}})\b", "mdy"),
            (rf"\b(\d{{1,2}})(?:st|nd|rd|th)? (?:of )?({_MON})\.?,? (\d{{4}})\b", "dmy"),
            (r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", "num")]
    for pat, kind in pats:
        for m in re.finditer(pat, t):
            a, b, y = m.groups()
            try:
                if kind == "num":
                    mo, d = int(a), int(b)
                else:
                    mo_s, d_s = (a, b) if kind == "mdy" else (b, a)
                    mo = next(i for i, n in enumerate(_MONTHS, 1) if n.startswith(mo_s[:3]))
                    d = int(d_s)
                out.add(date(int(y), mo, d).isoformat())
            except ValueError:
                pass
    return out


def _has_quote(text: str, quote: str) -> bool:
    q, t = _norm(quote).split(), _norm(text)
    if not q:
        return False
    if f" {' '.join(q)} " in f" {t} ":
        return True
    have = set(t.split())
    return sum(w in have for w in q) / len(q) >= 0.9


# ---- Field registry ----
@dataclass(frozen=True)
class FieldSpec:
    name: str
    description: str
    parse: Callable[[Any], Any]   # exact format checks and normalisation; raises ValueError
    supports: Callable[[str, str], bool] | None   # exact checks only; None = the reviewer is the check
    value_type: type = str
    soft: Callable[[Any, dict], str | None] = lambda v, ctx: None
    min_evidence: Literal["own_words", "any"] = "any"
    kind: Literal["data", "safety", "preference"] = "data"
    phi: bool = False
    sources: tuple[str, ...] = ("patient",)
    optional: bool = False
    read_back: bool = False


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


def coerce(spec: FieldSpec, v):
    """The value as the field's own type (strictly: "yes" is not a bool), or ValueError."""
    try:
        return _TYPES[spec.value_type].validate_python(v, strict=True)
    except ValidationError:
        raise ValueError(f"{spec.name} needs {_SHAPES[spec.value_type]}") from None


def _parse_text(v: str) -> str:
    v = " ".join(v.split())
    if not v:
        raise ValueError("value is empty")
    return v


def _sup_code(value: str, quote: str) -> bool:
    return value in spoken_chars(quote)


def _patches_readback(field: str, value: str, readback: dict | None, quote: str) -> bool:
    """A correction right after a read-back may say only the changed end ("it ends in seven two").
    The read-back supplies the rest, so the value must be the read-back value with exactly that end
    replaced: the fragment can't carry a whole code on its own."""
    if not readback or field not in readback:
        return False
    old = normalize(field, readback[field])
    return len(old) == len(value) and any(
        (value.endswith(r) and old[:-len(r)] == value[:-len(r)]) or
        (value.startswith(r) and old[len(r):] == value[len(r):]) for r in _runs(quote))


def _sup_text(value: str, quote: str) -> bool:
    v, q = _words(value), set(_words(quote))
    return bool(v) and sum(w in q for w in v) / len(v) >= 0.6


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
              "cost'). Ask it on its own.",
              _keep, None, value_type=GoAhead, min_evidence="own_words", kind="safety"),
]}
_FREE_TEXT = ("street_address", "best_time")   # compared word by word, not exactly
_DEFAULT = {"ok_to_text": False, "understands_cost_share": False, "best_time": None}


# ---- Evidence check ----
def check_evidence(spec: FieldSpec, value: Any, ev: list, transcript: list, readbacks: dict) -> list[str]:
    if not ev:
        return ["no evidence given"]
    turns = {t: (i, who, text) for i, (t, who, text) in enumerate(transcript)}
    probs = []
    for e in ev:
        them = turns.get(e.them_turn)
        if not them:
            probs.append(f"turn {e.them_turn} does not exist")
            continue
        if them[1] != "them":
            probs.append(f"{e.them_turn} was spoken by the agent, not them")
            continue
        if e.kind == "confirmed":
            rb = readbacks.get(e.readback_turn)
            if value is None:
                probs.append("a confirmation only applies to a collected value")
            elif not rb or spec.name not in rb:
                probs.append(f"{e.readback_turn} is not a read-back containing {spec.name}")
            elif normalize(spec.name, rb[spec.name]) != normalize(spec.name, value):
                probs.append(f"the read-back had a different {spec.name}")
            elif them[0] != turns[e.readback_turn][0] + 1:
                probs.append(f"{e.them_turn} is not directly after the read-back")
            continue
        if not _has_quote(them[2], e.quote):
            probs.append(f"quote not found in {e.them_turn}")
        if e.kind == "answered":
            q = turns.get(e.question_turn)
            if not q or q[1] != "agent" or q[0] != them[0] - 1:
                probs.append(f"{e.question_turn} must be the agent turn directly before {e.them_turn}")
        if value is not None and spec.supports and not spec.supports(value, e.quote) and not (
                spec.supports is _sup_code and e.kind == "answered"
                and _patches_readback(spec.name, value, readbacks.get(e.question_turn), e.quote)):
            probs.append(f"the quote does not carry the value '{value}'")
    if spec.min_evidence == "own_words" and not any(e.kind != "confirmed" for e in ev):
        probs.append(f"{spec.name} needs the person's own words, not only a yes to a read-back")
    return probs


# ---- Normalise, flat shape, reviewer checks ----
def normalize(field: str, value):
    """A value in the form two readings are compared in: strings normalised, models by their decisive part."""
    if field == "identity":
        return value.who
    if field == "go_ahead":
        return value.decision
    if field in ("ok_to_text", "understands_cost_share"):
        return value
    if field in ("mbi", "zip"):
        return re.sub(r"[^A-Za-z0-9]", "", value).upper()
    if field == "dob":
        return next(iter(_dates(value)), value.strip())
    return " ".join(_ABBREV.get(t, t) for t in _tokens(value))


def slot_from_flat(d: dict) -> Slot:
    """The record-tool / reviewer flat shape -> Slot. Raises ValueError if malformed."""
    status = d.get("status")
    if status not in ("collected", "declined", "unknown", "callback"):
        raise ValueError(f"bad status {status!r}")
    ev = d.get("evidence") or {k: d.get(k) for k in
                               ("them_turn", "question_turn", "readback_turn", "quote")} | {"kind": d.get("evidence_kind")}
    s = {"status": status, "evidence": [_EV.validate_python(ev)]}
    if status == "collected":
        s["value"] = d.get("value")
    if status == "callback":
        s |= {"said": d.get("said"), "at": d.get("at"), "ask_for": d.get("ask_for")}
    return _SLOT.validate_python(s)


def _vet(spec: FieldSpec, slot: Slot, transcript, readbacks) -> tuple[Slot | None, list[str]]:
    """Parse a collected value and check the evidence. Returns the slot (value normalised) or None + reasons."""
    try:
        value = spec.parse(coerce(spec, slot.value)) if slot.status == "collected" else None
    except ValueError as e:
        return None, [str(e)]
    probs = check_evidence(spec, value, slot.evidence, transcript, readbacks)
    if probs:
        return None, probs
    return (slot.model_copy(update={"value": value}) if value is not None else slot), []


def check_slots(slots: dict, transcript, readbacks, patient) -> tuple[dict[str, Slot | None], list[str]]:
    out, why = {}, []
    for f, s in slots.items():
        if s is None or f not in PATIENT_FIELDS or s.status == "unverified":
            out[f] = None
            continue
        out[f], probs = _vet(PATIENT_FIELDS[f], s, transcript, readbacks)
        why += [f"{f}: {p}" for p in probs]
    return out, why


@dataclass
class Review:
    slots: dict[str, Slot | None]
    concerns: list[str]
    promises: list[str]
    rejected: list[str] = dc_field(default_factory=list)   # reviewer readings whose evidence failed the checks


# ---- Compare and policy (§8) ----
def compare(agent: dict, review: dict) -> dict[str, dict]:
    out = {}
    for f in PATIENT_FIELDS:
        a, r = agent.get(f), review.get(f)
        if a is not None and a.status == "unverified":
            res = "unverified"
        elif a is None and r is None:
            res = "missing"
        elif a is None or r is None or a.status != r.status:
            res = "disputed"
        elif a.status == "collected":
            res = "confirmed" if _same(f, a.value, r.value) else "disputed"
        else:
            res = "confirmed"
        out[f] = {"result": res, "agent": a, "review": r}
    return out


def _same(f, v1, v2):
    """Free text agrees when every word of the shorter reading is in the longer one ("mornings" vs
    "mornings before noon"); a different apartment number still disagrees."""
    if f not in _FREE_TEXT:
        return normalize(f, v1) == normalize(f, v2)
    w1, w2 = sorted((set(_words(v1)), set(_words(v2))), key=len)
    return bool(w1) and w1 <= w2


_TRUST = {"wrong_person": 0, "representative": 1, "self": 2}


def apply_policy(checked: dict) -> dict:
    final = {}
    for f, c in checked.items():
        a, r, spec = c["agent"], c["review"], PATIENT_FIELDS[f]
        val = lambda s: s.value if s is not None and s.status == "collected" else None
        if f == "identity":   # the less trusting reading wins; a side with no reading doesn't vote
            reads = [v for v in (val(a), val(r)) if v]
            final[f] = min(reads, key=lambda v: _TRUST[v.who]) if reads else None
        elif f == "go_ahead":
            wait = next((v for v in (val(a), val(r)) if v and v.decision == "wait"), None)
            # declining to answer the go-ahead is not consent: hold. A callback ("ask me tomorrow") stays
            # missing, so the engine asks again
            if "declined" in (a and a.status, r and r.status):
                wait = wait or GoAhead(decision="wait", waiting_for="declined to say")
            final[f] = wait or (val(a) if c["result"] == "confirmed" else None)
        elif spec.kind == "preference" and c["result"] != "missing":
            final[f] = val(a) if c["result"] == "confirmed" and val(a) is not None else _DEFAULT[f]
        else:
            final[f] = val(a) if c["result"] == "confirmed" else None
    return final


# ---- Case-level merge (§9) ----
def observe(facts: dict, key: str, source: str, purpose: str, call: str, at: str, result: str,
            status: str | None, value):
    if isinstance(value, BaseModel):   # the case record stays plain JSON
        value = value.model_dump()
    facts.setdefault(key, []).append(dict(source=source, purpose=purpose, call=call, at=at,
                                          result=result, status=status, value=value))


def resolve(facts: dict, key: str) -> tuple[str, str | None]:
    field = key.split(":", 1)[1]
    spec, tried = PATIENT_FIELDS[field], []
    for src in spec.sources:
        obs = [o for o in facts.get(key, []) if o["source"] == src and o["result"] != "missing"]
        if not obs:
            return "pending", src
        o = obs[-1]
        if o["result"] == "confirmed" and o["status"] == "collected":
            return "value", o["value"]
        if spec.kind == "preference" and o["result"] == "confirmed" and o["status"] in ("declined", "unknown"):
            return "value", _DEFAULT[field]
        tried.append(f"{src}: {o['status'] if o['result'] == 'confirmed' else o['result']}")
    # ponytail: no cross-source conflict flag yet (patient's MBI vs the chart's)
    return "exhausted", "; ".join(tried)


def patient_updates(final: dict) -> dict:
    out = {"address": final.get("street_address"), "zip": final.get("zip"), "mbi": final.get("mbi"),
           "dob": final.get("dob"), "best_time": final.get("best_time")}
    out["ok_to_text"] = final.get("ok_to_text")
    g = final.get("go_ahead")
    if g and g.decision == "wait":
        out["hold"] = g.waiting_for
    return {k: v for k, v in out.items() if v is not None}


# ---- The call ----
@dataclass
class CallResult:
    transcript: list
    readbacks: dict
    slots: dict
    concerns: list
    identity: str | None
    representative: str | None
    end: str
    stats: Counter
    promises: list = dc_field(default_factory=list)   # what the agent said a person will do


def _spell(s: str) -> str:
    return " ".join(s)


def _readback_part(f: str, v) -> str:
    if f == "street_address":
        return f"your address as {v}"
    if f == "zip":
        return f"zip {_spell(v)}"
    if f == "mbi":
        return "your Medicare number as " + ", ".join(_spell(g) for g in (v[:4], v[4:7], v[7:]))
    if f == "dob":
        d = date.fromisoformat(v)
        return f"your date of birth as {_MONTHS[d.month - 1].title()} {d.day}, {d.year}"
    return f"texts OK: {'yes' if v else 'no'}" if f == "ok_to_text" else f"best time: {v}"


class IntakeSession:
    def __init__(self, patient: dict, disclose: str, *, authorized: list[str] = (),
                 ask_only: list[str] | None = None, max_turns: int = 14):
        self.patient, self.disclose, self.authorized = patient, disclose, list(authorized)
        self.ask_only, self.max_turns = ask_only, max_turns
        self.transcript, self.readbacks, self.slots = [], {}, {}
        self.concerns: list[str] = []
        self.promises: list[str] = []
        self.stats = Counter()
        self.end: str | None = None
        self.identity: str | None = None       # verified | rep_unverified | wrong_person
        self.representative: str | None = None
        self.attempts, self.failed = Counter(), {}
        self.nudges: dict[str, bool] = {}      # field -> refused-once
        self.read_vals: dict[str, str] = {}    # field -> value last read back
        self.rounds, self.pending_rb, self.streak = 0, None, 0

    # -- transcript --
    def add_turn(self, speaker: str, text: str, readback: dict | None = None) -> str:
        tid = f"T{len(self.transcript) + 1}"
        self.transcript.append((tid, speaker, text))
        if readback:
            self.readbacks[tid] = dict(readback)
            self.pending_rb = tid
        elif speaker == "them":
            self.pending_rb = None
            if "[HANGS UP]" in text and self.end is None:
                self.end = "hung_up"
        return tid

    # -- tools --
    def tool_specs(self) -> list[dict]:
        s, obj = {"type": "string"}, lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}
        ev = {"type": "object", "description": "Proof from the transcript. stated: they volunteered it; answered: "
              "they answered your question (question_turn = your turn right before); confirmed: they agreed to "
              "a read-back (readback_turn = the read-back, them_turn = their turn right after it).",
              "properties": {"kind": {"type": "string", "enum": ["stated", "answered", "confirmed"]},
                             "them_turn": s, "question_turn": s, "readback_turn": s,
                             "quote": {"type": "string", "description": "their exact words that carry the value"}},
              "required": ["kind", "them_turn"]}
        fields = "\n".join(f"- {n}: {p.description}" for n, p in PATIENT_FIELDS.items())
        return [
            {"name": "record", "description": "Record one fact from the call, in the same turn you hear it. "
             "Record a correction again. Fields:\n" + fields,
             "input_schema": obj({"field": {"type": "string", "enum": list(FIELD_NAMES)},
                                  "status": {"type": "string", "enum": ["collected", "declined", "unknown", "callback"]},
                                  "value": {"description": "for collected, in the shape the field names: a string, "
                                           "true/false, or an object", "anyOf": [
                                               s, {"type": "boolean"}, Identity.model_json_schema(),
                                               GoAhead.model_json_schema()]}, "evidence": ev,
                                  "said": {"type": "string", "description": "for callback: their words"},
                                  "at": {"type": "string", "description": "for callback: when"},
                                  "ask_for": {"type": "string", "description": "for callback: who to ask for"}},
                                 ["field", "status", "evidence"])},
            {"name": "case_details", "description": "What you may share about the patient and the order right now.",
             "input_schema": obj({})},
            {"name": "readback", "description": "Have the system read the collected details back to them. Call it "
             "before goodbye; then end your turn.", "input_schema": obj({})},
            {"name": "nudge_declined", "description": "Decline an open nudge on a field, with the reason.",
             "input_schema": obj({"field": {"type": "string", "enum": list(FIELD_NAMES)}, "reason": s},
                                 ["field", "reason"])},
            {"name": "promise", "description": "Something a person on the care team must do that you told them "
                                                "would happen (call about cost, answer a question you couldn't). "
                                                "Becomes a task; it does not stop the case.",
             "input_schema": obj({"what": s}, ["what"])},
            {"name": "concern", "description": "Escalate a patient-safety or order issue a person must review "
                                                "before the case continues. Not for cost questions or callbacks.",
             "input_schema": obj({"reason": s, "them_turn": s, "quote": s}, ["reason", "them_turn", "quote"])},
            {"name": "end_call", "description": "End the call. goodbye is refused while something is still open.",
             "input_schema": obj({"reason": {"type": "string",
                                             "enum": ["goodbye", "hung_up", "voicemail", "wrong_person"]}}, ["reason"])},
        ]

    def handle(self, name: str, args: dict) -> str:
        fn = {"record": self.record, "case_details": self.case_details, "nudge_declined": self.nudge_declined,
              "concern": self.concern, "promise": self.promise, "end_call": self.end_call}.get(name)
        if fn is None:
            return "rejected: unknown tool"
        try:
            return fn(**args)
        except TypeError as e:
            return f"rejected: bad arguments ({e})"

    def record(self, field, status, value=None, evidence=None, said=None, at=None, ask_for=None) -> str:
        spec = PATIENT_FIELDS.get(field)
        if spec is None:
            return f"rejected: {field} is not a field on this call"
        if field != "identity":
            if self.identity is None:
                return "rejected: verify identity first"
            if self.identity == "wrong_person":
                return "rejected: this is the wrong person; end the call"
            if self.identity == "rep_unverified" and field != "best_time" and status not in ("callback", "declined"):
                return "rejected: not authorised: collect only a good time to reach the patient"
        if status not in ("collected", "declined", "unknown", "callback"):
            return "rejected: status must be collected, declined, unknown or callback"
        if field == "identity" and status != "collected":
            return "rejected: record identity as collected, with who: self, representative or wrong_person"
        try:
            ev = _EV.validate_python(evidence if isinstance(evidence, dict) else evidence.model_dump())
        except (ValueError, AttributeError):
            return "rejected: evidence must have kind, them_turn and the matching turns and quote"
        if status == "collected":
            if value is None:
                return "rejected: collected needs a value"
            try:
                value = coerce(spec, value)
            except ValueError as e:
                return f"rejected: {e}"
        if status == "callback" and not said:
            return "rejected: callback needs said (their words)"
        slot, parsed = None, None
        if status == "collected":
            try:
                parsed = spec.parse(value)
            except ValueError as e:
                n = self.attempts[field] = self.attempts[field] + 1
                self.failed.setdefault(field, []).append(str(e))
                self.stats["rejections"] += 1
                if n >= 3:
                    self.slots[field] = Unverified(status="unverified", raw_value=value, failed=self.failed[field],
                                                   attempts=n, evidence=[ev])
                    self.stats["unverified"] += 1
                    return "stored as unverified after 3 attempts; move on, the care team will get it elsewhere"
                self.stats["reasks"] += 1
                spell = "; ask them to spell it character by character (B as in boy)" if n == 2 else ""
                return f"rejected: {e}; re-ask (attempt {n} of 3){spell}"
            slot = Collected(status="collected", value=parsed, evidence=[ev])
        elif status == "callback":
            slot = Callback(status="callback", evidence=[ev], said=said, at=at, ask_for=ask_for)
        else:
            slot = (Declined if status == "declined" else Unknown)(status=status, evidence=[ev])
        old = self.slots.get(field)
        if ev.kind == "confirmed" and status == "collected" and old is not None and old.status == "collected" \
                and old.value == parsed:   # a yes adds to the person's own words, it doesn't replace them
            slot.evidence = old.evidence + [ev]
        probs = check_evidence(spec, parsed, slot.evidence, self.transcript, self.readbacks)
        if probs:
            self.stats["rejections"] += 1
            return "rejected: " + "; ".join(probs)
        if parsed is not None and field in self.read_vals and parsed != self.read_vals[field]:
            self.stats["readback_corrections"] += 1
        self.slots[field] = slot
        self.streak = 0
        if field in self.failed:
            self.stats["fixed_in_call"] += 1
            self.failed.pop(field)
            self.attempts.pop(field)
        if field == "identity" and status == "collected":
            self._set_identity(parsed)
        if field in self.nudges:
            del self.nudges[field]
            self.stats["nudges_acted"] += 1
        elif parsed is not None and (msg := spec.soft(parsed, self.patient)):
            self.nudges[field] = False
            self.stats["nudges_opened"] += 1
            return f"ok, nudge: {msg}"
        return "ok"

    def _set_identity(self, value: Identity):
        if value.who == "self":
            self.identity = "verified"
        elif value.who == "wrong_person":
            self._wrong_person()
        else:
            who, name = f"{value.name}, {value.relation}", value.name.strip().lower()
            self.representative = who
            ok = any(name and (name in a.lower() or a.lower() in who.lower()) for a in self.authorized)
            self.identity = "verified" if ok else "rep_unverified"

    def _wrong_person(self):
        self.identity = "wrong_person"
        self.slots = {f: s for f, s in self.slots.items() if f == "identity"}

    def case_details(self) -> str:
        name = self.patient["name"]
        if self.identity == "verified":
            return self.disclose
        if self.identity == "rep_unverified":
            return (f"Not authorised on file: share nothing about the patient; you may only ask when "
                    f"{name.split()[0]} is best reached.")
        return (f"Identity not verified yet. Share nothing about the patient, the order, the doctor or "
                f"the equipment. Ask to speak with {name}.")

    def _changed(self) -> list[str]:
        if self.identity != "verified":   # nothing is read back to someone who isn't cleared to hear it
            return []
        return [f for f, p in PATIENT_FIELDS.items() if p.read_back and (s := self.slots.get(f))
                and s.status == "collected" and s.value != self.read_vals.get(f)]

    def _readback_line(self) -> tuple[str, dict] | None:
        ch = self._changed()
        if self.rounds >= 2 or not ch:
            return None
        vals = {f: self.slots[f].value for f in ch}
        return ("Let me read that back. I have " + ", ".join(_readback_part(f, v) for f, v in vals.items())
                + ". Is that all correct?"), vals

    def readback(self) -> tuple[str | None, str]:
        if self.rounds >= 2:
            return None, "no more read-backs: 2 rounds done"
        rb = self._readback_line()
        if rb is None:
            return None, "nothing to read back"
        self.add_turn("agent", rb[0], rb[1])
        self.read_vals |= rb[1]
        self.rounds += 1
        self.stats["readback_rounds"] += 1
        return rb[0], "read-back spoken; end your turn and wait for their answer"

    def nudge_declined(self, field, reason) -> str:
        if field not in self.nudges:
            return f"rejected: no open nudge on {field}"
        del self.nudges[field]
        self.stats["nudges_declined"] += 1
        return "ok"

    def concern(self, reason, them_turn, quote) -> str:
        t = next((x for x in self.transcript if x[0] == them_turn and x[1] == "them"), None)
        if not t or not _has_quote(t[2], quote):
            return "rejected: them_turn must be one of their turns and the quote must be in it"
        self.concerns.append(reason)
        return "ok"

    def promise(self, what) -> str:
        self.promises.append(what)
        return "ok"

    def end_call(self, reason) -> str:
        if reason == "wrong_person":
            self._wrong_person()
        if reason in ("hung_up", "voicemail", "wrong_person"):
            self.end = reason
            return "ended"
        if reason != "goodbye":
            return "rejected: reason must be goodbye, hung_up, voicemail or wrong_person"
        why = []
        if self.required():
            why.append("still needed: " + ", ".join(self.required()))
        if self.pending_rb:
            why.append("the read-back has not been answered yet")
        elif self._changed() and self.rounds < 2:
            why.append("call readback() for the details collected or changed since the last one")
        if (open_ := [f for f, refused in self.nudges.items() if not refused]):
            why.append("open nudge on " + ", ".join(open_) + ": ask, or call nudge_declined(field, reason)")
            self.nudges = dict.fromkeys(self.nudges, True)
        if not why:
            self.end = "goodbye"
            return "ended"
        self.stats["gate_refusals"] += 1
        self.streak += 1
        if self.streak >= 3:
            self.end = "gate_overridden"
            return "ended"
        return "refused: " + "; ".join(why)

    def required(self) -> list[str]:
        if "identity" not in self.slots:
            return ["identity"]
        if self.identity != "verified":
            return []
        want = self.ask_only if self.ask_only is not None else [f for f, p in PATIENT_FIELDS.items() if not p.optional]
        return [f for f in want if f != "identity" and f not in self.slots]

    def status_note(self, turn_no: int) -> str:
        ident = {None: "not verified yet", "verified": "verified", "rep_unverified": "a representative not on file",
                 "wrong_person": "wrong person"}[self.identity]
        if self.pending_rb:
            rb = "awaiting their answer"
        elif self.rounds == 0:
            rb = f"not done (must start by turn {self.max_turns - 3})"
        else:
            rb = f"{self.rounds} of 2 rounds done" + ("; details changed since, read back again"
                                                      if self._changed() and self.rounds < 2 else "")
        return (f"Agent turn {turn_no} of {self.max_turns}. Identity: {ident}. Still needed: "
                f"{', '.join(self.required()) or 'nothing'}. Open nudges: {', '.join(self.nudges) or 'none'}. "
                f"Read-back: {rb}.")

    def forced_close(self) -> str:
        rb = None if self.pending_rb else self._readback_line()
        text = "The care team will follow up on anything else. Thank you, goodbye."
        if rb:
            text = rb[0] + " " + text
            self.read_vals |= rb[1]
            self.rounds += 1
            self.stats["readback_rounds"] += 1
        self.add_turn("agent", text, rb[1] if rb else None)
        self.end = "turn_limit"
        return text

    def result(self) -> CallResult:
        return CallResult(list(self.transcript), self.readbacks, self.slots, list(self.concerns), self.identity,
                          self.representative, self.end or "dropped", self.stats,
                          list(self.promises))
