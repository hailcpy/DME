"""What a fact recorded on a call is (typed values, evidence, slots) and the exact checks on it:
a quote is in the turn and carries the value, a read-back was answered, a fax quote is in the fax.
No LLM in this file. Whether the person was understood is the blind reviewer's job (llm.review).
"""
import re
from datetime import date
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, TypeAdapter, ValidationError, model_validator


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


_SHAPES = {str: "a string", int: "a whole number", bool: "true or false (a JSON boolean)",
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
    value: str | bool | int | Identity | GoAhead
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


def coerce(spec, v):   # spec: a fields.FieldSpec
    """The value as the field's own type (strictly: "yes" is not a bool), or ValueError."""
    if spec.value_type is str and type(v) is int:   # a zip or fax sent as a JSON number: the digits are the value
        v = str(v)
    try:
        return _TYPES[spec.value_type].validate_python(v, strict=True)
    except ValidationError:
        raise ValueError(f"{spec.name} needs {_SHAPES[spec.value_type]}") from None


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


# ---- Evidence check ----
def check_evidence(spec, value: Any, ev: list, transcript: list, readbacks: dict) -> list[str]:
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
    # consent is asked, not inferred: a cost worry or a volunteered remark is not an answer to "may we send it?"
    if spec.min_evidence == "answered" and not any(e.kind == "answered" for e in ev):
        probs.append(f"{spec.name} needs their answer to your own question about it (answered evidence): ask it")
    return probs


# ---- Documents: every field read from a fax cites the text it came from ----
_DOC_CODES = ("mbi", "hcpcs_code", "practitioner_npi", "order_date", "quantity")


def check_document(doc: str, values: dict, quotes: dict[str, str]) -> tuple[dict, list[str]]:
    """Exact checks on a document reading: each quote is in the document, and carries its value (codes and dates
    character for character, names word for word). -> (values with every unproven field cleared, problems).
    A cleared field is treated as absent, so the rules never act on a value nobody can point to.
    ponytail: an unproven signature reads as unsigned and costs a "fix" call; re-read the fax once if that bites."""
    flat = lambda s: " ".join(str(s).split())
    alnum = lambda s: re.sub(r"[^A-Za-z0-9]", "", str(s)).upper()
    out, probs = dict(values), []
    for f, v in values.items():
        if v is None or v is False or f == "described_item":   # a classification of the description, not a quote
            continue
        q = quotes.get(f)
        if not q:
            why = "no quote from the document"
        elif flat(q) not in flat(doc):
            why = f"quote not in the document: {q!r}"
        elif f != "signature_present" and not (alnum(v) in alnum(q) if f in _DOC_CODES else _has_quote(q, str(v))):
            why = f"the quote {q!r} does not carry {v!r}"
        else:
            continue
        out[f] = False if f == "signature_present" else None
        if f == "item_description":
            out["described_item"] = None
        probs.append(f"{f}: {why}")
    return out, probs


def normalize(field: str, value):
    """A value in the form two readings are compared in: strings normalised, models by their decisive part."""
    if field == "identity":
        return value.who
    if field == "go_ahead":
        return value.decision
    if isinstance(value, (bool, int)):
        return value
    if field == "fax_number":
        return re.sub(r"\D", "", value)
    if field in ("mbi", "zip", "will_bill_hcpcs"):
        return re.sub(r"[^A-Za-z0-9]", "", value).upper()
    if field == "dob":
        return next(iter(_dates(value)), value.strip())
    return " ".join(_ABBREV.get(t, t) for t in _tokens(value))
