"""After a call: the blind reviewer's reading is checked like the agent's, the two are compared field
by field, and policy decides what the case may use. Then the case-level merge across calls and sources.
No LLM in this file.
"""
from dataclasses import dataclass, field as dc_field

from pydantic import BaseModel

from evidence import _EV, _SLOT, GoAhead, Slot, _words, check_evidence, coerce, normalize
from fields import PATIENT_FIELDS, FieldSpec


_FREE_TEXT = ("street_address", "best_time", "contact_name")   # compared word by word, not exactly
_DEFAULT = {"ok_to_text": False, "understands_cost_share": False, "best_time": None}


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


def check_slots(slots: dict, transcript, readbacks, fields=PATIENT_FIELDS) -> tuple[dict[str, Slot | None], list[str]]:
    out, why = {}, []
    for f, s in slots.items():
        if s is None or f not in fields or s.status == "unverified":
            out[f] = None
            continue
        out[f], probs = _vet(fields[f], s, transcript, readbacks)
        why += [f"{f}: {p}" for p in probs]
    return out, why


@dataclass
class Review:
    slots: dict[str, Slot | None]
    concerns: list[str]
    promises: list[str]
    rejected: list[str] = dc_field(default_factory=list)   # reviewer readings whose evidence failed the checks


# ---- Compare and policy (§8) ----
def compare(agent: dict, review: dict, fields=PATIENT_FIELDS) -> dict[str, dict]:
    out = {}
    for f in fields:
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


def apply_policy(checked: dict, fields=PATIENT_FIELDS) -> dict:
    final = {}
    for f, c in checked.items():
        a, r, spec = c["agent"], c["review"], fields[f]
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
        elif spec.veto is not None and spec.veto in (val(a), val(r)):   # a person/rule looks: the safe direction
            final[f] = spec.veto
        elif spec.pick:   # a side with no reading doesn't vote
            reads = [v for v in (val(a), val(r)) if v is not None]
            final[f] = spec.pick(reads) if reads else None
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
