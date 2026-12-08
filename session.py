"""The live call: the agent's tools (record, case_details, readback, nudge_declined, promise, concern,
end_call), the identity gate, the re-ask ladder, nudges, and the goodbye gate. No LLM in this file:
llm.py drives the conversation and calls these tools.
"""
from collections import Counter
from dataclasses import dataclass, field as dc_field
from datetime import date
from typing import Callable

from evidence import (_EV, _MONTHS, Callback, Collected, Declined, GoAhead, Identity, Unknown, Unverified,
                      _has_quote, check_evidence, coerce)
from fields import PATIENT_FIELDS, FieldSpec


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


def _readback_part(f: str, v, whose: str = "your") -> str:
    if f == "street_address":
        return f"your address as {v}"
    if f == "zip":
        return f"zip {_spell(v)}"
    if f == "mbi":
        return f"{whose} Medicare number as " + ", ".join(_spell(g) for g in (v[:4], v[4:7], v[7:]))
    if f == "dob":
        d = date.fromisoformat(v)
        return f"{whose} date of birth as {_MONTHS[d.month - 1].title()} {d.day}, {d.year}"
    if f == "fax_number":
        return "the fax number as " + ", ".join(_spell(g) for g in (v[:3], v[3:6], v[6:]))
    if f == "accepted":
        return "you'll take the referral" if v else "you won't take the referral"
    if f == "will_bill_hcpcs":
        return "you'll bill " + _spell(v)
    if f == "delivery_in_days":
        return f"delivery within {v} business day{'' if v == 1 else 's'}"
    return f"texts OK: {'yes' if v else 'no'}" if f == "ok_to_text" else f"best time: {v}"


class CallSession:
    def __init__(self, patient: dict, disclose: str, *, authorized: list[str] = (),
                 ask_only: list[str] | Callable[[dict], list[str]] | None = None, max_turns: int = 14,
                 fields: dict[str, FieldSpec] = PATIENT_FIELDS):
        self.patient, self.disclose, self.authorized = patient, disclose, list(authorized)
        self.ask_only, self.max_turns, self.fields = ask_only, max_turns, fields
        self.transcript, self.readbacks, self.slots = [], {}, {}
        self.concerns: list[str] = []
        self.promises: list[str] = []
        self.stats = Counter()
        self.end: str | None = None
        # verified | rep_unverified | wrong_person; a registry with no identity field has no gate (the PCP call)
        self.identity: str | None = None if "identity" in fields else "verified"
        self.reasked: set[str] = set()         # reask_unknown fields already re-asked once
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
        names = list(self.fields)
        ints = any(p.value_type is int for p in self.fields.values())   # offered only where a field needs it
        fields = "\n".join(f"- {n}: {p.description}" for n, p in self.fields.items())
        return [
            {"name": "record", "description": "Record one fact from the call, in the same turn you hear it. "
             "Record a correction again. Fields:\n" + fields,
             "input_schema": obj({"field": {"type": "string", "enum": names},
                                  "status": {"type": "string", "enum": ["collected", "declined", "unknown", "callback"]},
                                  "value": {"description": "for collected, in the shape the field names: a string, "
                                           "a whole number, true/false, or an object", "anyOf": [
                                               s, {"type": "boolean"}, *([{"type": "integer"}] if ints else []), Identity.model_json_schema(),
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
             "input_schema": obj({"field": {"type": "string", "enum": names}, "reason": s},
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
        spec = self.fields.get(field)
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
        elif status == "unknown" and spec.reask_unknown and field not in self.reasked:
            self.reasked.add(field)   # once only: a second hedge is the answer
            self.nudges[field] = False
            self.stats["nudges_opened"] += 1
            self.stats["hedges_reasked"] += 1
            return ("ok, nudge: their answer was not clear; ask once more as a direct either/or question (e.g. "
                    "'So to confirm: was it an error, or did the doctor choose that item?') and record again")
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
        return [f for f, p in self.fields.items() if p.read_back and (s := self.slots.get(f))
                and s.status == "collected" and s.value != self.read_vals.get(f)]

    def _readback_line(self) -> tuple[str, dict] | None:
        ch = self._changed()
        if self.rounds >= 2 or not ch:
            return None
        vals = {f: self.slots[f].value for f in ch}
        whose = "your" if "identity" in self.fields else "the patient's"
        return ("Let me read that back. I have " + ", ".join(_readback_part(f, v, whose) for f, v in vals.items())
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
        if "identity" in self.fields and "identity" not in self.slots:
            return ["identity"]
        if self.identity != "verified":
            return []
        want = self.ask_only
        if callable(want):
            want = want(self.slots)
        elif want is None:
            want = [f for f, p in self.fields.items() if not p.optional]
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
        ident = f" Identity: {ident}." if "identity" in self.fields else ""
        return (f"Agent turn {turn_no} of {self.max_turns}.{ident} Still needed: "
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
