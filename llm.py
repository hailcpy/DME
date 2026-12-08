"""Where the AI sits. Every Claude call in the running system goes through here.

AI does three jobs, all at the language boundary:
  1. hold a phone conversation toward a narrow goal   (intake_call, office_call)
  2. turn a transcript or faxed document into typed facts (extract, review)
  3. write the hand-off note when a human is needed    (escalation_brief)
Patient texts are not one of them: they are code templates (run.py Engine.sms).
It never decides state, cost, qualification or validity: rules.py does.
"""
import os
import re
import sys
from collections import Counter, defaultdict
from typing import Literal

import anthropic
from pydantic import BaseModel

from evidence import Identity
from fields import PATIENT_FIELDS
from policy import Review, check_slots, slot_from_flat
from prompts import (EVIDENCE_RULES, INJECTION_RULE, INTAKE_EXAMPLES, INTAKE_SCOPE, INTAKE_SYSTEM, OFFICE_SYSTEM,
                     PROMISES_DEFINITION, REVIEW_SYSTEM)

# DME_PROVIDER=bedrock runs every call through Claude in Amazon Bedrock Runtime with
# an AWS profile or BEDROCK_AWS_* credentials; otherwise the Claude API with ANTHROPIC_API_KEY.
BEDROCK = os.environ.get("DME_PROVIDER") == "bedrock"
client = (anthropic.AnthropicBedrock(aws_region=os.environ["BEDROCK_AWS_REGION"],
                                           aws_profile=os.environ.get("BEDROCK_AWS_PROFILE"),
                                           aws_access_key=os.environ.get("BEDROCK_AWS_ACCESS_KEY_ID"),
                                           aws_secret_key=os.environ.get("BEDROCK_AWS_SECRET_ACCESS_KEY"),
                                           # temporary keys (ASIA...) only work with their session token
                                           aws_session_token=os.environ.get("BEDROCK_AWS_SESSION_TOKEN"))
          if BEDROCK else anthropic.Anthropic())
MODEL = os.environ.get("DME_MODEL", "claude-opus-5-5")
# our side of each call: the talker needs latency more than depth. A blind reviewer (MODEL)
# re-reads every call, so a lighter talker doesn't decide anything.
VOICE_MODEL = os.environ.get("DME_VOICE_MODEL", "claude-haiku-5-5")
# plays the mocked supplier/PCP/patient. Not Opus: it only has to stay in character, and it's
# the mock, not the product. Sonnet keeps to the hidden facts more reliably than Haiku.
SIM_MODEL = os.environ.get("DME_SIM_MODEL", "claude-sonnet-5-5")
usage = defaultdict(Counter)   # model -> requests and tokens, for the run report


def _call(system, messages, *, model=MODEL, schema=None, effort="low", cache=False, tools=None):
    if BEDROCK and not model.startswith(("us.", "eu.", "apac.", "au.", "ca.", "jp.", "global.", "arn:")):
        model = f'{os.environ.get("BEDROCK_INFERENCE_PREFIX", "us")}.{model if model.startswith("anthropic.") else "anthropic." + model}'
    kw = dict(model=model, max_tokens=16000, system=system, messages=messages,
              output_config={"effort": effort})
    if cache:   # only multi-turn calls: a one-shot request would pay for a write nobody reads
        # auto-caches up to the last block: each turn of a call re-reads the earlier
        # turns from cache. Prompts under the model's minimum (512 tokens) just don't cache.
        kw["cache_control"] = {"type": "ephemeral"}
    if tools:
        kw["tools"] = tools
    if "haiku" not in model and not BEDROCK:  # Haiku 5.5 and Bedrock have no server-side fallback
        # on a policy decline the API reruns on a fallback model
        kw.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    resp = (client.beta.messages.parse(output_format=schema, **kw) if schema
            else client.beta.messages.create(**kw))
    u = usage[resp.model]
    u["requests"] += 1
    for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
        u[k] += getattr(resp.usage, k, 0) or 0
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"model declined: {resp.stop_details}")
    if tools:   # the caller runs the tool_use blocks
        return resp
    if schema:
        return resp.parsed_output
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def extract(text, schema, what):
    """Typed facts from a fax or a text. Null means 'not stated', never a guess."""
    system = (f"Extract {what} into the schema. Use only what is explicitly stated. "
              "If something was not clearly stated, use null. Do not infer or assume.")
    return _call(system, [{"role": "user", "content": text}], schema=schema, effort="medium")


def escalation_brief(case_json, reason):
    return _call("You hand a stalled Medicare DME case to a human care advocate. In <= 120 words: "
                 "what happened, where it's stuck, the ONE decision or action needed from them, "
                 "and what the system already tried. Plain text, no preamble.",
                 [{"role": "user", "content": f"Escalation reason: {reason}\n\nCase:\n{case_json}"}],
                 effort="medium")


# ---- patient intake: the agent records facts through tools, a blind reviewer reads the same call ----



def _field_lines(fields=PATIENT_FIELDS):
    return "\n".join(f"- {n}: {f.description}" for n, f in fields.items())



_FORMS = Literal["collected", "declined", "unknown", "callback"]


class _ReviewRow(BaseModel):
    field: str
    status: _FORMS
    text_value: str | None
    int_value: int | None
    bool_value: bool | None
    who: Literal["self", "representative", "wrong_person"] | None
    name: str | None
    relation: str | None
    decision: Literal["yes", "wait"] | None
    waiting_for: str | None
    evidence_kind: Literal["stated", "answered", "confirmed"]
    them_turn: str
    question_turn: str | None
    readback_turn: str | None
    quote: str | None
    said: str | None
    at: str | None
    ask_for: str | None


class _ReviewOut(BaseModel):
    slots: list[_ReviewRow]
    concerns: list[str]
    promises: list[str]


def _intake_goal(ask_only):
    if not ask_only:
        return "collect the details below from the patient, recording each one with the record tool."
    return (f"a short follow-up call. After verifying who you're speaking with, collect ONLY: {', '.join(ask_only)}. "
            "Everything else is already done: don't re-explain the cost or re-ask anything else.")


_LABEL = re.compile(r"^\s*\[T\d+ (?:YOU|AGENT|THEM)\]\s*")
MAX_TOOL_ROUNDS = 8


def intake_call(session, persona, on_line=None):
    """The agent (VOICE_MODEL) records through session tools while it talks to the mocked patient
    (SIM_MODEL). The session decides what is allowed and when the call may end."""
    agent_sys = INTAKE_SYSTEM.format(name=session.patient["name"], fields=_field_lines(),
                                     evidence=EVIDENCE_RULES, scope=INTAKE_SCOPE,
                                     injection=INJECTION_RULE, goal=_intake_goal(session.ask_only))
    return _session_call(session, agent_sys, persona, on_line)


def office_call(session, persona, party, goal, scope, on_line=None):
    """The same recording loop on a call to an organisation: the doctor's office or a supplier (no identity gate)."""
    agent_sys = OFFICE_SYSTEM.format(party=party, fields=_field_lines(session.fields), evidence=EVIDENCE_RULES,
                                     scope=scope, injection=INJECTION_RULE, goal=goal)
    return _session_call(session, agent_sys, persona, on_line)


def _session_call(session, agent_sys, persona, on_line=None):
    them_sys = persona + "\n\nYou are on a phone call. Reply with only what you say out loud, briefly."
    them_msgs = [{"role": "user", "content": "[Your phone rings. Answer it.]"}]
    agent_msgs = []
    waiting = []   # tool_result blocks owed to the model; they ride in the next user message

    def last_id():
        return session.result().transcript[-1][0]

    def user_blocks(extra=None):
        blocks, waiting[:] = list(waiting), []
        return blocks + ([{"type": "text", "text": extra}] if extra else [])

    def spoken(text):   # a line the agent said that the session already stored
        if on_line:
            on_line("agent", text)
        them_msgs.append({"role": "user", "content": text})

    def their_turn():
        theirs = _call(them_sys, them_msgs, model=SIM_MODEL, cache=True)
        tid = session.add_turn("them", theirs)
        if on_line:
            on_line("them", theirs)
        them_msgs.append({"role": "assistant", "content": theirs})
        agent_msgs.append({"role": "user", "content": user_blocks(f"[{tid} THEM] {theirs}")})

    def agent_turn(n):
        for _ in range(MAX_TOOL_ROUNDS):
            # status note goes after the history, so the cached prefix stays the same
            note = [{"role": "system", "content": session.status_note(n)}]
            if waiting:   # results from the previous round go back before the next call
                agent_msgs.append({"role": "user", "content": user_blocks()})
            resp = _call(agent_sys, agent_msgs + note, model=VOICE_MODEL, cache=True,
                         tools=session.tool_specs())
            text = _LABEL.sub("", "".join(b.text for b in resp.content if b.type == "text")).strip()
            agent_msgs.append({"role": "assistant", "content": resp.content})
            line = None
            for b in resp.content:
                if b.type != "tool_use":
                    continue
                if b.name == "readback":
                    line, result = session.readback()
                    if line:
                        result += f' You said it as {last_id()}: "{line}" Wait for their answer.'
                else:
                    result = session.handle(b.name, b.input)
                waiting.append({"type": "tool_result", "tool_use_id": b.id, "content": result})
            if line:   # code spoke the read-back: that is the agent's turn
                return spoken(line)
            if session.end:   # end_call went through; hung_up / voicemail / wrong_person say nothing
                if session.end in ("goodbye", "gate_overridden"):
                    bye = text or "Thank you, goodbye."
                    session.add_turn("agent", bye)
                    spoken(bye)
                return
            if not any(b.type == "tool_use" for b in resp.content):
                text = text or "Sorry, could you say that again?"
                tid = session.add_turn("agent", text)
                agent_msgs[-1] = {"role": "assistant", "content": f"[{tid} YOU] {text}"}
                return spoken(text)
        # too many tool rounds with nothing to say
        if waiting:
            agent_msgs.append({"role": "user", "content": user_blocks()})
        text = "Sorry, could you say that again?"
        agent_msgs.append({"role": "assistant", "content": f"[{session.add_turn('agent', text)} YOU] {text}"})
        spoken(text)

    try:
        for i in range(session.max_turns):
            their_turn()
            if session.end:   # [HANGS UP]
                break
            if i == session.max_turns - 1:
                spoken(session.forced_close())
                their_turn()   # their answer to the read-back
                break
            agent_turn(i + 1)
            if session.end:
                break
    # an API/network failure is a dropped call: it keeps its partial transcript and facts. Anything
    # else (expired credentials, a bug) propagates: retrying the patient wouldn't fix it.
    except anthropic.APIError as e:
        if not session.end:
            session.end = "dropped"
        print(f"intake call dropped: {e!r}", file=sys.stderr)
    return session.result()


def _row_value(r, field, fields=PATIENT_FIELDS):
    t = fields[field].value_type
    if t is str:
        return r.text_value
    if t is int:
        return r.int_value
    if t is bool:
        return r.bool_value
    if t is Identity:
        return r.who and {"who": r.who, "name": r.name, "relation": r.relation}
    return r.decision and {"decision": r.decision, "waiting_for": r.waiting_for}


def review(result, context, fields=PATIENT_FIELDS, scope=INTAKE_SCOPE,
           examples=INTAKE_EXAMPLES):
    """Blind second reader (MODEL): fills the same fields from the transcript alone.
    It never sees result.slots. Evidence goes through the same checks as the agent's."""
    lines = []
    for tid, who, text in result.transcript:
        rb = result.readbacks.get(tid)
        mark = " [READ-BACK spoken by code, contained: " + "; ".join(f"{k}={v}" for k, v in rb.items()) + "]" if rb else ""
        lines.append(f"{tid} {'AGENT' if who == 'agent' else 'THEM'}{mark}: {text}")
    system = REVIEW_SYSTEM.format(fields=_field_lines(fields), evidence=EVIDENCE_RULES,
                                  scope=scope, promises=PROMISES_DEFINITION,
                                  injection=INJECTION_RULE, examples=examples)
    out = _call(system, [{"role": "user", "content": f"Case context:\n{context}\n\nTranscript:\n" + "\n".join(lines)}],
                model=MODEL, schema=_ReviewOut, effort="medium")
    slots = {}
    for r in out.slots:
        if r.field not in fields:
            continue
        ev = {"kind": r.evidence_kind, "them_turn": r.them_turn, "question_turn": r.question_turn,
              "readback_turn": r.readback_turn, "quote": r.quote}
        flat = {"status": r.status, "value": _row_value(r, r.field, fields), "evidence": {k: v for k, v in ev.items() if v is not None},
                "said": r.said, "at": r.at, "ask_for": r.ask_for}
        try:
            slots[r.field] = slot_from_flat({k: v for k, v in flat.items() if v is not None})
        except ValueError:
            pass   # malformed: the same as no evidence found
    checked, rejected = check_slots(slots, result.transcript, result.readbacks, fields)
    return Review(slots={f: checked.get(f) for f in fields},
                        concerns=out.concerns, promises=out.promises, rejected=rejected)
