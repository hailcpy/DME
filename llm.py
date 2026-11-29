"""Where the AI sits. Every Claude call in the running system goes through here.

AI does four jobs, all at the language boundary:
  1. hold a phone conversation toward a narrow goal   (phone_call)
  2. turn a transcript or faxed document into typed facts (extract)
  3. draft a patient text from facts it is given       (patient_sms)
  4. write the hand-off note when a human is needed    (escalation_brief)
It never decides state, cost, qualification or validity: rules.py does.
"""
import os
from collections import Counter, defaultdict

import anthropic
from pydantic import BaseModel

from rules import patient_cost, sms_draft_ok

client = anthropic.Anthropic()
MODEL = os.environ.get("DME_MODEL", "claude-opus-5-5")
# our side of each call: the talker needs latency more than depth. Facts are pulled out
# afterwards by MODEL (extract), so a lighter talker doesn't decide anything.
VOICE_MODEL = os.environ.get("DME_VOICE_MODEL", "claude-haiku-5-5")
# plays the mocked supplier/PCP/patient. Not Opus: it only has to stay in character, and it's
# the mock, not the product. Sonnet keeps to the hidden facts more reliably than Haiku.
SIM_MODEL = os.environ.get("DME_SIM_MODEL", "claude-sonnet-5-5")
MAX_AGENT_TURNS = 8
usage = defaultdict(Counter)   # model -> requests and tokens, for the run report


def _call(system, messages, *, model=MODEL, schema=None, effort="low", cache=False):
    kw = dict(model=model, max_tokens=16000, system=system, messages=messages,
              output_config={"effort": effort})
    if cache:   # only multi-turn calls: a one-shot request would pay for a write nobody reads
        # auto-caches up to the last block: each turn of a call re-reads the earlier
        # turns from cache. Prompts under the model's minimum (512 tokens) just don't cache.
        kw["cache_control"] = {"type": "ephemeral"}
    if "haiku" not in model:  # Haiku 5.5 has no server-side fallback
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
    if schema:
        return resp.parsed_output
    return "".join(b.text for b in resp.content if b.type == "text").strip()


class _Turn(BaseModel):
    say: str
    end_call: bool


AGENT_SYSTEM = """You are an automated care-coordination assistant placing a phone call on behalf \
of a Medicare patient's care team. Say early that you are an automated assistant and that the call
is recorded (Illinois requires every party's consent to record a call).

Goal of this call:
{goal}

Facts you may share (share nothing else about the patient):
{facts}

Rules:
- Phone register: one or two short sentences per turn.
- Never invent facts. If asked something not in your facts, say the care team will follow up.
- Don't answer clinical questions; say a clinician will follow up.
- Before ending, read back what you heard (names, numbers, dates).
- Never ask a question on your goodbye turn. If you need an answer, ask it and wait for it.
- Set end_call=true on your goodbye turn, or right away if you reach voicemail or a wrong number."""

LAST_TURN = ("This is your last turn on this call. Close it now: read back every detail you "
             "captured (names, numbers, dates, yes/no answers), say plainly what is still open "
             "and that the care team will follow up on it, say goodbye, and set end_call=true.")


def phone_call(goal, facts, persona, on_line=None, max_turns=MAX_AGENT_TURNS):
    """Agent (VOICE_MODEL) talks to a simulated counterpart (SIM_MODEL, persona from world.py).
    Returns the transcript as a list of (speaker, text)."""
    agent_sys = AGENT_SYSTEM.format(goal=goal, facts=facts)
    them_sys = persona + "\n\nYou are on a phone call. Reply with only what you say out loud, briefly."
    them_msgs = [{"role": "user", "content": "[Your phone rings. Answer it.]"}]
    agent_msgs, transcript = [], []

    def say(who, text):
        transcript.append((who, text))
        if on_line:
            on_line(who, text)

    def their_turn():
        theirs = _call(them_sys, them_msgs, model=SIM_MODEL, cache=True)
        say("them", theirs)
        them_msgs.append({"role": "assistant", "content": theirs})
        agent_msgs.append({"role": "user", "content": theirs})

    for i in range(max_turns):
        their_turn()
        last = i == max_turns - 1
        # operator-channel nudge after the history, so the cached prefix stays intact
        nudge = [{"role": "system", "content": LAST_TURN}] if last else []
        turn = _call(agent_sys, agent_msgs + nudge, model=VOICE_MODEL, schema=_Turn, cache=True)
        say("agent", turn.say)
        agent_msgs.append({"role": "assistant", "content": turn.say})
        them_msgs.append({"role": "user", "content": turn.say})
        if turn.end_call:
            break
    if last:
        their_turn()  # their answer to the read-back: a correction here reaches extraction
    return transcript


def extract(text, schema, what):
    """Typed facts from a transcript or document. Null means 'not stated', never a guess."""
    system = (f"Extract {what} into the schema. Use only what is explicitly stated. "
              "If something was not clearly stated, use null. Do not infer or assume. "
              "Set needs_human=true only for a patient- or order-level issue a person must "
              "review: clinical questions, the prescriber questioning or disagreeing with the "
              "order, a change in the patient's needs, complaints, or anything with "
              "patient-safety impact. An error the other party agrees to correct (re-signing or "
              "refaxing a corrected order) is the routine path, not needs_human. "
              "Worry or questions about cost are not needs_human; a cost field captures that "
              "where the schema has one. A request for information or paperwork the care team "
              "can send (a date of birth, a diagnosis, a form, a fax number) is a follow-up, "
              "not needs_human. Test: if calling a different supplier would fix it, "
              "it is not needs_human. A party being unable or unwilling to do something, a "
              "backorder, or a supplier offering a substitute item is not needs_human: only the "
              "ordered item is sourced, so record whether the ordered item itself is in stock.")
    return _call(system, [{"role": "user", "content": text}], schema=schema, effort="medium")


def as_text(transcript):
    return "\n".join(f"{'AGENT' if w == 'agent' else 'OTHER PARTY'}: {t}" for w, t in transcript)


def patient_sms(facts, fallback, with_cost=False):
    """LLM drafts the logistics; a guard rejects any money talk in the draft. What she owes
    is never LLM-phrased: the rules.py sentence is appended verbatim."""
    draft = _call("Write one plain-language SMS (<= 200 chars) to an older Medicare patient "
                  "from their care team. Use only the facts given. No medical advice. Do not "
                  "mention cost, payment, coverage or billing; that is added separately.",
                  [{"role": "user", "content": facts}])
    note = None
    if not sms_draft_ok(draft):
        draft, note = fallback, "guard: draft rejected, template used"
    return (draft + " " + patient_cost() if with_cost else draft), note


def escalation_brief(case_json, reason):
    return _call("You hand a stalled Medicare DME case to a human care advocate. In <= 120 words: "
                 "what happened, where it's stuck, the ONE decision or action needed from them, "
                 "and what the system already tried. Plain text, no preamble.",
                 [{"role": "user", "content": f"Escalation reason: {reason}\n\nCase:\n{case_json}"}],
                 effort="medium")
