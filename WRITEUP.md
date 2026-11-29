# DME back-end coordination: writeup

## Sequencing

Before writing code I had Claude lay out four designs:
- a deterministic state machine with the LLM at the edges;
- one agent with tools that decides each next step;
- one agent per party over a shared case board;
- a co-pilot where a human approves every action.

I picked the state machine. The brief cares most about where AI sits and where it's kept out,
and a state machine makes that line visible: every failure mode is a tested branch, and "why
did it escalate?" is answered by a rule. A tool-using agent is faster to build and copes better
with surprises. But it decides differently on each run, can forget a follow-up, and can't be
shown never to bill a mismatched code. The co-pilot became the rollout plan (see What's next).

I built the loop end to end, deepest on the supplier track, which is the most phone-heavy and
has the most failure modes. The brief's five failure modes were the acceptance tests.
1. **The case engine:**
   - an event queue on a fake clock;
   - three tracks (patient, PCP order, suppliers) and a match gate that joins them;
   - escalation rules.

   Every promise someone makes becomes a deadline event, so silence is just a deadline firing.
2. **The supplier loop:**
   - rank the directory by distance;
   - calls with an LLM on both sides, each supplier an LLM with a hidden persona (not taking
     patients, out of stock, says yes and then goes silent, ...);
   - extraction, qualification rules, two warm backups.
3. **The order track:** a prefilled order, PCP calls, rule checks on the returned fax, and
   corrections.
4. **Patient calls, texts and escalation notes.**
5. **Live runs, then fixes.** Real runs found what the design missed:
   - a patient's worry about cost escalated the case;
   - "accepted, pending insurance verification" was read as a no;
   - follow-up tasks piled up for suppliers we had dropped;
   - two referrals could be live at once.

   Each wrong fact a run extracted became a regression case.

## Technology & architecture

**Stack.** Python and Pydantic, because that's what I know best. Pydantic also fits the job:
the same models are the schema the LLM fills and the input the rules read, so the line between
AI and rules is one set of typed classes. I used the Anthropic API because I had a key, and its
structured outputs parse straight into those models. There's no agent framework, since the
control flow is the part kept away from the LLM. In production I'd keep Python, Pydantic and
Claude, and move the engine to a durable workflow engine (Temporal or similar), calls to Twilio
with a realtime voice model, and the case to Postgres.

**How it's wired.** Every step works the same way:
1. A handler places a call.
2. An LLM extracts the transcript into a schema.
3. A rule in `rules.py` decides.
4. The handler schedules the next event.

A valid order plus a qualified supplier opens the match gate. The hand-off call must secure
three separate promises: the referral is taken, the billing code, and a booked date or firm window
("within 2 business days", checked against a deliver-by deadline). Then the
supplier confirms the day before, and the patient confirms delivery. Each escalation carries a
stable code (`pcp_refused`, `item_changed`, ...) and an LLM-written note for the person.

**Where AI sits:** the conversation, turning transcripts and faxes into typed facts (`null`
means "not stated"), texts, and escalation notes. **Kept out:** every state change, whether a
supplier qualifies or an order is billable, which supplier is primary, and when to escalate. The
cost sentence is fixed text, and the order is a template. The LLM can flag `needs_human`, and a
rule decides what happens next.

**Models, per job:**
- Haiku 5.5 talks, where latency matters.
- Opus 5.5 extracts, because those facts drive state changes. The regression set is how a
  cheaper model would be tested.
- Sonnet 5.5 plays the mocked people.

**Mocked:** telephony (calls are text between two LLMs), fax, delivery, the patient's SMS
replies, and zip-to-distance. Every LLM call is real.

## Cut list

- **Real voice.** Turns return `{say, end_call}` as structured output, which blocks streaming.
  Production streams text into text-to-speech, and hanging up becomes an `end_call` tool. The
  extraction and rules don't change.
- **Persistence.** The case lives in memory and in `case.json`. A crash loses every pending
  deadline.
- **Many cases at once, inbound calls, dropped calls and API errors mid-call.**
- **Checks and data:**
  - ID checks: NPI check digit, PECOS enrollment, MBI format;
  - a dollar estimate of her 20%;
  - per-item paperwork (CPAP, oxygen, power chairs);
  - a geocoder.
- **A task inbox for humans,** and compliance for real PHI (a BAA with the model provider,
  access control).

## What's next

**1 day:** make what exists trustworthy.
1. Run each scenario 10 times and report the share that reaches its expected outcome. One
   passing run proves little.
2. Grow the extraction regression set from `runs/`.
3. Seed the two paths that today only happen when the LLM improvises: a supplier losing the
   referral, and an order missing a signature.

**2 weeks,** in order:
1. **Durability.** Postgres tables:
   - `cases`;
   - `events`, the queue, so a restart replays what isn't done;
   - `calls`, transcripts plus facts, so extraction can be re-run.

   The engine runs as a worker on real time, across many cases. An overnight case has to
   survive a restart before anything else matters.
2. **A human inbox:** escalations with their code and note, tasks, clearing a hold, resuming
   the case.
3. **Real voice, with autonomy earned per action.** Start with supplier calls: no PHI, fixed
   questions, easy to check. A person approves each outbound action at first, and approval is
   dropped one action type at a time as its accuracy is measured.
4. **Prompt versioning as a gate.** Store a version with each extraction. A change must pass
   the regression set, and stored transcripts are re-extracted and diffed before switching.
5. **Compliance:** a BAA, recording consent, and TCPA records for texts.

The order follows risk: the case must survive, humans must see what comes back to them, and
only then does the agent go on a real phone line, starting with the lowest-stakes calls.
