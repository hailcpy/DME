# DME back-end coordination prototype

Works a Medicare DME case end to end with no care advocate: patient intake gaps, PCP order
chase, supplier sourcing, the match gate, hand-off, delivery, and claim-readiness. It stops and
hands off to a human only when a rule says it has to. The demo runs the brief's case (Eleanor,
standard manual wheelchair, K0001).

**Nothing in the engine or rules is wheelchair- or Eleanor-specific.** The case comes in as
`REFERRAL` in `run.py` (patient, PCP, item as a HCPCS code). Every call goal, text, order
template and rule reads the item from it. `rules.CATALOG` maps codes to what they are, and the
order check compares against it, so a CPAP case is a different `REFERRAL["item"]`. What *is*
Eleanor-specific is `world.py`, the mocked world seeded for her case. Not built: per-item extra
paperwork (CPAP sleep study, oxygen blood-gas test, power-chair prior auth).

## Run

Needs [uv](https://docs.astral.sh/uv/) and an Anthropic API key. Copy `.env.example` to
`.env` and put the key there (`.env` is git-ignored):

```bash
cp .env.example .env
```

To use an existing AWS profile with Bedrock, set these in `.env` instead of an Anthropic key:

```dotenv
DME_PROVIDER=bedrock
BEDROCK_AWS_REGION=us-west-2
BEDROCK_AWS_PROFILE=development
```

Choose a region where your account can use the configured models. Remove any old
`BEDROCK_AWS_ACCESS_KEY_ID`, `BEDROCK_AWS_SECRET_ACCESS_KEY`, and
`BEDROCK_AWS_SESSION_TOKEN` values when using a profile. Verify your login with
`aws sts get-caller-identity --profile development`; if it has expired, log in again
using the method configured for that profile (for IAM Identity Center, `aws sso login --profile development`).
The Bedrock Runtime uses US cross-region inference profiles by default. Set
`BEDROCK_INFERENCE_PREFIX` to a supported geography such as `eu`, or `global`, when appropriate;
you can also supply a complete inference profile ID in the model overrides.

```bash
uv run --env-file .env run.py                          # default: every failure mode, ends DELIVERED
```

```bash
uv run --env-file .env run.py --scenario pcp_refuses   # Dr. Chen won't sign yet, ends ESCALATED with a hand-off note
```

```bash
uv run --env-file .env run.py --scenario pcp_changes_item   # Dr. Chen meant K0003: ESCALATED, no override
```

```bash
uv run --env-file .env run.py --scenario patient_waits   # Eleanor wants a cost call first: ESCALATED before any referral goes out
```

```bash
uv run --with pydantic test_rules.py   # deterministic rule checks, no key needed
uv run --with pydantic test_facts.py   # call fact checks: evidence, fields, gates, compare, policy, fax quotes
uv run test_engine_offline.py          # whole cases through the engine with scripted fakes, no key
```

`test_engine_offline.py` tests the engine's decisions given what the calls established, including
the agent and the reviewer disagreeing in each direction. It does not test whether an LLM reads a
call correctly: its fakes return the truth `world.py` wrote next to each persona.

```bash
uv run --env-file .env test_review.py  # the call reviewer (patient, PCP, supplier) on dev and held-out cases, live calls
```

Every run ends with a run report: PASS/FAIL against what the scenario must end in (`EXPECT` in
`run.py`: an outcome and, for escalations, a code), plus calls by party, no-answers, supplier outcomes, human tasks, calls that hit the turn limit, and LLM requests and tokens per model (uncached input, cache writes, cache reads, output). A FAIL exits 1.

`test_review.py` replays the cases in `regression/*.json` (the supplier ones include real calls that
once read wrong) and checks only the fields that mattered, 3 runs per case. Add a case whenever a
live run gets a fact wrong.

`sample_run.json` is a complete live run of the default scenario (DELIVERED after 14 calls),
for reading the timeline and transcripts without spending a run.

`-q` hides call transcripts. The full case state (timeline, transcripts, supplier statuses)
is written to `case.json` (overwritten each run) and kept in `runs/<time>-<scenario>.json`. Simulated time runs on a fake clock in business hours, so
10 simulated days take as long as the calls do. The default run takes 10-20 minutes: it plays
every failure mode as a full LLM-vs-LLM conversation (about 16 calls, ~170 LLM requests, one
after another). `DME_SIM_MODEL=claude-haiku-5-5` makes it faster; `pcp_refuses` and
`patient_waits` end within a few calls.

Models (override in `.env`): `DME_VOICE_MODEL` (default `claude-haiku-5-5`) is our side of
each call, where speed matters more than depth. `DME_MODEL` (default `claude-opus-5-5`) does
everything that decides facts: the call review, fax extraction, the escalation note. `DME_SIM_MODEL`
(default `claude-sonnet-5-5`) plays the mocked people: it only has to stay in character, so it
isn't Opus. Set it to `claude-haiku-5-5` for a faster, cheaper demo run. Only phone calls use
prompt caching (each turn re-reads the earlier ones); one-shot calls like the review don't,
since a cache write that nobody reads costs more than no cache.

## How it's wired

```
run.py       runs a scenario, says PASS/FAIL against what it must end in, prints the run report
engine.py    case engine: event queue + simulated clock; handlers; every commitment gets a deadline event
rules.py     deterministic: item catalog, supplier ranking, qualification, order validation, match gate, cost, thresholds
session.py   the live call: the agent's tools (record, readback, concern...), identity gate, re-asks, goodbye gate
fields.py    what each call records: field descriptions, format checks, evidence needed, how readings merge
evidence.py  typed values, evidence and slots; exact checks: a call quote is in their turn; a fax quote is in the fax and carries its value
policy.py    agent vs blind reviewer: compare, policy for what the case may use, merge across calls
llm.py       the only place Claude is called: phone conversations, the call review, fax extraction, escalation note
prompts.py   every prompt the agent and the reviewer see (shared scopes and examples)
world.py     MOCK: who picks up, LLM personas for supplier/PCP/patient, fax machine, delivery
```

Each timeline line is tagged `[rule]`, `[AI]` or `[mock]`, so you can see which layer did what.

**Where AI sits:** holding the phone conversation; turning a transcript or faxed order into
typed facts (structured output, `null` = not stated); drafting patient texts; writing the
hand-off note for a human.

**Where it's kept out:** state transitions, whether a supplier qualifies, whether an order is
billable, what the patient owes, which supplier is primary, and when to escalate. The LLM can
set `needs_human`; a rule decides what happens next. Patient texts are code
templates, not LLM drafts, and the cost sentence is appended verbatim from `rules.py`.
The prefilled order is a template, not generated text.

## What the default scenario exercises

| Failure from the brief | Seeded in `world.py` | What the system does |
|---|---|---|
| Patient goes quiet | first intake call unanswered | retries 3h later at a different time of day; escalates after 3 |
| Supplier can't serve her | Halsted (not taking patients), Lincoln Park (no K0001), Northside (no assignment) | disqualifies with a reason, moves down the distance-ranked list |
| No answer | Lakeshore, first qualification call | schedules a callback, keeps calling others meanwhile |
| Request falls in a hole | first fax to the PCP is lost | deadline fires, chase call gets a name, refax, new deadline |
| Order is wrong | signed order comes back as K0003 | validation fails, correction call, refax, re-validate |
| Supplier says yes, then goes silent | Lakeshore commits, then never answers confirmation | 3 missed confirmations -> written cancellation (no second chair or claim), fail over to warm backup Belmont, patient told not to accept a Lakeshore chair |
| "We'll take it; scheduling will call you" | Belmont's first hand-off gives no date or billing code | referral, billing code and delivery date (or a firm window) are 3 separate promises; no patient text until all 3, follow-up call, fail over after 3 |
| Order says a different item | `pcp_changes_item`: Dr. Chen meant K0003 | correction call asks *whether it was intended*; prescriber intent wins, so it escalates instead of pushing K0001 |

Also enforced: the order's *description* must name the case's item (CMS accepts a
description without a code, so "walker" + K0001 fails); "we have it, signing today" gets no
duplicate fax and a same-day check; the fax mock drops anything sent to the wrong number; a
patient who doesn't follow the cost share gets a care-advocate task without blocking logistics;
anything the agent promises on a call ("the care team will follow up about cost") is listed
by the blind reviewer from the whole call (one list, so nothing twice) and becomes a task for a person, so no promise is left unkept (a
supplier's are held until it's the supplier we use, so promises to dropped suppliers don't
pile up); a hand-off "yes, pending verification" stays pending and gets a follow-up call
instead of dropping the supplier;
the delivery claim check escalates on a mismatch instead of closing the case.
Intake ends by asking the patient plainly whether we can send the order to a supplier now. A
"no" or "I'd like to talk to someone first" puts a hold on the case: sourcing continues, but no referral goes out until a person clears it. Every
referral we walk away from (too slow now, wrong billing code, declined, gone silent) gets a
written cancellation, so a dropped supplier can't deliver and bill a second chair. A supplier
that can't find the referral gets it resent, and the next call confirms it arrived. An order
missing only a signature or field gets a "please complete and sign" call; only a different
item asks whether the prescriber meant it. Supplier calls start as soon as the patient's zip is
known; the hand-off waits for the address and MBI. The patient call comes first: the PCP office finds a chart by name and date of birth, so the
order chase starts once she's been reached. A request for information we can send (a date of
birth, a diagnosis, a form) becomes a follow-up task, not an escalation. The signed order is faxed before the hand-off call, so the supplier has it in hand when
asked for a date. If 3 suppliers take the order and then fall through, the case escalates
(`handoff_stalled`) instead of working through the whole directory: the same failure everywhere
isn't a supplier problem. Every escalation carries a stable code
(`pcp_refused`, `item_changed`, `patient_hold`, ...), and the run report checks that code.

## Assumptions the brief leaves open

Each one is a single constant or rule, so changing a policy means changing one line.

- **Distance and speed are soft limits.** Suppliers are called closest first, within 10 mi
  (`MAX_MILES`). The radius widens only if nobody inside it can serve her. A supplier slower
  than 7 days (`MAX_DELIVERY_DAYS`) is kept as a `slow` fallback, used only if nobody faster
  exists anywhere, and Eleanor is told about the longer wait first. Past 14 days
  (`MAX_WAIT_DAYS`) is a hard ceiling: such a supplier is used only if a person asks Eleanor and
  she agrees. A patient preference ("I'd rather wait for X") would override all of these.
- **Warm backups go stale.** A backup's answers can be days old by the time we need it, so
  the hand-off call re-confirms stock, assignment, billing code and a booked date. Any "no"
  moves to the next backup. A quote that got slower moves that supplier to the slow fallbacks.
- **A firm window counts as booked.** Suppliers often commit to "within 2 business days" and
  set the exact day with the patient after their own eligibility check. That counts as the
  delivery promise, with a deliver-by date; the day-before confirmation and asking the patient
  whether it arrived catch a supplier that misses it. The patient hears "by Wednesday", not
  "on Wednesday". "Someone will call you" with no timeframe stays pending.
- **Assignment is required.** A non-participating supplier can charge her more than 20%, so it
  is ruled out the same as one not taking Medicare patients: one `serves_medicare` field, either
  "no" disqualifies. If every supplier is ruled out, the case escalates with the call
  transcripts, and a person decides what to offer her.
- **Who we are on the phone:** the referral carries a care-team callback name, phone and fax
  (mock 555 numbers), given out on every call when someone asks who to call back or where to
  send things. It reaches the humans on the care team; inbound calls to the agent aren't
  built. The agent says it is automated and that the call is recorded (Illinois needs every
  party's consent). On the hand-off it may book delivery itself: the earliest weekday offered,
  in the window the patient said suits her.
- **Contact:** her phone number comes with the referral (we're told to reach her). Texts go
  out only after she agrees to them on the intake call; otherwise updates go by phone. Intake
  answers merge across calls, so a retry never erases an earlier answer.
- **Whose problem is it?** A supplier that can't or won't serve her fails qualification or
  hand-off, and the next supplier is tried. A patient- or order-level concern raised on any
  call (her needs changed, the prescriber should review) escalates instead, because switching
  suppliers wouldn't fix it.
- **Delivered means Eleanor says so.** No reply is not a yes: she is asked again the next day,
  and the case escalates after 3 tries. "Nobody came" fails over to the next supplier. A wrong
  chair, a HELP or an unclear reply goes to a person. The claim itself is the supplier's and
  rests on their proof of delivery, which we request but can't see, so the case ends at
  "order and billing agree", not "claim paid".
- **Unknown zip:** zip-to-distance is a lookup table covering the directory's zips; any other zip
  escalates. A geocoder removes this.

## Mocked vs real

Real: every Claude call (both sides of each conversation, extraction, drafting).
Mocked: telephony (calls are text between two LLMs), fax in/out, delivery confirmation, the
patient's SMS replies, and zip-to-distance (lookup table). The patient is told the
conditional rule (20% after the $283 2026 Part B deductible, assignment caps the charge), not a
dollar total: that needs the DMEPOS fee schedule and her remaining deductible, which we don't have.
