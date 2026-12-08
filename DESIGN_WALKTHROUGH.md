# Design walkthrough: how a case runs

A guide for walking through the design: the flow from intake to delivery, how each failure in the
brief is handled, and the state each part of the case moves through. Code references point at the
function that does it.

**The core idea:** the engine ([engine.py](engine.py)) is an event queue on a simulated clock
(business hours, Mon–Fri 9–5). Each handler makes a call or checks something, applies a rule, and
schedules what comes next. **Every commitment gets a deadline event, so silence is just a deadline
firing.** A case ends **DELIVERED** or **ESCALATED**, and every escalation has a stable code.

**Where AI sits:** holding phone conversations and turning transcripts and faxes into typed facts.
**Where it's kept out:** every decision. Qualification, order validity, which supplier, cost, and
when to escalate are all rules in [rules.py](rules.py) and [engine.py](engine.py).

---

## 1. The whole flow

```mermaid
flowchart TD
    START([Case opened: referral from intake]) --> PI[Patient intake call]

    PI -->|no answer| PIR{3 attempts?}
    PIR -->|no| PIRetry[Retry in 3h,<br/>different time of day] --> PI
    PIR -->|yes| E1[[ESCALATE patient_unreachable]]
    PI -->|wrong person twice| E1b[[ESCALATE patient_wrong_number]]
    PI -->|fields still open| PICB[Call back next business day,<br/>ask only what's missing] --> PI
    PI -->|MBI or DOB unknown| CHART[PCP office reads it<br/>from the chart]

    PI -->|verified patient| SPLIT{{Two tracks start in parallel}}

    SPLIT -->|zip known| SUP[Supplier track:<br/>call closest first]
    SPLIT -->|patient reached| PCP[Order track:<br/>PCP office call]

    SUP --> Q{rules.qualify}
    Q -->|disqualified| SUP
    Q -->|no answer / incomplete| SUPCB[Callback 1-2h,<br/>keep calling others] --> SUP
    Q -->|qualified / slow| POOL[(1 primary +<br/>2 warm backups)]
    SUP -->|nobody anywhere| E2[[ESCALATE no_supplier]]

    PCP -->|not received| FAX[Fax prefilled order]
    PCP -->|refused| E3[[ESCALATE pcp_refused]]
    FAX --> DUE[Deadline: promised date]
    DUE -->|nothing in inbox| CHASE[Chase call, refax] --> DUE
    DUE -->|signed order arrives| VAL{rules.validate_order}
    VAL -->|missing field/signature| FIX[Fix call, refax] --> DUE
    VAL -->|different item| CORR{Doctor meant it?}
    CORR -->|error| FIX
    CORR -->|intended / unclear| E4[[ESCALATE item_changed]]
    VAL -->|valid| GATE

    POOL --> GATE{Match gate:<br/>valid order + address + MBI<br/>+ supplier + go-ahead}
    GATE -->|patient hold| E5[[ESCALATE patient_hold]]
    GATE -->|passed| HO[Fax signed order,<br/>then hand-off call]

    HO -->|can't find it| HOR[Resend, call back in 3h] --> HO
    HO -->|no date or code yet| HOP[Call back in 3h] --> HO
    HO -->|declined / no stock / wrong code| CAN[Written cancellation] --> NEXT[Next warm backup] --> GATE
    CAN -->|3 hand-offs failed| E6[[ESCALATE handoff_stalled]]
    HO -->|booked| BOOK[Text patient: date + cost rule]

    BOOK --> CONF[Day before: confirm with supplier]
    CONF -->|silent x3| FO[Cancel in writing,<br/>fail over, warn patient] --> GATE
    CONF --> DC[After date: ask patient]
    DC -->|nobody came| FO
    DC -->|no reply x3| E7[[ESCALATE delivery_unconfirmed]]
    DC -->|wrong item / HELP| E8[[ESCALATE delivery_needs_human]]
    DC -->|yes| BILL{Order and billing<br/>code agree?}
    BILL -->|no| E9[[ESCALATE billing_mismatch]]
    BILL -->|yes| DONE([DELIVERED])
```

**Talking points**
- The patient call comes first because the PCP office finds a chart by name and date of birth.
- Suppliers and the PCP run **in parallel**. The order takes days to sign, so sourcing doesn't wait for it.
- The **match gate** is the one place everything has to line up before a referral goes out.

---

## 2. What happens on every call

Every call (patient, PCP, supplier qualify, hand-off) runs the same pipeline
(`Engine.run_call`, [engine.py:127](engine.py:127)).

```mermaid
sequenceDiagram
    participant E as Engine (rules)
    participant A as Agent LLM (Haiku)
    participant S as CallSession (code)
    participant P as Other party (mocked LLM)
    participant R as Blind reviewer (Opus)

    E->>A: goal + fields + what it may disclose
    loop each turn
        P->>A: what they said (T7 THEM)
        A->>S: record(field, value, evidence)
        S-->>A: ok / rejected: quote not in T7, re-ask
        A->>S: readback()
        S->>P: code speaks the read-back
        A->>S: end_call(goodbye)
        S-->>A: refused: still needed zip
    end
    E->>R: full transcript (no agent slots)
    R-->>E: its own reading + evidence
    Note over E: check evidence on both readings<br/>compare field by field<br/>apply_policy picks what the case may use
    E->>E: rules decide next event
```

- **Agent = tools.** It can't write to the case directly. `record` is checked immediately for format
  and evidence (the quote must be in their turn), so a bad value is re-asked while the person is
  still on the line. Code speaks the read-back, so the values can't be misstated.
- **Goodbye gate.** `end_call` is refused while a required field has no slot, a read-back is
  unanswered, or a nudge is open. The call still ends on hang-up, the turn limit, 3 refusals in a row,
  or a dropped connection.
- **Blind reviewer = structured output.** It gets the full transcript in one request, never the
  agent's slots, and its evidence goes through the same checks.
- **Policy** ([policy.py](policy.py)):
  - A value is used only when both readings agree.
  - A "no" from either side is final for veto fields (`order_status=refused`, supplier yes/no flags).
  - Identity takes the less trusting reading.
  - A "wait" from either side holds the go-ahead.

---

## 3. State machines

### 3.1 Patient intake

```mermaid
stateDiagram-v2
    [*] --> Calling
    Calling --> NoAnswer: didn't pick up
    NoAnswer --> Calling: retry in 3h (attempt < 3)
    NoAnswer --> Escalated: patient_unreachable

    Calling --> WrongPerson: wrong number
    WrongPerson --> Calling: try once more tomorrow
    WrongPerson --> Escalated: twice

    Calling --> RepUnverified: representative not on file
    RepUnverified --> Calling: human checks rep, call back

    Calling --> Verified: patient or authorised rep
    Verified --> Gaps: fields open / no go-ahead
    Gaps --> Calling: next day, ask only those
    Gaps --> Escalated: still open after 3 calls
    Verified --> Complete: all known (some via chart)
    Verified --> Hold: patient says wait

    Hold --> Escalated: at match gate, patient_hold
    Complete --> [*]
```

The patient track is never the only thing running: once the zip is known, supplier calls start,
and once a verified person answers, the PCP chase starts.

### 3.2 Supplier

```mermaid
stateDiagram-v2
    [*] --> calling: next on distance-ranked list
    calling --> callback: no answer / incomplete answers
    callback --> calling: 1-2h later (attempt < 3)
    callback --> unreachable: no answer x3
    calling --> incomplete: still incomplete on 3rd call

    calling --> disqualified: not taking Medicare / no assignment / no stock / outside area / more than 14 days
    calling --> slow: 8-14 days
    calling --> qualified: 7 days or less

    qualified --> handoff_pending: picked as primary, referral faxed
    slow --> handoff_pending: only if nobody faster exists
    handoff_pending --> handoff_pending: can't find it / no date yet (call back 3h)
    handoff_pending --> committed: booked with code + date
    handoff_pending --> failed_handoff: declined / no stock / wrong code (written cancellation)
    handoff_pending --> slow: quote got slower

    committed --> cancelled: silent before delivery / didn't deliver (written cancellation)
    committed --> [*]: delivered
```

**Search rules**
- Call closest first within 10 mi. Stop at **1 primary + 2 warm backups**.
- If nobody within 10 mi can serve them, widen to everyone. If still nothing fast, use a slow
  supplier (patient told first). If nothing at all, escalate `no_supplier`.
- Hand-off re-confirms stock, assignment, code and date, because a backup's answers may be days old.
- 3 suppliers that took the order and then fell through → `handoff_stalled`: the same failure
  everywhere isn't a supplier problem.

### 3.3 Signed order (PCP)

```mermaid
stateDiagram-v2
    [*] --> not_requested
    not_requested --> requesting: verified patient reached
    requesting --> awaiting_signature: first call, prefilled order faxed (or "we have it")
    requesting --> Escalated: office refused (pcp_refused)

    awaiting_signature --> awaiting_signature: deadline, inbox empty, chase call + refax
    awaiting_signature --> checking: signed fax arrives

    checking --> awaiting_signature: missing field or signature (fix call)
    checking --> correction: different item on the order
    correction --> awaiting_signature: office says it was an error
    correction --> Escalated: intended or unclear (item_changed)
    checking --> Escalated: still wrong after 2 corrections (order_stalled)
    checking --> valid: all elements present, item matches

    valid --> [*]
```

Reading the fax: the LLM extracts each field **with the exact text it came from**.
`check_document` drops any field whose quote isn't in the fax or doesn't carry the value, then
`validate_order` checks the Standard Written Order elements and that the item matches.

### 3.4 Commitment (hand-off to delivery)

```mermaid
stateDiagram-v2
    [*] --> none
    none --> handoff: match gate passed
    handoff --> referral_sent: they haven't decided
    handoff --> referral_accepted: took it, no code/date yet
    referral_sent --> handoff: call back 3h
    referral_accepted --> handoff: call back 3h
    handoff --> none: failed, cancel, next backup
    handoff --> booked: code + delivery date

    booked --> none: silent on confirmation x3, fail over
    booked --> delivery_check: delivery date passes
    delivery_check --> delivery_check: no reply (ask next day)
    delivery_check --> none: "nobody came", fail over
    delivery_check --> Escalated: wrong item / HELP / no reply x3 / billing mismatch
    delivery_check --> delivered: patient says yes + order matches billing
    delivered --> [*]
```

**Every referral we walk away from gets a written cancellation**, so a dropped supplier can't
deliver and bill a second chair. On failover the patient is texted not to accept a delivery from
the old supplier.

---

## 4. Failure modes from the brief

| Brief | Seeded in the demo | What the system does |
|---|---|---|
| **Supplier can't serve her** | Halsted (not taking patients), Lincoln Park (no K0001), Northside (no assignment) | Disqualify with a reason, next on the list; widen the radius; slow fallback; `no_supplier` |
| **Supplier says yes, then goes silent** | Lakeshore commits, then never answers | Day-before confirmation ×3 → written cancellation → fail over to Belmont, patient warned |
| **Request falls in a hole** | First fax to the PCP lost | Deadline on the promised date → chase call, confirm the fax number, refax, new deadline |
| **Order is wrong** | Signed order comes back K0003 | `validate_order` fails → correction call asks *whether the doctor meant it*; an error is refaxed, intent escalates |
| **Patient goes quiet** | First intake call unanswered | Retry at a different time; escalate after 3. On delivery, no reply is never a yes |
| *Vague commitment* | "Scheduling will call you" | Referral, code and date are 3 separate promises; no patient text until all 3; follow-up call |

## 5. Escalation codes

When a person is needed, the case stops and the LLM writes a 120-word hand-off note: what happened,
where it's stuck, and the one decision needed.

| Code | Trigger |
|---|---|
| `patient_unreachable` | No answer after 3 attempts |
| `patient_wrong_number` | Number reached someone else twice |
| `patient_info_missing` | Fields still open after 3 calls (chart didn't have them either) |
| `patient_concern` / `pcp_concern` / `supplier_concern` | A safety or order issue raised on a call |
| `patient_hold` | Ready to send, but the patient asked us to wait |
| `zip_not_covered` | Patient zip outside the distance table |
| `pcp_refused` | Office won't sign |
| `item_changed` | Doctor meant a different item |
| `order_stalled` | No valid order after 2 corrections / ~4 PCP calls |
| `no_supplier` | Every supplier called, none can serve |
| `handoff_stalled` | 3 suppliers took the order and fell through |
| `delivery_unconfirmed` | Patient didn't answer about delivery 3 times |
| `delivery_needs_human` | Wrong item, HELP, or an unclear reply |
| `billing_mismatch` | Delivered, but order and billing code disagree |

Non-blocking work (cost-share explanation, promises the agent made, checking a representative)
becomes a **human task** while the case keeps moving.

## 6. Thresholds (one constant each, in [rules.py](rules.py))

| Constant | Value | Meaning |
|---|---|---|
| `MAX_MILES` | 10 | First-pass radius, widened only if nobody inside can serve |
| `MAX_DELIVERY_DAYS` | 7 | Slower = `slow` fallback |
| `MAX_WAIT_DAYS` | 14 | Hard ceiling unless the patient agrees |
| `QUALIFIED_TARGET` | 3 | 1 primary + 2 warm backups |
| `MAX_CALL_ATTEMPTS` | 3 | Per party, per purpose |
| `MAX_FAILED_HANDOFFS` | 3 | Then `handoff_stalled` |
