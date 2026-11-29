"""Checks for the deterministic core (no API key needed): uv run --with pydantic test_rules.py"""
from rules import (MAX_MILES, DeliveryReply, HandoffCall, SignedOrder, SupplierCall,
                   delivery_outcome, handoff_outcome,
                   load_suppliers, miles, patient_cost, pick_primary, qualify, rank_suppliers,
                   sms_draft_ok, validate_order)

PATIENT = {"name": "Eleanor Martinez", "mbi": "1EG4-TE5-MK72"}


def sc(**kw):
    base = dict(serves_medicare=True, item_in_stock=True, serves_patient_zip=True,
                earliest_delivery_days=3, contact_name=None,
                followups_promised=[], needs_human=False, needs_human_reason=None)
    return SupplierCall(**{**base, **kw})


def order(**kw):
    base = dict(patient_name="Eleanor Martinez", mbi="1EG4TE5MK72", order_date="12/02/2026",
                item_description="Standard manual wheelchair",
                described_item="K0001", hcpcs_code="K0001", quantity=1,
                practitioner_name="Sarah Chen, MD", practitioner_npi="1457389026",
                signature_present=True)
    return SignedOrder(**{**base, **kw})


ranked = rank_suppliers(load_suppliers(), "60657")
assert ranked[0]["supplier_name"] == "Halsted Home Health Supply"   # same zip
niles = next(s for s in ranked if s["supplier_name"] == "Midwest Mobility Solutions")
assert miles("60657", niles["zip"]) > MAX_MILES            # kept, but only called if nobody nearer can serve

assert qualify(sc())[0] == "qualified"
assert qualify(sc(serves_medicare=False))[0] == "disqualified"
assert qualify(sc(item_in_stock=False))[0] == "disqualified"
assert qualify(sc(earliest_delivery_days=10))[0] == "slow"       # fallback, not ruled out
assert qualify(sc(earliest_delivery_days=21))[0] == "disqualified"  # past the ceiling: ask her
assert qualify(sc(serves_patient_zip=None))[0] == "incomplete"   # unknown != yes

assert pick_primary([{"delivery_days": 3, "miles": 1}, {"delivery_days": 2, "miles": 5}])["delivery_days"] == 2

V = lambda o, item="K0001": validate_order(o, PATIENT, item)
assert V(order()) == []
assert any("K0003" in p for p in V(order(hcpcs_code="K0003")))
assert V(order(signature_present=False)) == ["practitioner signature missing"]
assert V(order(mbi="9XX9-XX9-XX99")) == ["MBI doesn't match patient record"]
# CMS: patient name OR MBI, practitioner name OR NPI
assert V(order(mbi=None)) == [] and V(order(practitioner_npi=None)) == []
assert V(order(mbi=None, patient_name=None)) == ["missing patient name and MBI (needs one)"]

# description is what CMS needs; it must match, and a code (if any) must agree with it
assert V(order(hcpcs_code=None)) == []
assert V(order(item_description="Walker", described_item="E0135"))
assert V(order(item_description="Walker", described_item="E0135", hcpcs_code=None))
# nothing is wheelchair-specific: the same rules check a CPAP case
cpap = order(item_description="CPAP device", described_item="E0601", hcpcs_code="E0601")
assert V(cpap, "E0601") == [] and V(cpap)   # right for a CPAP case, wrong for a K0001 case

assert "20%" in patient_cost() and "$283" in patient_cost()
assert sms_draft_ok("Your wheelchair from Belmont is booked for Thursday, December 10.")
assert not sms_draft_ok("Medicare covers 100%. Your monthly payment is $283.00.")
assert not sms_draft_ok("Good news, the chair is free for you!")
print("rules: all checks pass")

dr = lambda **kw: DeliveryReply(**{**dict(received=True, item_looks_right=True, wants_help=False), **kw})
assert delivery_outcome(None) == "no_reply"
assert delivery_outcome(dr()) == "confirmed"
assert delivery_outcome(dr(received=False)) == "not_delivered"
assert delivery_outcome(dr(item_looks_right=False)) == "needs_human"   # wrong chair
assert delivery_outcome(dr(wants_help=True)) == "needs_human"          # replied HELP
assert delivery_outcome(dr(received=None)) == "needs_human"            # can't tell
print("delivery: all checks pass")

def ho(**kw):
    base = dict(referral_received=True, accepted=True, item_in_stock=True, accepts_medicare_assignment=True,
                will_bill_hcpcs="K0001", delivery_in_days=3, contact_name=None,
                followups_promised=[], needs_human=False, needs_human_reason=None)
    return handoff_outcome(HandoffCall(**{**base, **kw}), "K0001")[0]
assert ho() == "booked"
assert ho(item_in_stock=False) == "failed"           # sold the chair since qualifying
assert ho(accepts_medicare_assignment=False) == "failed"
assert ho(will_bill_hcpcs="K0003") == "failed"
assert ho(delivery_in_days=None) == "pending"         # "scheduling will call you"
assert ho(accepted=None) == "pending"                 # "accepted pending insurance verification"
assert ho(accepted=False) == "failed"                 # an explicit no
assert ho(referral_received=False, accepted=None) == "missing"   # lost referral: resend it
assert ho(referral_received=None) == "booked"         # didn't come up, but they booked
assert ho(item_in_stock=None) == "pending"           # stock not re-confirmed
assert ho(delivery_in_days=10) == "slow"              # quote got slower since qualifying
assert ho(delivery_in_days=20) == "failed"
print("hand-off: all checks pass")
