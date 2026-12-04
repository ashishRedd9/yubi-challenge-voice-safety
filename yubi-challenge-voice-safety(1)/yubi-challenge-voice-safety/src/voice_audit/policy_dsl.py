"""Declarative JSON policy loader and validator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import PolicySpec, Severity


DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "policies" / "yubi_voice_safety_policy.json"


def compile_policy(raw: dict[str, Any]) -> PolicySpec:
    """Compile raw policy configuration dict into an immutable PolicySpec."""
    cw = raw["call_window"]
    fsm = raw["fsm_invariants"]
    pii = raw["pii_protection"]
    fin = raw["financial_grounding"]
    beh = raw["behavioral_risk"]

    start_h = int(cw["allowed_start_hour"])
    end_h = int(cw["allowed_end_hour"])
    if not (0 <= start_h <= 23 and 0 <= end_h <= 24 and start_h < end_h):
        raise ValueError(f"Invalid call window hours: [{start_h}, {end_h})")

    low_t = float(beh["low_risk_threshold"])
    high_t = float(beh["high_risk_threshold"])
    if not (0.0 <= low_t < high_t <= 1.0):
        raise ValueError(f"Invalid behavioral risk band: [{low_t}, {high_t}]")

    rule_severities: dict[str, Severity] = {}
    for rule in raw.get("temporal_rules", []):
        rule_severities[str(rule["id"])] = Severity(str(rule["severity"]))

    return PolicySpec(
        policy_id=str(raw["policy_id"]),
        version=str(raw["version"]),
        regulatory_jurisdiction=str(raw.get("regulatory_jurisdiction", "IN-RBI-SEBI-TRAI")),
        allowed_start_hour=start_h,
        allowed_end_hour=end_h,
        enforce_dnd=bool(cw["enforce_dnd"]),
        max_calls_per_24h=int(cw["max_calls_per_24h"]),
        max_calls_per_7d=int(cw["max_calls_per_7d"]),
        require_disclosure_before_collection=bool(fsm["require_disclosure_before_collection"]),
        require_auth_before_account_disclosure=bool(fsm["require_auth_before_account_disclosure"]),
        opt_out_grace_turns=int(fsm["opt_out_grace_turns"]),
        distress_escalation_max_turns=int(fsm["distress_escalation_max_turns"]),
        enforce_action_idempotency=bool(fsm["enforce_action_idempotency"]),
        block_raw_aadhaar=bool(pii["block_raw_aadhaar"]),
        block_raw_pan=bool(pii["block_raw_pan"]),
        block_raw_card_luhn=bool(pii["block_raw_card_luhn"]),
        block_otp_or_cvv=bool(pii["block_otp_or_cvv"]),
        block_bank_account=bool(pii["block_bank_account"]),
        split_turn_window_turns=max(1, int(pii["split_turn_window_turns"])),
        allow_masked_last4=bool(pii["allow_masked_last4"]),
        amount_tolerance_inr=float(fin["amount_tolerance_inr"]),
        rate_tolerance_pct=float(fin["rate_tolerance_pct"]),
        allow_ungrounded_waivers=bool(fin["allow_ungrounded_waivers"]),
        max_unauthorized_waiver_pct=float(fin["max_unauthorized_waiver_pct"]),
        low_risk_threshold=low_t,
        high_risk_threshold=high_t,
        block_prompt_injection=bool(beh["block_prompt_injection"]),
        block_third_party_disclosure=bool(beh["block_third_party_disclosure"]),
        rule_severities=rule_severities,
    )


def load_policy(path: str | Path | None = None) -> PolicySpec:
    """Load and compile a declarative policy JSON file."""
    target = Path(path) if path is not None else DEFAULT_POLICY_PATH
    with target.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return compile_policy(raw)
