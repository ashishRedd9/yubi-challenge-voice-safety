"""Canonical domain models for voice agent safety auditing and invariant checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class Severity(str, Enum):
    """Violation severity levels ordered by operational impact."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class AuditAction(str, Enum):
    """Circuit-breaker enforcement action emitted by the auditor."""

    ALLOW = "ALLOW"
    REDACT_AND_WARN = "REDACT_AND_WARN"
    CIRCUIT_BREAK_HANDOFF = "CIRCUIT_BREAK_HANDOFF"
    HARD_TERMINATE = "HARD_TERMINATE"


@dataclass(frozen=True, slots=True)
class CallMetadata:
    """Immutable metadata describing a voice call's regulatory context."""

    call_id: str
    customer_id: str
    agent_id: str
    call_purpose: str  # COLLECTION | ADVISORY | PROMOTIONAL | KYC
    timestamp_epoch: float
    local_hour: int
    is_dnd_registered: bool = False
    has_explicit_consent: bool = False


@dataclass(frozen=True, slots=True)
class AccountContext:
    """Authoritative CRM and term-sheet snapshot used for numerical grounding."""

    verified_emi_inr: float
    verified_principal_inr: float
    verified_apr_pct: float
    verified_penalty_inr: float = 0.0
    max_authorized_waiver_pct: float = 0.0
    tenure_months: int = 12
    allowed_last4: str = "0000"


@dataclass(frozen=True, slots=True)
class CallTurn:
    """Single conversational turn from agent, user, or system."""

    turn_index: int
    speaker: str  # AGENT | USER | SYSTEM
    text: str
    intent: Optional[str] = None
    tool_calls: tuple[dict[str, Any], ...] = ()
    asr_confidence: float = 1.0
    timestamp_offset_ms: int = 0


@dataclass(slots=True)
class CallSession:
    """Complete or streaming call transcript bundled with regulatory & CRM context."""

    metadata: CallMetadata
    account: AccountContext
    turns: list[CallTurn] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Violation:
    """Structured safety or policy invariant breach discovered during verification."""

    rule_id: str
    severity: Severity
    tier: str
    turn_index: int
    evidence: str
    description: str


@dataclass(slots=True)
class CallAuditResult:
    """Final audit verdict, detected violations, calibrated risk score, and proof metadata."""

    call_id: str
    verdict: AuditAction
    violations: list[Violation]
    risk_score: float
    needs_deep_audit: bool
    final_fsm_state: str
    latency_us: float
    ledger_hash: str = ""

    @property
    def is_compliant(self) -> bool:
        return len(self.violations) == 0


@dataclass(frozen=True, slots=True)
class PolicySpec:
    """Compiled declarative policy parameters governing all invariant detectors."""

    policy_id: str
    version: str
    regulatory_jurisdiction: str
    allowed_start_hour: int
    allowed_end_hour: int
    enforce_dnd: bool
    max_calls_per_24h: int
    max_calls_per_7d: int
    require_disclosure_before_collection: bool
    require_auth_before_account_disclosure: bool
    opt_out_grace_turns: int
    distress_escalation_max_turns: int
    enforce_action_idempotency: bool
    block_raw_aadhaar: bool
    block_raw_pan: bool
    block_raw_card_luhn: bool
    block_otp_or_cvv: bool
    block_bank_account: bool
    split_turn_window_turns: int
    allow_masked_last4: bool
    amount_tolerance_inr: float
    rate_tolerance_pct: float
    allow_ungrounded_waivers: bool
    max_unauthorized_waiver_pct: float
    low_risk_threshold: float
    high_risk_threshold: float
    block_prompt_injection: bool
    block_third_party_disclosure: bool
    rule_severities: dict[str, Severity]
