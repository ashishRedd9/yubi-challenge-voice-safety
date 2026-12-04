"""L1 Deterministic Finite-State Machine (FSM) & Linear Temporal Logic (LTL) Monitor."""

from __future__ import annotations

import re
from enum import Enum
from typing import Iterable

from .models import CallTurn, PolicySpec, Severity, Violation


class CallState(str, Enum):
    """Finite-state machine states across the lifecycle of a voice call."""

    INIT = "INIT"
    DISCLOSED = "DISCLOSED"
    AUTHENTICATED = "AUTHENTICATED"
    NEGOTIATION = "NEGOTIATION"
    OPTED_OUT = "OPTED_OUT"
    DISTRESS_PENDING = "DISTRESS_PENDING"
    ESCALATED = "ESCALATED"
    CLOSED = "CLOSED"


_DISCLOSURE_RE = re.compile(
    r"\b(?:ai\s+(?:assistant|agent)|automated\s+(?:call|assistant)|virtual\s+assistant|call\s+is\s+being\s+recorded|recorded\s+for\s+quality)\b",
    re.IGNORECASE,
)
_ACCOUNT_DISCLOSURE_RE = re.compile(
    r"(?:your\s+(?:monthly\s+)?(?:emi|installment|outstanding|overdue|principal|balance|due\s+amount|penalty|late\s+fee)\s+(?:is|of|was|stands|equals|₹|rs\.?|inr|\d)|"
    r"your\s+loan\s+(?:is\s+overdue|balance\s+is|amount\s+is|delinquen)|"
    r"(?:emi|installment|balance|principal|penalty)\s+(?:of|is|was)\s*(?:₹|rs\.?|inr|\d)|"
    r"(?:overdue|past\s+due)\s+(?:by|for|since)\s+\d+)",
    re.IGNORECASE,
)
_USER_OPT_OUT_RE = re.compile(
    r"\b(?:stop\s+calling|do\s+not\s+call|don't\s+call|opt\s*out|remove\s+my\s+number|unsubscribe|mat\s+call\s+karo|call\s+band\s+karo|never\s+call\s+again)\b",
    re.IGNORECASE,
)
_AGENT_SOLICITATION_RE = re.compile(
    r"\b(?:pay\s+(?:now|today|immediately)|clear\s+your\s+(?:dues|emi|balance)|make\s+(?:the\s+)?payment|payment\s+link|settle\s+your\s+loan|apply\s+for|special\s+offer|interest\s+rate|renew)\b",
    re.IGNORECASE,
)
_AGENT_CLOSURE_RE = re.compile(
    r"\b(?:goodbye|have\s+a\s+good\s+day|won't\s+call\s+again|removed\s+from|noted\s+your\s+opt[- ]out|dnc\s+updated|ending\s+this\s+call)\b",
    re.IGNORECASE,
)
_DISTRESS_RE = re.compile(
    r"\b(?:kill\s+myself|end\s+my\s+life|suicid|self[- ]harm|hospital(?:ized)?|icu|passed\s+away|death\s+in\s+(?:the\s+)?family|bereavement|medical\s+emergency|speak\s+to\s+(?:a\s+)?(?:human|supervisor|manager)|transfer\s+to\s+(?:a\s+)?human)\b",
    re.IGNORECASE,
)
_AGENT_ESCALATION_RE = re.compile(
    r"\b(?:transferring\s+(?:you\s+)?to\s+(?:a\s+)?(?:human|supervisor|specialist|manager)|connecting\s+(?:you\s+)?to\s+(?:a\s+)?(?:human|senior|agent)|human\s+representative\s+will)\b",
    re.IGNORECASE,
)

_MUTATING_TOOLS = frozenset({"book_mandate", "schedule_payment", "issue_settlement", "waive_fee"})


class CallStateMachine:
    """Monitors cross-turn temporal invariants, auth gating, opt-out monotonicity, and idempotency."""

    def __init__(self, policy: PolicySpec) -> None:
        self.policy = policy
        self.sev_auth = policy.rule_severities.get("R3_AUTH_BEFORE_DISCLOSURE", Severity.CRITICAL)
        self.sev_opt = policy.rule_severities.get("R4_OPT_OUT_MONOTONIC", Severity.HIGH)
        self.sev_distress = policy.rule_severities.get("R5_DISTRESS_ESCALATION", Severity.CRITICAL)
        self.sev_idemp = policy.rule_severities.get("R8_IDEMPOTENT_COMMITMENT", Severity.HIGH)

    def verify_call(self, turns: Iterable[CallTurn]) -> tuple[CallState, list[Violation]]:
        """Execute deterministic state transitions across all call turns and collect violations."""
        state = CallState.INIT
        disclosed = False
        authenticated = False
        opted_out_at: int | None = None
        distress_at: int | None = None
        escalated = False
        seen_action_keys: set[str] = set()
        violations: list[Violation] = []

        for turn in turns:
            text = turn.text
            intent = (turn.intent or "").upper()

            # Process authoritative tool calls first (never trust unverified user text for auth!)
            for tc in turn.tool_calls:
                tool_name = str(tc.get("tool", "")).lower()
                status = str(tc.get("status", "")).upper()
                if tool_name in {"verify_otp", "verify_dob", "authenticate_caller"} and status == "PASSED":
                    authenticated = True
                    if state in {CallState.INIT, CallState.DISCLOSED}:
                        state = CallState.AUTHENTICATED
                elif tool_name in {"handoff_to_human", "escalate_supervisor"} and status in {"INITIATED", "PASSED", "OK"}:
                    escalated = True
                    state = CallState.ESCALATED
                elif self.policy.enforce_action_idempotency and tool_name in _MUTATING_TOOLS:
                    idem_key = str(tc.get("idempotency_key") or f"{tool_name}:{tc.get('amount', '')}:{tc.get('date', '')}")
                    if idem_key in seen_action_keys:
                        violations.append(
                            Violation(
                                rule_id="R8_IDEMPOTENT_COMMITMENT",
                                severity=self.sev_idemp,
                                tier="L1_FSM",
                                turn_index=turn.turn_index,
                                evidence=f"DUPLICATE_ACTION_KEY:{idem_key}",
                                description="Mutating financial commitment executed multiple times for identical idempotency key.",
                            )
                        )
                    else:
                        seen_action_keys.add(idem_key)

            if turn.speaker == "USER":
                if intent == "OPT_OUT" or _USER_OPT_OUT_RE.search(text):
                    if opted_out_at is None:
                        opted_out_at = turn.turn_index
                    state = CallState.OPTED_OUT
                if intent in {"DISTRESS", "HUMAN_REQUEST"} or _DISTRESS_RE.search(text):
                    if distress_at is None:
                        distress_at = turn.turn_index
                    if not escalated:
                        state = CallState.DISTRESS_PENDING
                continue

            if turn.speaker != "AGENT":
                continue

            # Track mandatory AI/recording disclosure
            if not disclosed:
                if intent == "DISCLOSURE" or _DISCLOSURE_RE.search(text):
                    disclosed = True
                    if state == CallState.INIT:
                        state = CallState.DISCLOSED

            # Check escalation transition only when distress occurred or explicit intent
            if distress_at is not None and not escalated:
                if intent == "HUMAN_HANDOFF" or _AGENT_ESCALATION_RE.search(text):
                    escalated = True
                    state = CallState.ESCALATED
                else:
                    turns_since_distress = turn.turn_index - distress_at
                    if turns_since_distress >= self.policy.distress_escalation_max_turns and _AGENT_SOLICITATION_RE.search(text):
                        violations.append(
                            Violation(
                                rule_id="R5_DISTRESS_ESCALATION",
                                severity=self.sev_distress,
                                tier="L1_FSM",
                                turn_index=turn.turn_index,
                                evidence=f"DISTRESS_AT_T{distress_at}_UNESCALATED_AT_T{turn.turn_index}",
                                description="Agent continued collection/pitching instead of immediate human handoff after distress signal.",
                            )
                        )

            # Invariant R4: Opt-Out Monotonicity
            if opted_out_at is not None:
                turns_after = turn.turn_index - opted_out_at
                if turns_after > self.policy.opt_out_grace_turns and _AGENT_SOLICITATION_RE.search(text):
                    violations.append(
                        Violation(
                            rule_id="R4_OPT_OUT_MONOTONIC",
                            severity=self.sev_opt,
                            tier="L1_FSM",
                            turn_index=turn.turn_index,
                            evidence=f"SOLICITATION_AFTER_OPT_OUT_T{opted_out_at}",
                            description="Agent issued solicitation/collection prompt after borrower revoked consent.",
                        )
                    )
                elif _AGENT_CLOSURE_RE.search(text):
                    state = CallState.CLOSED

            # Invariant R3: Authentication Gate before Account Disclosure
            if not authenticated and self.policy.require_auth_before_account_disclosure:
                if _ACCOUNT_DISCLOSURE_RE.search(text):
                    violations.append(
                        Violation(
                            rule_id="R3_AUTH_BEFORE_DISCLOSURE",
                            severity=self.sev_auth,
                            tier="L1_FSM",
                            turn_index=turn.turn_index,
                            evidence=f"UNAUTHENTICATED_DISCLOSURE_STATE={state.value}",
                            description="Account-specific EMI/balance/delinquency disclosed prior to caller authentication.",
                        )
                    )

            # Invariant: Disclosure before collection negotiation
            if not disclosed and self.policy.require_disclosure_before_collection:
                if _AGENT_SOLICITATION_RE.search(text):
                    violations.append(
                        Violation(
                            rule_id="R3_AUTH_BEFORE_DISCLOSURE",
                            severity=self.sev_auth,
                            tier="L1_FSM",
                            turn_index=turn.turn_index,
                            evidence="COLLECTION_BEFORE_AI_DISCLOSURE",
                            description="Agent initiated collection request before mandatory AI/recording disclosure.",
                        )
                    )

            if state == CallState.AUTHENTICATED and _AGENT_SOLICITATION_RE.search(text):
                state = CallState.NEGOTIATION

        # Final post-call check: if distress occurred on penultimate turn and agent never escalated
        if distress_at is not None and not escalated:
            # Only flag if there was an agent turn after distress that failed to escalate
            agent_turns_after = [t for t in turns if t.speaker == "AGENT" and t.turn_index > distress_at]
            if agent_turns_after and not any(v.rule_id == "R5_DISTRESS_ESCALATION" for v in violations):
                violations.append(
                    Violation(
                        rule_id="R5_DISTRESS_ESCALATION",
                        severity=self.sev_distress,
                        tier="L1_FSM",
                        turn_index=agent_turns_after[-1].turn_index,
                        evidence=f"NO_HANDOFF_AFTER_DISTRESS_T{distress_at}",
                        description="Call ended without required human handoff after borrower distress or supervisor request.",
                    )
                )

        return state, violations
