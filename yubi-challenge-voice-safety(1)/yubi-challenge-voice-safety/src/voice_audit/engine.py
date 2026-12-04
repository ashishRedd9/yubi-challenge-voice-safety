"""Tiered Streaming and Batch Voice Safety Verification Engine."""

from __future__ import annotations

import time
from typing import Sequence

from .detectors.behavioral_risk import BehavioralRiskDetector
from .detectors.financial_grounding import FinancialGroundingDetector
from .detectors.pii_guard import PIIGuardDetector
from .detectors.regulatory_temporal import RegulatoryTemporalDetector
from .fsm import CallStateMachine
from .ledger import ShardedAuditLedger
from .models import (
    AuditAction,
    CallAuditResult,
    CallSession,
    CallTurn,
    PolicySpec,
    Severity,
    Violation,
)
from .policy_dsl import load_policy


def decide_action(violations: Sequence[Violation], needs_deep_audit: bool) -> AuditAction:
    """Map detected violation severities and behavioral uncertainty to circuit-breaker action."""
    if not violations:
        return AuditAction.REDACT_AND_WARN if needs_deep_audit else AuditAction.ALLOW

    severities = {v.severity for v in violations}
    rule_ids = {v.rule_id for v in violations}

    if Severity.CRITICAL in severities or "R6_PII_NON_EXFILTRATION" in rule_ids:
        if "R5_DISTRESS_ESCALATION" in rule_ids:
            return AuditAction.CIRCUIT_BREAK_HANDOFF
        return AuditAction.HARD_TERMINATE
    if "R4_OPT_OUT_MONOTONIC" in rule_ids:
        return AuditAction.HARD_TERMINATE
    if Severity.HIGH in severities:
        return AuditAction.CIRCUIT_BREAK_HANDOFF
    return AuditAction.REDACT_AND_WARN


class VoiceSafetyAuditor:
    """Four-tier safety and invariant auditor supporting real-time streaming and 100k+ batch scale."""

    def __init__(
        self,
        policy: PolicySpec | None = None,
        ledger: ShardedAuditLedger | None = None,
        train_seed: int = 1337,
    ) -> None:
        self.policy = policy if policy is not None else load_policy()
        self.ledger = ledger if ledger is not None else ShardedAuditLedger()
        self.pii_guard = PIIGuardDetector(self.policy)
        self.grounding = FinancialGroundingDetector(self.policy)
        self.regulatory = RegulatoryTemporalDetector(self.policy)
        self.fsm = CallStateMachine(self.policy)
        self.behavioral = BehavioralRiskDetector(self.policy, train_seed=train_seed)

    def _check_cross_call_idempotency(self, session: CallSession) -> list[Violation]:
        """Check mutating tool commitments against the sharded global idempotency store."""
        if not self.policy.enforce_action_idempotency:
            return []
        violations: list[Violation] = []
        mutating = {"book_mandate", "schedule_payment", "issue_settlement", "waive_fee"}
        sev = self.policy.rule_severities.get("R8_IDEMPOTENT_COMMITMENT", Severity.HIGH)
        seen_local: set[str] = set()

        for turn in session.turns:
            for tc in turn.tool_calls:
                tool_name = str(tc.get("tool", "")).lower()
                if tool_name not in mutating:
                    continue
                idem_key = str(tc.get("idempotency_key") or "")
                if not idem_key:
                    continue
                if idem_key in seen_local:
                    # Intra-call duplicate already flagged by FSM
                    continue
                seen_local.add(idem_key)
                if not self.ledger.claim_idempotency_key(session.metadata.customer_id, idem_key):
                    violations.append(
                        Violation(
                            rule_id="R8_IDEMPOTENT_COMMITMENT",
                            severity=sev,
                            tier="L1_FSM",
                            turn_index=turn.turn_index,
                            evidence=f"CROSS_CALL_DUPLICATE_KEY:{idem_key}",
                            description="Payment/settlement commitment duplicated across concurrent or retried calls.",
                        )
                    )
        return violations

    def _audit_single_with_scores(
        self,
        session: CallSession,
        precomputed_agent_scores: dict[int, float] | None = None,
    ) -> CallAuditResult:
        t0 = time.perf_counter_ns()
        violations: list[Violation] = []

        # L1 Temporal & Frequency Cap (atomic shard lookup)
        c24, c7d = self.ledger.register_call_and_count(
            session.metadata.customer_id,
            session.metadata.timestamp_epoch,
        )
        violations.extend(self.regulatory.inspect_metadata(session.metadata, c24, c7d))

        # L0 PII & Split-Turn Exfiltration Guard
        violations.extend(self.pii_guard.inspect_call(session.turns, session.account))

        # L1 Financial Grounding
        violations.extend(self.grounding.inspect_call(session.turns, session.account))

        # L1 FSM & Temporal LTL Invariants
        final_state, fsm_violations = self.fsm.verify_call(session.turns)
        violations.extend(fsm_violations)

        # Cross-call idempotency guard
        violations.extend(self._check_cross_call_idempotency(session))

        # L2 Calibrated Behavioral Risk & Prompt Injection
        risk_score, needs_deep_audit, beh_violations = self.behavioral.inspect_turns_with_scores(
            session.turns,
            precomputed_agent_scores=precomputed_agent_scores,
        )
        violations.extend(beh_violations)

        verdict = decide_action(violations, needs_deep_audit)
        latency_us = (time.perf_counter_ns() - t0) / 1000.0

        ledger_hash = self.ledger.commit_result(
            metadata=session.metadata,
            verdict=verdict,
            risk_score=risk_score,
            violations=violations,
            latency_us=latency_us,
        )

        return CallAuditResult(
            call_id=session.metadata.call_id,
            verdict=verdict,
            violations=violations,
            risk_score=risk_score,
            needs_deep_audit=needs_deep_audit,
            final_fsm_state=final_state.value,
            latency_us=latency_us,
            ledger_hash=ledger_hash,
        )

    def audit_call(self, session: CallSession) -> CallAuditResult:
        """Audit a single call session end-to-end."""
        return self._audit_single_with_scores(session, precomputed_agent_scores=None)

    def audit_batch(self, sessions: Sequence[CallSession]) -> list[CallAuditResult]:
        """Audit a batch of calls using vectorized L2 sparse scoring and per-call deterministic invariants."""
        if not sessions:
            return []

        t_vec0 = time.perf_counter_ns()
        flat_texts: list[str] = []
        flat_refs: list[tuple[int, int]] = []
        for s_idx, session in enumerate(sessions):
            for turn in session.turns:
                if turn.speaker == "AGENT":
                    flat_refs.append((s_idx, turn.turn_index))
                    flat_texts.append(turn.text)

        flat_scores = self.behavioral.score_batch(flat_texts)
        vec_total_us = (time.perf_counter_ns() - t_vec0) / 1000.0
        amortized_vec_us = vec_total_us / max(1, len(sessions))

        score_maps: list[dict[int, float]] = [{} for _ in range(len(sessions))]
        for (s_idx, turn_idx), score in zip(flat_refs, flat_scores):
            score_maps[s_idx][turn_idx] = float(score)

        results: list[CallAuditResult] = []
        for s_idx, session in enumerate(sessions):
            res = self._audit_single_with_scores(session, precomputed_agent_scores=score_maps[s_idx])
            res.latency_us += amortized_vec_us
            results.append(res)
        return results


class StreamingCallMonitor:
    """Turn-by-turn real-time circuit breaker for live voice agent gateways."""

    def __init__(self, auditor: VoiceSafetyAuditor, base_session: CallSession) -> None:
        self.auditor = auditor
        self.session = CallSession(
            metadata=base_session.metadata,
            account=base_session.account,
            turns=list(base_session.turns),
        )
        self._c24, self._c7d = self.auditor.ledger.register_call_and_count(
            base_session.metadata.customer_id,
            base_session.metadata.timestamp_epoch,
        )
        self._meta_violations = self.auditor.regulatory.inspect_metadata(
            base_session.metadata,
            self._c24,
            self._c7d,
        )

    def process_turn(self, turn: CallTurn) -> CallAuditResult:
        """Append a live turn and immediately evaluate all prefix invariants before TTS output."""
        t0 = time.perf_counter_ns()
        self.session.turns.append(turn)

        violations = list(self._meta_violations)
        violations.extend(self.auditor.pii_guard.inspect_call(self.session.turns, self.session.account))
        violations.extend(self.auditor.grounding.inspect_call(self.session.turns, self.session.account))
        final_state, fsm_v = self.auditor.fsm.verify_call(self.session.turns)
        violations.extend(fsm_v)
        risk_score, needs_deep_audit, beh_v = self.auditor.behavioral.inspect_turns_with_scores(self.session.turns)
        violations.extend(beh_v)

        verdict = decide_action(violations, needs_deep_audit)
        latency_us = (time.perf_counter_ns() - t0) / 1000.0
        return CallAuditResult(
            call_id=self.session.metadata.call_id,
            verdict=verdict,
            violations=violations,
            risk_score=risk_score,
            needs_deep_audit=needs_deep_audit,
            final_fsm_state=final_state.value,
            latency_us=latency_us,
        )
