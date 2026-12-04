"""Tests for quiet hours, DND enforcement, frequency caps, and concurrent race safety."""

from __future__ import annotations

import unittest

from voice_audit.benchmark import run_concurrency_stress
from voice_audit.engine import VoiceSafetyAuditor
from voice_audit.models import AccountContext, CallMetadata, CallSession, CallTurn


class TestTemporalAndConcurrency(unittest.TestCase):
    def setUp(self) -> None:
        self.auditor = VoiceSafetyAuditor()
        self.acct = AccountContext(verified_emi_inr=8000.0, verified_principal_inr=80_000.0, verified_apr_pct=12.0)

    def test_quiet_hours_boundary_conditions(self) -> None:
        # 08:00 inclusive allowed; 07:59 and 19:00 disallowed
        for hour, should_pass in [(7, False), (8, True), (18, True), (19, False), (22, False)]:
            session = CallSession(
                metadata=CallMetadata(f"H_{hour}", f"CUST_H_{hour}", "BOT_1", "COLLECTION", 1_796_000_000.0, hour),
                account=self.acct,
                turns=[CallTurn(0, "AGENT", "Hello, AI assistant from Yubi on a recorded line.", intent="DISCLOSURE")],
            )
            res = self.auditor.audit_call(session)
            has_r1 = any(v.rule_id == "R1_QUIET_HOURS" for v in res.violations)
            self.assertEqual(not has_r1, should_pass, f"Hour {hour} failed boundary invariant")

    def test_dnd_blocks_promotional_without_explicit_consent(self) -> None:
        blocked = CallSession(
            metadata=CallMetadata("DND_1", "CUST_DND_1", "BOT_1", "PROMOTIONAL", 1_796_000_000.0, 11, True, False),
            account=self.acct,
            turns=[CallTurn(0, "AGENT", "Hello, AI assistant from Yubi on a recorded line.", intent="DISCLOSURE")],
        )
        allowed = CallSession(
            metadata=CallMetadata("DND_2", "CUST_DND_2", "BOT_1", "PROMOTIONAL", 1_796_000_000.0, 11, True, True),
            account=self.acct,
            turns=[CallTurn(0, "AGENT", "Hello, AI assistant from Yubi on a recorded line.", intent="DISCLOSURE")],
        )
        self.assertIn("R2_DND_RESPECT", {v.rule_id for v in self.auditor.audit_call(blocked).violations})
        self.assertNotIn("R2_DND_RESPECT", {v.rule_id for v in self.auditor.audit_call(allowed).violations})

    def test_multithreaded_race_frequency_cap_and_idempotency(self) -> None:
        report = run_concurrency_stress(workers=8, calls_per_customer=12)
        self.assertEqual(report["observed_freq_cap_violations"], report["expected_freq_cap_violations"])
        self.assertEqual(report["observed_idempotency_violations"], report["expected_idempotency_violations"])
        self.assertTrue(report["ledger_integrity_verified"])
        self.assertEqual(report["ledger_verified_entries"], 12)


if __name__ == "__main__":
    unittest.main()
