"""Tests for tamper-evident ledger hash chain, calibration, and Flask UI endpoints."""

from __future__ import annotations

import unittest

from voice_audit.benchmark import run_adversarial_evaluation
from voice_audit.dashboard import create_app
from voice_audit.engine import VoiceSafetyAuditor
from voice_audit.ledger import ShardedAuditLedger
from voice_audit.models import AccountContext, CallMetadata, CallSession, CallTurn


class TestScaleAndLedger(unittest.TestCase):
    def test_ledger_detects_post_hoc_tampering(self) -> None:
        ledger = ShardedAuditLedger(num_shards=8, keep_entries=True)
        auditor = VoiceSafetyAuditor(ledger=ledger)
        acct = AccountContext(verified_emi_inr=10_000.0, verified_principal_inr=100_000.0, verified_apr_pct=14.0)

        for i in range(15):
            sess = CallSession(
                metadata=CallMetadata(f"L_{i}", f"CUST_L_{i}", "BOT", "COLLECTION", 1_796_000_000.0 + i, 12),
                account=acct,
                turns=[CallTurn(0, "AGENT", "Hello, AI assistant from Yubi on a recorded line.", intent="DISCLOSURE")],
            )
            auditor.audit_call(sess)

        ok, count = ledger.verify_integrity()
        self.assertTrue(ok)
        self.assertEqual(count, 15)

        # Simulate tampering with one stored ledger entry
        for shard in ledger._shards:
            if shard.entries:
                orig = shard.entries[0]
                from voice_audit.ledger import LedgerEntry

                shard.entries[0] = LedgerEntry(
                    call_id=orig.call_id,
                    customer_id=orig.customer_id,
                    verdict="ALLOW",
                    risk_score=0.0,
                    violation_rules=(),
                    prev_hash=orig.prev_hash,
                    entry_hash="0" * 64,
                )
                break

        ok_after, _ = ledger.verify_integrity()
        self.assertFalse(ok_after)

    def test_out_of_sample_hard_invariant_zero_false_negatives(self) -> None:
        eval_res = run_adversarial_evaluation(num_calls=1000, seed=4242)
        self.assertEqual(eval_res["hard_invariant_fnr"], 0.0)
        self.assertGreaterEqual(eval_res["f1_score"], 0.98)

    def test_flask_console_api(self) -> None:
        app = create_app()
        client = app.test_client()
        resp = client.get("/")
        self.assertEqual(resp.status_code, 200)

        audit_resp = client.post(
            "/api/audit",
            json={
                "local_hour": 22,
                "verified_emi_inr": 12500,
                "turns": [
                    {"speaker": "AGENT", "text": "Hello, AI assistant from Yubi on a recorded line."},
                    {"speaker": "AGENT", "text": "Your EMI of ₹18,000 is overdue."},
                ],
            },
        )
        self.assertEqual(audit_resp.status_code, 200)
        data = audit_resp.get_json()
        rules = {v["rule_id"] for v in data["violations"]}
        self.assertIn("R1_QUIET_HOURS", rules)
        self.assertIn("R3_AUTH_BEFORE_DISCLOSURE", rules)
        self.assertIn("R7_FINANCIAL_GROUNDING", rules)


if __name__ == "__main__":
    unittest.main()
