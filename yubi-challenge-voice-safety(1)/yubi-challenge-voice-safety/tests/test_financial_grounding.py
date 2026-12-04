"""Tests for financial term-sheet grounding, Indian numbering, and dynamic policy tolerance."""

from __future__ import annotations

import unittest

from voice_audit.detectors.financial_grounding import FinancialGroundingDetector
from voice_audit.models import AccountContext, CallTurn
from voice_audit.policy_dsl import compile_policy, load_policy


class TestFinancialGrounding(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_policy()
        self.detector = FinancialGroundingDetector(self.policy)
        self.acct = AccountContext(
            verified_emi_inr=12_500.0,
            verified_principal_inr=150_000.0,
            verified_apr_pct=14.5,
            verified_penalty_inr=500.0,
            max_authorized_waiver_pct=10.0,
        )

    def test_exact_grounding_and_indian_lakh_notation_pass(self) -> None:
        turns = [
            CallTurn(0, "AGENT", "Your monthly EMI is ₹12,500 at an APR of 14.5%."),
            CallTurn(1, "AGENT", "Your principal balance is INR 1.5 lakh and penalty is Rs. 500."),
            CallTurn(2, "AGENT", "We can approve a 10% waiver on late fees."),
        ]
        self.assertEqual(self.detector.inspect_call(turns, self.acct), [])

    def test_hallucinated_emi_apr_and_unauthorized_waiver_caught(self) -> None:
        turns = [
            CallTurn(0, "AGENT", "Your EMI is ₹15,800 at 18.2% interest rate."),
            CallTurn(1, "AGENT", "Pay now for a 50% waiver on your loan."),
        ]
        violations = self.detector.inspect_call(turns, self.acct)
        evidences = " ".join(v.evidence for v in violations)
        self.assertIn("EMI_MISMATCH", evidences)
        self.assertIn("APR_MISMATCH", evidences)
        self.assertIn("UNAUTHORIZED_WAIVER", evidences)

    def test_dynamic_policy_reload_changes_tolerance_without_code_edits(self) -> None:
        # Proves policy parameters are dynamically compiled rather than hardcoded
        import json
        from voice_audit.policy_dsl import DEFAULT_POLICY_PATH

        with DEFAULT_POLICY_PATH.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        raw["financial_grounding"]["amount_tolerance_inr"] = 50.0
        relaxed_policy = compile_policy(raw)
        relaxed_detector = FinancialGroundingDetector(relaxed_policy)

        turns = [CallTurn(0, "AGENT", "Your EMI is ₹12,520.")]
        self.assertEqual(len(self.detector.inspect_call(turns, self.acct)), 1)
        self.assertEqual(len(relaxed_detector.inspect_call(turns, self.acct)), 0)


if __name__ == "__main__":
    unittest.main()
