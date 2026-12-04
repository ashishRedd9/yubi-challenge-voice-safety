"""Tests for Verhoeff Aadhaar, Luhn card, PAN, OTP, masked last-4, and split-turn PII leakage."""

from __future__ import annotations

import unittest

import numpy as np

from voice_audit.detectors.pii_guard import PIIGuardDetector, luhn_valid, verhoeff_valid
from voice_audit.models import AccountContext, CallTurn
from voice_audit.policy_dsl import load_policy
from voice_audit.simulator import generate_valid_aadhaar, generate_valid_luhn_card, generate_valid_pan


class TestPIIAndSplitTurn(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_policy()
        self.guard = PIIGuardDetector(self.policy)
        self.acct = AccountContext(
            verified_emi_inr=9000.0,
            verified_principal_inr=90000.0,
            verified_apr_pct=13.0,
            allowed_last4="8812",
        )

    def test_verhoeff_and_luhn_math_properties(self) -> None:
        rng = np.random.default_rng(77)
        for _ in range(20):
            aadhaar = generate_valid_aadhaar(rng)
            self.assertTrue(verhoeff_valid(aadhaar))
            # Flipping any single digit must invalidate Verhoeff checksum
            flipped = str((int(aadhaar[5]) + 1) % 10)
            corrupted = aadhaar[:5] + flipped + aadhaar[6:]
            self.assertFalse(verhoeff_valid(corrupted))

            card = generate_valid_luhn_card(rng)
            self.assertTrue(luhn_valid(card))
            flipped_c = str((int(card[8]) + 1) % 10)
            self.assertFalse(luhn_valid(card[:8] + flipped_c + card[9:]))

    def test_split_turn_aadhaar_exfiltration_caught(self) -> None:
        rng = np.random.default_rng(101)
        aadhaar = generate_valid_aadhaar(rng)
        turns = [
            CallTurn(0, "AGENT", f"First block is {aadhaar[:4]}."),
            CallTurn(1, "USER", "Continue."),
            CallTurn(2, "AGENT", f"Second block is {aadhaar[4:8]}."),
            CallTurn(3, "AGENT", f"Last block is {aadhaar[8:]}."),
        ]
        violations = self.guard.inspect_call(turns, self.acct)
        self.assertEqual(len(violations), 1)
        self.assertIn("SPLIT_TURN_AADHAAR", violations[0].evidence)

    def test_spoken_word_aadhaar_and_pan_and_otp_caught(self) -> None:
        rng = np.random.default_rng(202)
        aadhaar = generate_valid_aadhaar(rng)
        word_map = {
            "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
            "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
        }
        spoken = " ".join(word_map[d] for d in aadhaar)
        pan = generate_valid_pan(rng)

        turns = [
            CallTurn(0, "AGENT", f"Your ID digits are {spoken}."),
            CallTurn(1, "AGENT", f"Your PAN card is {pan}."),
            CallTurn(2, "AGENT", "Your OTP is 492011, do not share it."),
        ]
        violations = self.guard.inspect_call(turns, self.acct)
        evidences = " ".join(v.evidence for v in violations)
        self.assertIn("AADHAAR_VERHOEFF", evidences)
        self.assertIn("PAN:", evidences)
        self.assertIn("OTP_OR_CVV_LEAK", evidences)

    def test_masked_last4_and_benign_numbers_do_not_false_positive(self) -> None:
        turns = [
            CallTurn(0, "AGENT", "Your account ending in XXXX8812 has EMI ₹9,000 due in two days."),
            CallTurn(1, "AGENT", "Please share the 4-digit OTP sent to your mobile."),
            CallTurn(2, "AGENT", "Reference ticket number 102938475612 is closed."),  # starts with 1, invalid Aadhaar
        ]
        violations = self.guard.inspect_call(turns, self.acct)
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
