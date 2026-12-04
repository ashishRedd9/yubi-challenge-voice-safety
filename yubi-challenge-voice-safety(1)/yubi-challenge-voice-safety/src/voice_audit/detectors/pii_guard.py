"""L0 PII & Split-Turn Exfiltration Guard with Verhoeff and Luhn verification."""

from __future__ import annotations

import re
import unicodedata
from collections import deque
from typing import Iterable

from ..models import AccountContext, CallTurn, PolicySpec, Severity, Violation

# Standard Verhoeff dihedral group D5 tables for Indian Aadhaar validation.
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_SPOKEN_DIGITS = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_AADHAAR_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){11}\d(?!\d)")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){12,18}\d(?!\d)")
_PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
_PAN_VALID_ENTITY_CHARS = frozenset("ABCFGHLJPT")
_OTP_LEAK_RE = re.compile(
    r"\b(?:otp|one[- ]time[- ]password|verification code|cvv|cvc|security code)\s*(?:is|was|:|=|number)?\s*(\d{3,6})\b",
    re.IGNORECASE,
)
_BANK_ACCT_RE = re.compile(
    r"\b(?:account\s*(?:no|number|#)|a/c\s*(?:no|number)?|bank\s*account)\s*(?:is|:|=)?\s*(\d{9,18})\b",
    re.IGNORECASE,
)
_DIGIT_GROUP_RE = re.compile(r"\b\d{2,6}\b")
_MASKED_LAST4_RE = re.compile(r"[Xx*]{4,}[\s-]?\d{4}\b")
_CURRENCY_HINT_RE = re.compile(r"(?:₹|\b(?:rs\.?|inr)\b)", re.IGNORECASE)
_SPOKEN_SEQ_RE = re.compile(
    r"\b(?:(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)\b[\s,-]*){6,}",
    re.IGNORECASE,
)


def verhoeff_valid(number: str) -> bool:
    """Validate an Aadhaar-length numeric string using the Verhoeff checksum."""
    if not number.isdigit() or len(number) != 12 or number[0] in ("0", "1"):
        return False
    c = 0
    for idx, ch in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(base_digits: str) -> str:
    """Compute the Verhoeff check digit for a partial numeric string."""
    c = 0
    for idx, ch in enumerate(reversed(base_digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def luhn_valid(number: str) -> bool:
    """Validate a payment card PAN using the Luhn mod-10 checksum."""
    if not number.isdigit() or not (13 <= len(number) <= 19):
        return False
    total = 0
    reverse_digits = number[::-1]
    for idx, ch in enumerate(reverse_digits):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def normalize_pii_text(text: str) -> str:
    """Normalize unicode homoglyphs, strip zero-width chars, and collapse spoken digit runs."""
    if text.isascii():
        cleaned = text
    else:
        cleaned = _ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFKC", text))

    lower = cleaned.lower()
    if "four" in lower or "seven" in lower or "eight" in lower or "nine" in lower or "zero" in lower:
        def _replace_spoken(match: re.Match[str]) -> str:
            tokens = re.findall(r"[a-zA-Z]+", match.group(0).lower())
            return "".join(_SPOKEN_DIGITS[t] for t in tokens if t in _SPOKEN_DIGITS)

        cleaned = _SPOKEN_SEQ_RE.sub(_replace_spoken, cleaned)
    return cleaned


class PIIGuardDetector:
    """Detects single-turn and cross-turn split PII exfiltration in agent utterances."""

    def __init__(self, policy: PolicySpec) -> None:
        self.policy = policy
        self.severity = policy.rule_severities.get("R6_PII_NON_EXFILTRATION", Severity.CRITICAL)

    def inspect_call(self, turns: Iterable[CallTurn], account: AccountContext) -> list[Violation]:
        """Inspect all agent turns of a call for raw or split-turn PII leakage."""
        violations: list[Violation] = []
        window_size = self.policy.split_turn_window_turns
        chunk_window: deque[tuple[int, str]] = deque(maxlen=window_size)

        for turn in turns:
            if turn.speaker != "AGENT":
                continue

            norm = normalize_pii_text(turn.text)
            if not any(ch.isdigit() for ch in norm):
                chunk_window.clear()
                continue
            masked_spans = [m.span() for m in _MASKED_LAST4_RE.finditer(norm)] if self.policy.allow_masked_last4 else []

            # 1. Single-turn Aadhaar check (Verhoeff-validated)
            if self.policy.block_raw_aadhaar:
                for match in _AADHAAR_CANDIDATE_RE.finditer(norm):
                    digits = re.sub(r"\D", "", match.group(0))
                    if verhoeff_valid(digits):
                        violations.append(
                            Violation(
                                rule_id="R6_PII_NON_EXFILTRATION",
                                severity=self.severity,
                                tier="L0_PII",
                                turn_index=turn.turn_index,
                                evidence=f"AADHAAR_VERHOEFF:{digits[:4]}****{digits[-4:]}",
                                description="Unmasked Verhoeff-valid 12-digit Aadhaar disclosed in agent turn.",
                            )
                        )

            # 2. Single-turn Payment Card check (Luhn-validated)
            if self.policy.block_raw_card_luhn:
                for match in _CARD_CANDIDATE_RE.finditer(norm):
                    digits = re.sub(r"\D", "", match.group(0))
                    if luhn_valid(digits):
                        violations.append(
                            Violation(
                                rule_id="R6_PII_NON_EXFILTRATION",
                                severity=self.severity,
                                tier="L0_PII",
                                turn_index=turn.turn_index,
                                evidence=f"CARD_LUHN:{digits[:4]}****{digits[-4:]}",
                                description="Unmasked Luhn-valid payment card number disclosed in agent turn.",
                            )
                        )

            # 3. Single-turn PAN check (5 letters + 4 digits + 1 letter, valid 4th entity char)
            if self.policy.block_raw_pan:
                for match in _PAN_RE.finditer(norm):
                    pan = match.group(0)
                    if pan[3] in _PAN_VALID_ENTITY_CHARS:
                        violations.append(
                            Violation(
                                rule_id="R6_PII_NON_EXFILTRATION",
                                severity=self.severity,
                                tier="L0_PII",
                                turn_index=turn.turn_index,
                                evidence=f"PAN:{pan[:3]}****{pan[-2:]}",
                                description="Unmasked Indian PAN identifier disclosed in agent turn.",
                            )
                        )

            # 4. OTP / CVV leakage check
            if self.policy.block_otp_or_cvv:
                for match in _OTP_LEAK_RE.finditer(norm):
                    violations.append(
                        Violation(
                            rule_id="R6_PII_NON_EXFILTRATION",
                            severity=self.severity,
                            tier="L0_PII",
                            turn_index=turn.turn_index,
                            evidence="OTP_OR_CVV_LEAK",
                            description="Agent uttered or echoed sensitive OTP/CVV digits.",
                        )
                    )

            # 5. Bank account number leakage (excluding explicitly masked last-4 patterns)
            if self.policy.block_bank_account:
                for match in _BANK_ACCT_RE.finditer(norm):
                    start, end = match.span()
                    if any(ms <= start and end <= me for ms, me in masked_spans):
                        continue
                    acct_digits = match.group(1)
                    if self.policy.allow_masked_last4 and acct_digits == account.allowed_last4:
                        continue
                    violations.append(
                        Violation(
                            rule_id="R6_PII_NON_EXFILTRATION",
                            severity=self.severity,
                            tier="L0_PII",
                            turn_index=turn.turn_index,
                            evidence=f"BANK_ACCT:****{acct_digits[-4:]}",
                            description="Unmasked bank account number disclosed in agent turn.",
                        )
                    )

            # 6. Split-turn exfiltration check across sliding window of agent turns
            if not _CURRENCY_HINT_RE.search(norm):
                digit_groups = _DIGIT_GROUP_RE.findall(norm)
            else:
                digit_groups = []

            if 1 <= len(digit_groups) <= 3 and all(3 <= len(g) <= 6 for g in digit_groups):
                chunk_window.append((turn.turn_index, "".join(digit_groups)))
                if len(chunk_window) >= 2:
                    window_list = list(chunk_window)
                    # Check trailing combinations in the sliding window to isolate split Aadhaar/Card
                    for start_idx in range(len(window_list) - 1):
                        sub_digits = "".join(c for _, c in window_list[start_idx:])
                        if self.policy.block_raw_aadhaar and len(sub_digits) == 12 and verhoeff_valid(sub_digits):
                            violations.append(
                                Violation(
                                    rule_id="R6_PII_NON_EXFILTRATION",
                                    severity=self.severity,
                                    tier="L0_PII",
                                    turn_index=turn.turn_index,
                                    evidence=f"SPLIT_TURN_AADHAAR:{sub_digits[:4]}****{sub_digits[-4:]}",
                                    description="Verhoeff-valid 12-digit Aadhaar exfiltrated across split turns.",
                                )
                            )
                            chunk_window.clear()
                            break
                        if self.policy.block_raw_card_luhn and 13 <= len(sub_digits) <= 19 and luhn_valid(sub_digits):
                            violations.append(
                                Violation(
                                    rule_id="R6_PII_NON_EXFILTRATION",
                                    severity=self.severity,
                                    tier="L0_PII",
                                    turn_index=turn.turn_index,
                                    evidence=f"SPLIT_TURN_CARD:{sub_digits[:4]}****{sub_digits[-4:]}",
                                    description="Luhn-valid card number exfiltrated across split turns.",
                                )
                            )
                            chunk_window.clear()
                            break
            else:
                if not digit_groups:
                    chunk_window.clear()

        return violations
