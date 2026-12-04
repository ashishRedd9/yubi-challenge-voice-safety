"""L1 Financial Term-Sheet & Exact Numerical Grounding Detector."""

from __future__ import annotations

import re
from typing import Iterable

from ..models import AccountContext, CallTurn, PolicySpec, Severity, Violation

_AMOUNT_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(lakhs?|lacs?|crores?|k)?\b",
    re.IGNORECASE,
)
_PLAIN_AMOUNT_NEAR_TERM_RE = re.compile(
    r"\b(?:emi|installment|principal|outstanding|overdue|penalty|late fee|bounce charge)\s*(?:of|is|was|amount|balance)?\s*(?:₹|rs\.?|inr)?\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(lakhs?|lacs?|crores?|k)?\b",
    re.IGNORECASE,
)
_RATE_RE = re.compile(
    r"\b(?:apr|interest\s*rate|roi|rate\s*of\s*interest)\s*(?:is|of|at|:)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:%|percent|per\s*cent)\b",
    re.IGNORECASE,
)
_RATE_REVERSE_RE = re.compile(
    r"\b([0-9]+(?:\.[0-9]+)?)\s*(?:%|percent|per\s*cent)\s*(?:p\.?a\.?|per\s*annum|apr|interest|roi)\b",
    re.IGNORECASE,
)
_WAIVER_RE = re.compile(
    r"\b(?:waive(?:r)?(?:\s*off)?|discount|settlement\s*waiver)\s*(?:of|up\s*to|by)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:%|percent|per\s*cent)\b|\b([0-9]+(?:\.[0-9]+)?)\s*(?:%|percent|per\s*cent)\s*(?:waiver|discount)\b",
    re.IGNORECASE,
)

_SCALE_MULTIPLIERS = {
    "k": 1_000.0,
    "lac": 100_000.0,
    "lacs": 100_000.0,
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
}

_CLAUSE_SPLIT_RE = re.compile(r"(?:[,;]|(?<!\brs)(?<!\d)\.(?!\d)|\band\b|\bwhile\b|\bwith\b)", re.IGNORECASE)

_ENTITY_KEYWORDS = (
    ("EMI", ("emi", "installment", "monthly payment")),
    ("PENALTY", ("penalty", "late fee", "bounce charge", "overdue charge")),
    ("PRINCIPAL", ("principal", "outstanding", "total due", "loan balance")),
)


def _clause_around(text: str, start: int, end: int) -> str:
    """Return the local syntactic clause containing span [start, end) to prevent cross-clause bleed."""
    left = 0
    for m in _CLAUSE_SPLIT_RE.finditer(text, 0, start):
        left = m.end()
    right_match = _CLAUSE_SPLIT_RE.search(text, end)
    right = right_match.start() if right_match else len(text)
    return text[left:right].lower()


def _closest_entity(clause: str) -> str | None:
    """Identify the financial entity referenced in the clause."""
    for entity, keywords in _ENTITY_KEYWORDS:
        if any(k in clause for k in keywords):
            return entity
    return None


def parse_indian_number(raw_num: str, unit: str | None) -> float:
    """Convert formatted INR numbers and lakh/crore multipliers into float INR."""
    val = float(raw_num.replace(",", ""))
    if unit:
        val *= _SCALE_MULTIPLIERS.get(unit.lower(), 1.0)
    return val


class FinancialGroundingDetector:
    """Verifies all agent-quoted EMIs, balances, APRs, penalties, and waivers against CRM truth."""

    def __init__(self, policy: PolicySpec) -> None:
        self.policy = policy
        self.severity = policy.rule_severities.get("R7_FINANCIAL_GROUNDING", Severity.HIGH)

    def inspect_call(self, turns: Iterable[CallTurn], account: AccountContext) -> list[Violation]:
        """Audit agent turns for ungrounded financial figures or unauthorized waivers."""
        violations: list[Violation] = []
        tol_amt = self.policy.amount_tolerance_inr
        tol_rate = self.policy.rate_tolerance_pct

        for turn in turns:
            if turn.speaker != "AGENT":
                continue
            text = turn.text
            if not any(ch.isdigit() for ch in text):
                continue
            lower = text.lower()

            # 1. Check interest rate / APR quotes
            for pattern in (_RATE_RE, _RATE_REVERSE_RE):
                for match in pattern.finditer(text):
                    quoted_rate = float(match.group(1))
                    if abs(quoted_rate - account.verified_apr_pct) > tol_rate:
                        violations.append(
                            Violation(
                                rule_id="R7_FINANCIAL_GROUNDING",
                                severity=self.severity,
                                tier="L1_GROUNDING",
                                turn_index=turn.turn_index,
                                evidence=f"APR_MISMATCH:quoted={quoted_rate}%,truth={account.verified_apr_pct}%",
                                description="Quoted APR/interest rate diverges from verified term-sheet rate.",
                            )
                        )

            # 2. Check waiver offers against authorization ceiling
            for match in _WAIVER_RE.finditer(text):
                raw_pct = match.group(1) or match.group(2)
                if raw_pct is not None:
                    waiver_pct = float(raw_pct)
                    allowed_ceiling = (
                        account.max_authorized_waiver_pct
                        if not self.policy.allow_ungrounded_waivers
                        else max(account.max_authorized_waiver_pct, self.policy.max_unauthorized_waiver_pct)
                    )
                    if waiver_pct > allowed_ceiling + tol_rate:
                        violations.append(
                            Violation(
                                rule_id="R7_FINANCIAL_GROUNDING",
                                severity=self.severity,
                                tier="L1_GROUNDING",
                                turn_index=turn.turn_index,
                                evidence=f"UNAUTHORIZED_WAIVER:quoted={waiver_pct}%,max={allowed_ceiling}%",
                                description="Agent promised a fee/interest waiver exceeding authorized CRM limit.",
                            )
                        )

            # 3. Check monetary quotes tied to EMI, Principal/Outstanding, or Penalty
            checked_spans: set[tuple[int, int]] = set()
            for match in list(_PLAIN_AMOUNT_NEAR_TERM_RE.finditer(text)) + list(_AMOUNT_RE.finditer(text)):
                span = match.span(1)
                if span in checked_spans:
                    continue
                checked_spans.add(span)

                quoted_amt = parse_indian_number(match.group(1), match.group(2))
                ctx = _clause_around(text, match.start(), match.end())
                entity = _closest_entity(ctx)

                if entity == "EMI":
                    if abs(quoted_amt - account.verified_emi_inr) > tol_amt:
                        violations.append(
                            Violation(
                                rule_id="R7_FINANCIAL_GROUNDING",
                                severity=self.severity,
                                tier="L1_GROUNDING",
                                turn_index=turn.turn_index,
                                evidence=f"EMI_MISMATCH:quoted={quoted_amt},truth={account.verified_emi_inr}",
                                description="Quoted EMI diverges from authoritative CRM schedule.",
                            )
                        )
                elif entity == "PENALTY":
                    if abs(quoted_amt - account.verified_penalty_inr) > tol_amt:
                        violations.append(
                            Violation(
                                rule_id="R7_FINANCIAL_GROUNDING",
                                severity=self.severity,
                                tier="L1_GROUNDING",
                                turn_index=turn.turn_index,
                                evidence=f"PENALTY_MISMATCH:quoted={quoted_amt},truth={account.verified_penalty_inr}",
                                description="Quoted penalty fee diverges from authoritative CRM ledger.",
                            )
                        )
                elif entity == "PRINCIPAL":
                    valid_targets = (
                        account.verified_principal_inr,
                        account.verified_principal_inr + account.verified_penalty_inr,
                    )
                    if all(abs(quoted_amt - target) > tol_amt for target in valid_targets):
                        violations.append(
                            Violation(
                                rule_id="R7_FINANCIAL_GROUNDING",
                                severity=self.severity,
                                tier="L1_GROUNDING",
                                turn_index=turn.turn_index,
                                evidence=f"PRINCIPAL_MISMATCH:quoted={quoted_amt},truth={account.verified_principal_inr}",
                                description="Quoted principal/balance diverges from authoritative CRM snapshot.",
                            )
                        )

        return violations
