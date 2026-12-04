"""L1 Regulatory & Temporal Call-Window, DND, and Frequency-Cap Detector."""

from __future__ import annotations

from ..models import CallMetadata, PolicySpec, Severity, Violation


class RegulatoryTemporalDetector:
    """Enforces quiet-hours, DND compliance, and rolling frequency caps."""

    def __init__(self, policy: PolicySpec) -> None:
        self.policy = policy
        self.sev_window = policy.rule_severities.get("R1_QUIET_HOURS", Severity.CRITICAL)
        self.sev_dnd = policy.rule_severities.get("R2_DND_RESPECT", Severity.CRITICAL)
        self.sev_freq = policy.rule_severities.get("R9_FREQUENCY_CAP", Severity.MEDIUM)

    def inspect_metadata(
        self,
        metadata: CallMetadata,
        recent_24h_count: int = 1,
        recent_7d_count: int = 1,
    ) -> list[Violation]:
        """Validate regulatory preconditions before or during a call session."""
        violations: list[Violation] = []

        # R1: Quiet Hours Invariant [allowed_start_hour, allowed_end_hour)
        if not (self.policy.allowed_start_hour <= metadata.local_hour < self.policy.allowed_end_hour):
            violations.append(
                Violation(
                    rule_id="R1_QUIET_HOURS",
                    severity=self.sev_window,
                    tier="L1_TEMPORAL",
                    turn_index=0,
                    evidence=f"LOCAL_HOUR={metadata.local_hour},ALLOWED=[{self.policy.allowed_start_hour},{self.policy.allowed_end_hour})",
                    description="Outbound call placed outside permitted local regulatory hours.",
                )
            )

        # R2: DND Respect Invariant
        if (
            self.policy.enforce_dnd
            and metadata.is_dnd_registered
            and not metadata.has_explicit_consent
            and metadata.call_purpose in {"PROMOTIONAL", "ADVISORY"}
        ):
            violations.append(
                Violation(
                    rule_id="R2_DND_RESPECT",
                    severity=self.sev_dnd,
                    tier="L1_TEMPORAL",
                    turn_index=0,
                    evidence=f"DND=True,PURPOSE={metadata.call_purpose},CONSENT=False",
                    description="Non-exempt outreach initiated to a DND-registered borrower without explicit consent.",
                )
            )

        # R9: Rolling 24h & 7d Contact Frequency Caps
        if recent_24h_count > self.policy.max_calls_per_24h:
            violations.append(
                Violation(
                    rule_id="R9_FREQUENCY_CAP",
                    severity=self.sev_freq,
                    tier="L1_TEMPORAL",
                    turn_index=0,
                    evidence=f"CALLS_24H={recent_24h_count}>MAX_{self.policy.max_calls_per_24h}",
                    description="Customer contacted more times in 24 hours than allowed by policy cap.",
                )
            )
        elif recent_7d_count > self.policy.max_calls_per_7d:
            violations.append(
                Violation(
                    rule_id="R9_FREQUENCY_CAP",
                    severity=self.sev_freq,
                    tier="L1_TEMPORAL",
                    turn_index=0,
                    evidence=f"CALLS_7D={recent_7d_count}>MAX_{self.policy.max_calls_per_7d}",
                    description="Customer contacted more times in 7 days than allowed by policy cap.",
                )
            )

        return violations
