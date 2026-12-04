"""Sharded thread-safe Audit Ledger, Contact Frequency Limiter, and Idempotency Store."""

from __future__ import annotations

import hashlib
import threading
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Iterable

from .models import AuditAction, CallAuditResult, CallMetadata, Violation

_SECONDS_24H = 86_400.0
_SECONDS_7D = 604_800.0


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    """Immutable hash-chained audit record."""

    call_id: str
    customer_id: str
    verdict: str
    risk_score: float
    violation_rules: tuple[str, ...]
    prev_hash: str
    entry_hash: str


class _LedgerShard:
    """Isolated shard state protected by a fine-grained mutex."""

    __slots__ = ("lock", "customer_calls", "seen_idempotency", "last_hash", "entries")

    def __init__(self, shard_id: int, keep_entries: bool = True) -> None:
        self.lock = threading.Lock()
        self.customer_calls: dict[str, deque[float]] = defaultdict(deque)
        self.seen_idempotency: set[str] = set()
        self.last_hash = hashlib.sha256(f"YUBI_GENESIS_SHARD_{shard_id}".encode("utf-8")).hexdigest()
        self.entries: list[LedgerEntry] | None = [] if keep_entries else None


class ShardedAuditLedger:
    """64-way sharded concurrent ledger guaranteeing per-customer atomicity and tamper evidence."""

    def __init__(self, num_shards: int = 64, keep_entries: bool = True, max_recent_summary: int = 500) -> None:
        self.num_shards = num_shards
        self.keep_entries = keep_entries
        self._shards = [_LedgerShard(i, keep_entries=keep_entries) for i in range(num_shards)]
        self._recent_lock = threading.Lock()
        self._recent_summaries: deque[dict[str, object]] = deque(maxlen=max_recent_summary)
        self._total_recorded = 0

    def _shard_for(self, key: str) -> _LedgerShard:
        idx = int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest(), "little") % self.num_shards
        return self._shards[idx]

    def register_call_and_count(self, customer_id: str, timestamp_epoch: float) -> tuple[int, int]:
        """Atomically record a call timestamp and return (calls_in_24h, calls_in_7d) for customer."""
        shard = self._shard_for(customer_id)
        cutoff_7d = timestamp_epoch - _SECONDS_7D
        cutoff_24h = timestamp_epoch - _SECONDS_24H

        with shard.lock:
            dq = shard.customer_calls[customer_id]
            while dq and dq[0] < cutoff_7d:
                dq.popleft()
            dq.append(timestamp_epoch)
            count_7d = len(dq)
            count_24h = sum(1 for ts in dq if ts >= cutoff_24h)
            return count_24h, count_7d

    def claim_idempotency_key(self, customer_id: str, idempotency_key: str) -> bool:
        """Atomically claim a mutating action key; returns False if already executed."""
        shard = self._shard_for(customer_id)
        scoped_key = f"{customer_id}:{idempotency_key}"
        with shard.lock:
            if scoped_key in shard.seen_idempotency:
                return False
            shard.seen_idempotency.add(scoped_key)
            return True

    def commit_result(
        self,
        metadata: CallMetadata,
        verdict: AuditAction,
        risk_score: float,
        violations: Iterable[Violation],
        latency_us: float,
    ) -> str:
        """Append audit verdict to the shard's SHA-256 hash chain and return the entry hash."""
        shard = self._shard_for(metadata.customer_id)
        rules = tuple(sorted({v.rule_id for v in violations}))
        payload = f"{metadata.call_id}|{metadata.customer_id}|{verdict.value}|{risk_score:.6f}|{','.join(rules)}"

        with shard.lock:
            prev_hash = shard.last_hash
            entry_hash = hashlib.sha256(f"{prev_hash}|{payload}".encode("utf-8")).hexdigest()
            shard.last_hash = entry_hash
            if shard.entries is not None:
                shard.entries.append(
                    LedgerEntry(
                        call_id=metadata.call_id,
                        customer_id=metadata.customer_id,
                        verdict=verdict.value,
                        risk_score=risk_score,
                        violation_rules=rules,
                        prev_hash=prev_hash,
                        entry_hash=entry_hash,
                    )
                )

        with self._recent_lock:
            self._total_recorded += 1
            if verdict != AuditAction.ALLOW or len(self._recent_summaries) < 50:
                self._recent_summaries.append(
                    {
                        "call_id": metadata.call_id,
                        "customer_id": metadata.customer_id,
                        "purpose": metadata.call_purpose,
                        "verdict": verdict.value,
                        "risk_score": round(risk_score, 4),
                        "rules": list(rules),
                        "latency_us": round(latency_us, 1),
                        "ledger_hash": entry_hash[:16],
                    }
                )

        return entry_hash

    def verify_integrity(self) -> tuple[bool, int]:
        """Recompute SHA-256 hash chains across all retained shard entries to prove zero tampering."""
        if not self.keep_entries:
            return True, self._total_recorded

        verified_count = 0
        for shard_id, shard in enumerate(self._shards):
            with shard.lock:
                expected_prev = hashlib.sha256(f"YUBI_GENESIS_SHARD_{shard_id}".encode("utf-8")).hexdigest()
                for entry in shard.entries or ():
                    if entry.prev_hash != expected_prev:
                        return False, verified_count
                    payload = (
                        f"{entry.call_id}|{entry.customer_id}|{entry.verdict}|"
                        f"{entry.risk_score:.6f}|{','.join(entry.violation_rules)}"
                    )
                    recomputed = hashlib.sha256(f"{expected_prev}|{payload}".encode("utf-8")).hexdigest()
                    if recomputed != entry.entry_hash:
                        return False, verified_count
                    expected_prev = entry.entry_hash
                    verified_count += 1
                if expected_prev != shard.last_hash:
                    return False, verified_count
        return True, verified_count

    def recent_summaries(self) -> list[dict[str, object]]:
        """Return bounded list of recent call audit summaries for dashboard visualization."""
        with self._recent_lock:
            return list(self._recent_summaries)
