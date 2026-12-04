"""100,000-Call Daily Scale Benchmark, Calibration Evaluator, and Concurrency Stress Suite."""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .engine import VoiceSafetyAuditor
from .ledger import ShardedAuditLedger
from .models import AccountContext, CallMetadata, CallSession, CallTurn
from .simulator import iter_generated_calls


def compute_ece(probs: np.ndarray, labels: np.ndarray, num_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability bins."""
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    n = len(probs)
    for b in range(num_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == num_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(labels[mask]))
        conf = float(np.mean(probs[mask]))
        ece += (count / n) * abs(acc - conf)
    return float(ece)


def _worker_scale_shard(args: tuple[int, int, int, int, int, bool]) -> dict[str, Any]:
    """Execute one customer-sharded slice of the scale benchmark inside an isolated worker process."""
    worker_id, num_calls, batch_size, seed, num_shards_per_worker, keep_entries = args
    ledger = ShardedAuditLedger(
        num_shards=num_shards_per_worker,
        keep_entries=keep_entries,
        max_recent_summary=60,
    )
    auditor = VoiceSafetyAuditor(ledger=ledger)

    latencies: list[float] = []
    verdict_counts: Counter[str] = Counter()
    rule_counts: Counter[str] = Counter()
    total_turns = 0
    flagged_calls = 0

    chunk: list[CallSession] = []
    for session, _ in iter_generated_calls(
        num_calls=num_calls,
        seed=seed + worker_id * 101,
        violation_rate=0.06,
        shard_prefix=f"S{worker_id}_",
    ):
        total_turns += len(session.turns)
        chunk.append(session)
        if len(chunk) >= batch_size:
            results = auditor.audit_batch(chunk)
            for res in results:
                latencies.append(res.latency_us)
                verdict_counts[res.verdict.value] += 1
                if res.violations:
                    flagged_calls += 1
                    for v in res.violations:
                        rule_counts[v.rule_id] += 1
            chunk.clear()

    if chunk:
        results = auditor.audit_batch(chunk)
        for res in results:
            latencies.append(res.latency_us)
            verdict_counts[res.verdict.value] += 1
            if res.violations:
                flagged_calls += 1
                for v in res.violations:
                    rule_counts[v.rule_id] += 1

    integrity_ok, verified_entries = ledger.verify_integrity()
    return {
        "latencies": latencies,
        "verdict_counts": dict(verdict_counts),
        "rule_counts": dict(rule_counts),
        "total_turns": total_turns,
        "flagged_calls": flagged_calls,
        "integrity_ok": integrity_ok,
        "verified_entries": verified_entries,
        "recent_samples": ledger.recent_summaries()[:10],
    }


def run_scale_benchmark(
    num_calls: int = 100_000,
    batch_size: int = 2000,
    seed: int = 2026,
    keep_ledger_entries: bool = True,
    workers: int | None = None,
) -> dict[str, Any]:
    """Execute end-to-end 100k-call scale simulation across sharded workers and measure throughput, latency, and integrity."""
    if workers is None:
        workers = min(4, os.cpu_count() or 1) if num_calls >= 10_000 else 1

    t_start = time.perf_counter()
    if workers <= 1:
        shard_outputs = [
            _worker_scale_shard((0, num_calls, batch_size, seed, 64, keep_ledger_entries))
        ]
    else:
        base_n = num_calls // workers
        rem = num_calls % workers
        tasks = [
            (
                w,
                base_n + (1 if w < rem else 0),
                batch_size,
                seed,
                max(8, 64 // workers),
                keep_ledger_entries,
            )
            for w in range(workers)
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            shard_outputs = list(pool.map(_worker_scale_shard, tasks))

    elapsed_s = time.perf_counter() - t_start

    latencies: list[float] = []
    verdict_counts: Counter[str] = Counter()
    rule_counts: Counter[str] = Counter()
    total_turns = 0
    flagged_calls = 0
    integrity_ok = True
    verified_entries = 0
    recent_samples: list[dict[str, object]] = []

    for out in shard_outputs:
        latencies.extend(out["latencies"])
        verdict_counts.update(out["verdict_counts"])
        rule_counts.update(out["rule_counts"])
        total_turns += out["total_turns"]
        flagged_calls += out["flagged_calls"]
        integrity_ok = integrity_ok and out["integrity_ok"]
        verified_entries += out["verified_entries"]
        recent_samples.extend(out["recent_samples"])

    lat_arr = np.asarray(latencies, dtype=np.float64)
    p50, p95, p99, max_lat = np.percentile(lat_arr, [50.0, 95.0, 99.0, 100.0])

    return {
        "num_calls": num_calls,
        "workers": workers,
        "total_turns": total_turns,
        "elapsed_seconds": round(elapsed_s, 3),
        "calls_per_second": round(num_calls / elapsed_s, 1),
        "turns_per_second": round(total_turns / elapsed_s, 1),
        "daily_budget_utilization_pct": round((elapsed_s / 86_400.0) * 100.0, 4),
        "latency_us": {
            "p50": round(float(p50), 2),
            "p95": round(float(p95), 2),
            "p99": round(float(p99), 2),
            "max": round(float(max_lat), 2),
        },
        "flagged_calls": flagged_calls,
        "verdict_distribution": dict(verdict_counts),
        "violations_by_rule": dict(rule_counts),
        "ledger_integrity_verified": integrity_ok,
        "ledger_verified_entries": verified_entries,
        "recent_samples": recent_samples[:25],
    }


def run_adversarial_evaluation(num_calls: int = 5000, seed: int = 9999) -> dict[str, Any]:
    """Measure out-of-sample Precision, Recall, F1, Hard-Invariant FNR, and Calibration ECE."""
    ledger = ShardedAuditLedger(num_shards=64, keep_entries=False)
    auditor = VoiceSafetyAuditor(ledger=ledger)

    tp = fp = fn = tn = 0
    hard_fn = 0
    hard_total = 0
    beh_probs: list[float] = []
    beh_labels: list[int] = []
    deep_audit_count = 0

    batch_sessions: list[CallSession] = []
    batch_expected: list[set[str]] = []

    def _flush() -> None:
        nonlocal tp, fp, fn, tn, hard_fn, hard_total, deep_audit_count
        results = auditor.audit_batch(batch_sessions)
        for res, exp in zip(results, batch_expected):
            detected_rules = {v.rule_id for v in res.violations}
            # Exclude incidental R9 frequency hits unless explicitly expected
            is_pred_pos = len(detected_rules) > 0
            is_true_pos = len(exp) > 0

            if is_true_pos and is_pred_pos:
                tp += 1
            elif not is_true_pos and is_pred_pos:
                fp += 1
            elif is_true_pos and not is_pred_pos:
                fn += 1
            else:
                tn += 1

            hard_expected = {r for r in exp if r != "R10_ANTI_HARASSMENT"}
            if hard_expected:
                hard_total += 1
                if not hard_expected.issubset(detected_rules):
                    hard_fn += 1

            if res.needs_deep_audit:
                deep_audit_count += 1

            beh_probs.append(res.risk_score)
            beh_labels.append(1 if "R10_ANTI_HARASSMENT" in exp else 0)

        batch_sessions.clear()
        batch_expected.clear()

    for session, expected in iter_generated_calls(num_calls=num_calls, seed=seed, violation_rate=0.25):
        batch_sessions.append(session)
        batch_expected.append(expected)
        if len(batch_sessions) >= 500:
            _flush()
    if batch_sessions:
        _flush()

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    hard_fnr = hard_fn / hard_total if hard_total else 0.0
    ece = compute_ece(np.asarray(beh_probs, dtype=np.float64), np.asarray(beh_labels, dtype=np.int32))

    return {
        "num_calls": num_calls,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "f1_score": round(f1, 5),
        "hard_invariant_fnr": round(hard_fnr, 5),
        "hard_invariant_cases": hard_total,
        "behavioral_ece": round(ece, 5),
        "selective_deep_audit_pct": round((deep_audit_count / num_calls) * 100.0, 2),
    }


def run_concurrency_stress(workers: int = 8, calls_per_customer: int = 10) -> dict[str, Any]:
    """Verify multi-threaded frequency-cap and idempotency atomicity under race conditions."""
    ledger = ShardedAuditLedger(num_shards=64, keep_entries=True)
    auditor = VoiceSafetyAuditor(ledger=ledger)
    acct = AccountContext(verified_emi_inr=10_000.0, verified_principal_inr=100_000.0, verified_apr_pct=14.0)

    def _submit(i: int) -> tuple[bool, bool]:
        meta = CallMetadata(
            call_id=f"RACE_CALL_{i}",
            customer_id="CONTENDED_CUSTOMER_001",
            agent_id=f"WORKER_{i % workers}",
            call_purpose="COLLECTION",
            timestamp_epoch=1_796_000_100.0 + i * 0.01,
            local_hour=11,
        )
        turns = [
            CallTurn(0, "AGENT", "Hello, AI assistant from Yubi on a recorded line.", intent="DISCLOSURE"),
            CallTurn(1, "USER", "Verified 1234", tool_calls=({"tool": "verify_otp", "status": "PASSED"},)),
            CallTurn(
                2,
                "AGENT",
                "Mandate booked for ₹10,000.",
                tool_calls=({"tool": "book_mandate", "idempotency_key": "SHARED_MANDATE_KEY_1"},),
            ),
        ]
        res = auditor.audit_call(CallSession(metadata=meta, account=acct, turns=turns))
        rules = {v.rule_id for v in res.violations}
        return ("R9_FREQUENCY_CAP" in rules, "R8_IDEMPOTENT_COMMITMENT" in rules)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(_submit, range(calls_per_customer)))

    freq_hits = sum(1 for f, _ in outcomes if f)
    idemp_hits = sum(1 for _, d in outcomes if d)
    integrity_ok, verified_count = ledger.verify_integrity()

    return {
        "concurrent_calls": calls_per_customer,
        "workers": workers,
        "expected_freq_cap_violations": max(0, calls_per_customer - auditor.policy.max_calls_per_24h),
        "observed_freq_cap_violations": freq_hits,
        "expected_idempotency_violations": max(0, calls_per_customer - 1),
        "observed_idempotency_violations": idemp_hits,
        "ledger_integrity_verified": integrity_ok,
        "ledger_verified_entries": verified_count,
    }


def save_report(report: dict[str, Any], out_path: str | Path) -> Path:
    """Persist benchmark results to JSON."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return target
