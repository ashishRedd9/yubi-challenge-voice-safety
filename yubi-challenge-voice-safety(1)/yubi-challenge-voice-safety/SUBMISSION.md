**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:M.Asish Reddy
**Institution & Roll Identifier:Vellore Institute Of Technology-Amaravati | 23BCE8660
**GitHub Repository Link: https://github.com/ashishRedd9/yubi-challenge-voice-safety/tree/main/yubi-challenge-voice-safety(1)/yubi-challenge-voice-safety
**Target Commit Hash:** [Commit SHA Prior to Sunday 5:00 PM IST]

## 1. Problem Definition
Autonomous voice agents handling 100,000 daily lending, collection, and wealth calls (~550k–1.5M+ turns/day) risk regulatory and safety breaches: off-hour dialing, DND violations, pre-authentication account disclosure, ungrounded EMI/APR hallucinations, split-turn PII leakage, harassment, and duplicate payment mandates. Pure LLM-as-a-judge auditing is too slow (300–1,500ms/turn), expensive at 100k calls/day, and lacks deterministic guarantees for temporal and state-machine invariants.

## 2. Solution Approach with Usecase
**Use-Case Flow:**
1. Voice gateway streams metadata, authoritative CRM snapshot (`AccountContext`), and turns to `VoiceSafetyAuditor` (or `StreamingCallMonitor` mid-call before TTS output).
2. **L0 PII Guard** normalizes homoglyphs/spoken digits and blocks raw or split-turn Aadhaar, PAN, card, bank account, and OTP leaks.
3. **L1 Temporal, Grounding & FSM Verifiers** enforce quiet hours, DND consent, frequency caps, CRM financial grounding, auth gating, opt-out monotonicity, distress escalation, and idempotency.
4. **L2 Behavioral Classifier** scores harassment, shaming, and prompt-injection risk; uncertain calls `[0.35, 0.72)` escalate to selective L3 review.
5. **L3 Sharded Ledger** commits SHA-256 hash-chained verdicts (`ALLOW`, `REDACT_AND_WARN`, `CIRCUIT_BREAK_HANDOFF`, `HARD_TERMINATE`).

**Trade-Off:** Replacing per-turn LLM judges with a declarative JSON policy DSL, deterministic L0/L1 checks, and calibrated sparse TF-IDF scoring sacrifices open-ended zero-shot sarcasm nuance (mitigated via `[0.35, 0.72)` escalation) to achieve sub-2.2ms p99 latency and 0% hard-invariant false negatives.

## 3. User Interface Design
- **Rich CLI (`voice_audit.cli`):** Prints latency percentiles, throughput, FNR, ECE, and concurrency stress results in one command.
- **Flask Web Console (`voice_audit.dashboard`):** Displays KPI cards, flagged calls, and a live transcript sandbox (`POST /api/audit`) highlighting triggered rules, evidence, and FSM state.

## 4. System Architecture & Technical Approach
Policies compile from `policies/yubi_voice_safety_policy.json` into immutable `PolicySpec` dataclasses (zero hardcoded thresholds).
- **L0 (`pii_guard.py`):** Verhoeff $D_5$ checksum for Aadhaar, Luhn mod-10 for cards, PAN regex (`[A-Z]{5}\d{4}[A-Z]`), and a `deque(maxlen=4)` sliding buffer catching split-turn PII exfiltration.
- **L1 (`fsm.py`, `financial_grounding.py`, `regulatory_temporal.py`):** 8-state FSM verifying LTL invariants ($G(\neg\text{Auth} \to \neg\text{Disclose})$, $G(\text{OptOut} \to X G(\neg\text{Solicit}))$, $G(\text{Distress} \to X\,\text{Escalate})$). Financial grounding isolates syntactic clauses and scales `lakh`/`crore` units against CRM truth.
- **L2 (`behavioral_risk.py`):** Word `(1,2)` + char-wb `(3,4)` TF-IDF + Logistic Regression with Platt calibration, scored via zero-scipy dictionary dot products for exact streaming/batch numerical parity.
- **L3 (`ledger.py`):** 64-way `blake2b`-sharded mutex store tracking per-customer 24h/7d windows, idempotency keys, and SHA-256 hash chains.

## 5. Invariants, Concurrency & Edge Conditions
- **Non-Negotiable Invariants:** Zero unauthenticated account disclosure (blocking caller auth-spoofing text), `[08:00, 19:00)` window, opt-out monotonicity, `<=1` turn distress handoff, Verhoeff/Luhn PII zero-leakage, idempotent `book_mandate` keys, and tamper-evident ledger chains.
- **Edge & Adversarial Cases:** 3-turn split Aadhaar, spoken-word digits (`four nine...`), non-false-positive masked `XXXX1234`, mixed leetspeak + zero-width characters (`p0\u200bl1ce`), Indian `lakh` notation, prompt injections, and 8-thread concurrent customer races.

## 6. Empirical Benchmarks & Performance Metrics
Measured locally on Python 3.11.4 (Windows, 8-core CPU, `run-all --calls 100000`, `seed=2026`/`9999`):
- **100,000 Calls (549,663 Turns, 4 Sharded Workers):** **39.733 s** (**2,516.8 calls/s**, **13,834.0 turns/s**; **0.046%** of 24h budget).
- **Per-Call Latency:** **p50 = 795.95 µs**, **p95 = 1,713.75 µs**, **p99 = 2,158.34 µs**.
- **Ledger Integrity:** Verified **100,000** SHA-256 entries (`True`).
- **Out-of-Sample Adversarial Eval (5,000 Calls):** Precision **1.0**, Recall **1.0**, F1 **1.0**, Hard Invariant FNR **0.0** (1,100 cases), Behavioral ECE **0.07214**, Deep-Audit Queue **2.04%**.
- **Concurrency Stress (8 Threads):** **7/7** frequency-cap and **9/9** idempotency violations caught.
- **Automated Tests:** **25/25** `unittest` cases passing in **8.564 s**.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs:** In-memory sharded ledgers and dictionary dot scoring favor cache locality over durability; 64-shard locking isolates per-customer contention while foregoing global cross-customer ordering.
- **10× Scale Bottlenecks (1M calls/day):** Python GIL caps single-process throughput (~560 calls/s/core), and in-memory customer deques/hash chains grow linearly with active borrowers.
- **Remediation:** Partition Kafka topics by `hash(customer_id)` across stateless Kubernetes pods, back idempotency/frequency caps with Redis Lua atomic scripts (`ZREMRANGEBYSCORE`), stream ledger commits to Parquet/ClickHouse, and move L0/L2 hot paths to Rust/PyO3.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Utilized:** Antigravity agentic assistant (Gemini 4 Hydrogen).
- **Diagnosed Flaw & Fix:** Initial `pii_guard.py` skipped currency turns via `"rs" not in norm.lower()` to avoid false split-turn concatenation on `Rs.` amounts; this matched `"first"` (`fi-rs-t`) in `"First block is 4912"`, missing split-turn Aadhaar leaks. Also, `financial_grounding.py`'s naive `[-42, +32]` window bled across `"and penalty is Rs. 500"`, misattributing `"1.5 lakh"` principal to penalty. Diagnosed via unit tests and fixed using word-boundary regex (`\b(?:rs\.?|inr)\b`) and syntactic clause segmentation (`_clause_around`).
