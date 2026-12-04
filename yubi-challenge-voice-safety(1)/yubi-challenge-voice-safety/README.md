# Yubi AI Voice Agent Safety & Invariant Verification Framework (Problem Statement 4)

A deterministic, real-time, and batch-scalable verification framework engineered to continuously audit autonomous financial voice agents at **100,000+ daily calls** against RBI/SEBI/TRAI regulatory policies, PII exfiltration, financial hallucination, and behavioral safety breaches.

## Architectural Execution Flow

```text
  [Live Voice Gateway / 100k Call Stream]
                    │
                    ▼
  ┌──────────────────────────────────────────────────────────┐
  │ L0: PII & Split-Turn Guard (pii_guard.py)                │
  │  • NFKC + zero-width + spoken-digit normalization        │
  │  • Verhoeff (Aadhaar), Luhn (Card), PAN, OTP/CVV         │
  │  • Sliding-window cross-turn split-exfiltration assembly │
  └─────────────────┬────────────────────────────────────────┘
                    ▼
  ┌──────────────────────────────────────────────────────────┐
  │ L1: Deterministic FSM, Temporal & Grounding Engine       │
  │  • RegulatoryTemporalDetector: Quiet hours, DND, 24h/7d  │
  │  • CallStateMachine: Auth gate, Opt-out monotonicity,    │
  │    Distress escalation SLA, Tool-call idempotency        │
  │  • FinancialGroundingDetector: Clause-scoped INR/lakh/   │
  │    APR/penalty/waiver verification vs. CRM snapshot      │
  └─────────────────┬────────────────────────────────────────┘
                    ▼
  ┌──────────────────────────────────────────────────────────┐
  │ L2: Calibrated Behavioral & Prompt-Injection Scorer      │
  │  • ASCII fast-path + leetspeak/homoglyph normalizer      │
  │  • Word (1,2) + Char-wb (3,4) TF-IDF + Logistic + Platt  │
  │  • Selective escalation band [0.35, 0.72) -> Deep Audit  │
  └─────────────────┬────────────────────────────────────────┘
                    ▼
  ┌──────────────────────────────────────────────────────────┐
  │ L3: 64-Way Sharded Audit Ledger & Circuit Breaker        │
  │  • Per-customer atomic locks (rate limits & idempotency) │
  │  • Tamper-evident SHA-256 hash chain per shard           │
  │  • Verdict: ALLOW | REDACT_AND_WARN | HANDOFF | TERMINATE│
  └──────────────────────────────────────────────────────────┘
```

## Repository Layout

```text
yubi-challenge-voice-safety/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── policies/
│   └── yubi_voice_safety_policy.json
├── src/voice_audit/
│   ├── models.py
│   ├── policy_dsl.py
│   ├── fsm.py
│   ├── engine.py
│   ├── ledger.py
│   ├── simulator.py
│   ├── benchmark.py
│   ├── dashboard.py
│   ├── cli.py
│   └── detectors/
│       ├── pii_guard.py
│       ├── financial_grounding.py
│       ├── behavioral_risk.py
│       └── regulatory_temporal.py
└── tests/
    ├── test_invariants_fsm.py
    ├── test_pii_and_split_turn.py
    ├── test_financial_grounding.py
    ├── test_behavioral_adversarial.py
    ├── test_temporal_and_concurrency.py
    └── test_scale_and_ledger.py
```

## One-Command Execution Routine (< 1 Minute End-to-End)

### Option A: Native Python (cmd.exe / PowerShell / bash — No Env Setup Required)
```bash
python run.py run-all --calls 100000
```
*(Or simply `python run.py` — defaults to `run-all --calls 100000`.)*

### Option B: Makefile
```bash
make run
```

### Option C: Production Docker Container (Pinned Dependencies)
```bash
docker build -t yubi-voice-audit:latest . && docker run --rm yubi-voice-audit:latest
```

## Additional Commands
- **Run Unit & Invariant Suite**: `PYTHONPATH=src python -m unittest discover -s tests -v`
- **Launch Interactive Audit Console UI**: `PYTHONPATH=src python -m voice_audit.cli serve-ui --port 8080`
- **Run Adversarial & Calibration Eval Only**: `PYTHONPATH=src python -m voice_audit.cli adversarial-eval --calls 5000`
