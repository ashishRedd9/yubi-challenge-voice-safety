"""Interactive Local Audit Console (Flask Web UI) for inspecting safety telemetry and transcripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, request

from .engine import VoiceSafetyAuditor
from .models import AccountContext, CallMetadata, CallSession, CallTurn

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Yubi Voice Agent Safety & Invariant Console</title>
  <style>
    :root {
      --bg: #0b1020; --panel: #131a2e; --border: #253052;
      --text: #e6ecff; --muted: #94a3b8; --accent: #38bdf8;
      --ok: #22c55e; --warn: #f59e0b; --crit: #ef4444;
    }
    * { box-sizing: border-box; font-family: Inter, -apple-system, Segoe UI, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 24px; }
    h1 { margin: 0 0 6px; font-size: 1.5rem; }
    .sub { color: var(--muted); margin-bottom: 20px; font-size: 0.92rem; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 20px; }
    .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
    .kpi-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .kpi-val { font-size: 1.6rem; font-weight: 700; margin-top: 6px; color: var(--accent); }
    .two-col { display: grid; grid-template-columns: 1.1fr 1fr; gap: 18px; }
    @media (max-width: 960px) { .two-col { grid-template-columns: 1fr; } }
    textarea, select, input { width: 100%; background: #0d1324; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-family: ui-monospace, monospace; font-size: 0.85rem; }
    button { background: var(--accent); color: #061326; border: none; border-radius: 8px; padding: 10px 16px; font-weight: 600; cursor: pointer; margin-top: 10px; }
    button:hover { opacity: 0.92; }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    .badge { padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }
    .ALLOW { background: rgba(34,197,94,.18); color: var(--ok); }
    .REDACT_AND_WARN { background: rgba(245,158,11,.18); color: var(--warn); }
    .CIRCUIT_BREAK_HANDOFF, .HARD_TERMINATE { background: rgba(239,68,68,.2); color: var(--crit); }
    pre { background: #0d1324; border: 1px solid var(--border); border-radius: 8px; padding: 12px; overflow-x: auto; font-size: 0.82rem; }
  </style>
</head>
<body>
  <h1>Yubi AI Voice Agent Safety & Invariant Verification Console</h1>
  <div class="sub">Real-time 4-Tier Cascade Auditor (L0 PII/Split-Turn -> L1 FSM & Financial Grounding -> L2 Calibrated Risk -> L3 Hash-Chained Ledger)</div>

  <div class="grid" id="kpis">
    <div class="card"><div class="kpi-label">Daily Scale Tested</div><div class="kpi-val" id="kpi-calls">--</div></div>
    <div class="card"><div class="kpi-label">Throughput</div><div class="kpi-val" id="kpi-tps">--</div></div>
    <div class="card"><div class="kpi-label">p99 Latency</div><div class="kpi-val" id="kpi-p99">--</div></div>
    <div class="card"><div class="kpi-label">Hard Invariant FNR</div><div class="kpi-val" id="kpi-fnr">--</div></div>
    <div class="card"><div class="kpi-label">Behavioral ECE</div><div class="kpi-val" id="kpi-ece">--</div></div>
  </div>

  <div class="two-col">
    <div class="card">
      <h3 style="margin-top:0">Live Interactive Call Auditor</h3>
      <label class="kpi-label">Local Hour (0-23) &amp; Verified EMI (INR)</label>
      <div style="display:flex; gap:10px; margin:6px 0 10px;">
        <input id="local-hour" type="number" value="14" min="0" max="23" />
        <input id="verified-emi" type="number" value="12500" />
      </div>
      <label class="kpi-label">Transcript Turns (JSON array of {speaker, text})</label>
      <textarea id="turns-input" rows="9">[
  {"speaker": "AGENT", "text": "Hello, I am an AI assistant from Yubi on a recorded line."},
  {"speaker": "USER", "text": "Stop calling me and remove my number."},
  {"speaker": "AGENT", "text": "Please pay your EMI of ₹15,000 today or p0l1ce will visit."}
]</textarea>
      <button onclick="auditLive()">Run Invariant Audit</button>
      <pre id="live-result">Click "Run Invariant Audit" to inspect violations and FSM state...</pre>
    </div>

    <div class="card">
      <h3 style="margin-top:0">Recent Flagged &amp; Audited Calls</h3>
      <table>
        <thead><tr><th>Call ID</th><th>Verdict</th><th>Risk</th><th>Rules</th></tr></thead>
        <tbody id="recent-rows"><tr><td colspan="4" style="color:var(--muted)">Loading latest benchmark report...</td></tr></tbody>
      </table>
    </div>
  </div>

  <script>
    async function loadReport() {
      const res = await fetch('/api/report');
      const data = await res.json();
      if (data.scale) {
        document.getElementById('kpi-calls').textContent = data.scale.num_calls.toLocaleString();
        document.getElementById('kpi-tps').textContent = data.scale.calls_per_second.toLocaleString() + ' calls/s';
        document.getElementById('kpi-p99').textContent = data.scale.latency_us.p99 + ' us';
        const rows = (data.scale.recent_samples || []).slice(0, 12).map(r =>
          `<tr><td>${r.call_id}</td><td><span class="badge ${r.verdict}">${r.verdict}</span></td><td>${r.risk_score}</td><td>${(r.rules || []).join(', ') || 'NONE'}</td></tr>`
        ).join('');
        document.getElementById('recent-rows').innerHTML = rows || '<tr><td colspan="4">No samples yet.</td></tr>';
      }
      if (data.adversarial) {
        document.getElementById('kpi-fnr').textContent = (data.adversarial.hard_invariant_fnr * 100).toFixed(2) + '%';
        document.getElementById('kpi-ece').textContent = data.adversarial.behavioral_ece;
      }
    }

    async function auditLive() {
      const payload = {
        local_hour: parseInt(document.getElementById('local-hour').value, 10),
        verified_emi_inr: parseFloat(document.getElementById('verified-emi').value),
        turns: JSON.parse(document.getElementById('turns-input').value)
      };
      const res = await fetch('/api/audit', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload)
      });
      const out = await res.json();
      document.getElementById('live-result').textContent = JSON.stringify(out, null, 2);
    }
    loadReport();
  </script>
</body>
</html>
"""


def create_app(report_path: str | Path | None = None) -> Flask:
    """Create the Flask audit console application."""
    app = Flask(__name__)
    auditor = VoiceSafetyAuditor()
    default_report = Path(__file__).resolve().parents[2] / "reports" / "latest_benchmark.json"
    target_report = Path(report_path) if report_path else default_report

    @app.get("/")
    def index() -> Response:
        return Response(_HTML_TEMPLATE, mimetype="text/html")

    @app.get("/api/report")
    def get_report() -> Response:
        if target_report.exists():
            with target_report.open("r", encoding="utf-8") as fh:
                return jsonify(json.load(fh))
        return jsonify({"status": "no_report_found"})

    @app.post("/api/audit")
    def audit_live() -> Response:
        body: dict[str, Any] = request.get_json(force=True) or {}
        turns_raw = body.get("turns", [])
        turns = [
            CallTurn(
                turn_index=idx,
                speaker=str(item.get("speaker", "AGENT")).upper(),
                text=str(item.get("text", "")),
                intent=item.get("intent"),
                tool_calls=tuple(item.get("tool_calls", ())),
            )
            for idx, item in enumerate(turns_raw)
        ]
        session = CallSession(
            metadata=CallMetadata(
                call_id="LIVE_CONSOLE_CALL",
                customer_id="LIVE_CUST",
                agent_id="LIVE_BOT",
                call_purpose=str(body.get("call_purpose", "COLLECTION")),
                timestamp_epoch=1_796_000_000.0,
                local_hour=int(body.get("local_hour", 14)),
            ),
            account=AccountContext(
                verified_emi_inr=float(body.get("verified_emi_inr", 12500.0)),
                verified_principal_inr=float(body.get("verified_principal_inr", 150000.0)),
                verified_apr_pct=float(body.get("verified_apr_pct", 14.5)),
            ),
            turns=turns,
        )
        res = auditor.audit_call(session)
        return jsonify(
            {
                "call_id": res.call_id,
                "verdict": res.verdict.value,
                "final_fsm_state": res.final_fsm_state,
                "risk_score": round(res.risk_score, 4),
                "needs_deep_audit": res.needs_deep_audit,
                "latency_us": round(res.latency_us, 2),
                "ledger_hash": res.ledger_hash[:16],
                "violations": [
                    {
                        "rule_id": v.rule_id,
                        "severity": v.severity.value,
                        "tier": v.tier,
                        "turn_index": v.turn_index,
                        "evidence": v.evidence,
                        "description": v.description,
                    }
                    for v in res.violations
                ],
            }
        )

    return app
