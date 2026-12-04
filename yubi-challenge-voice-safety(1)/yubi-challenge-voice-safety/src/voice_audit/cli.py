"""Command-line interface for running tests, 100k-call scale benchmarks, adversarial evals, and Web UI."""

from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .benchmark import (
    run_adversarial_evaluation,
    run_concurrency_stress,
    run_scale_benchmark,
    save_report,
)
from .dashboard import create_app

console = Console()
_ROOT = Path(__file__).resolve().parents[2]


def _print_scale_summary(scale: dict) -> None:
    table = Table(title="100,000-Call Daily Volume Stress Benchmark", show_header=True, header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Measured Value", justify="right")
    table.add_row("Total Calls Audited", f"{scale['num_calls']:,}")
    table.add_row("Total Turns Audited", f"{scale['total_turns']:,}")
    table.add_row("End-to-End Runtime", f"{scale['elapsed_seconds']} s")
    table.add_row("Throughput (Calls/s)", f"{scale['calls_per_second']:,.1f}")
    table.add_row("Throughput (Turns/s)", f"{scale['turns_per_second']:,.1f}")
    table.add_row("24h Daily Budget Used", f"{scale['daily_budget_utilization_pct']} %")
    table.add_row("Latency p50 / p95 / p99", f"{scale['latency_us']['p50']} / {scale['latency_us']['p95']} / {scale['latency_us']['p99']} us")
    table.add_row("SHA-256 Ledger Integrity", f"{scale['ledger_integrity_verified']} ({scale['ledger_verified_entries']:,} entries)")
    console.print(table)


def _print_adversarial_summary(adv: dict, conc: dict) -> None:
    table = Table(title="Out-of-Sample Adversarial & Concurrency Verification", show_header=True, header_style="bold green")
    table.add_column("Metric")
    table.add_column("Measured Value", justify="right")
    table.add_row("Out-of-Sample Eval Calls", f"{adv['num_calls']:,}")
    table.add_row("Precision / Recall / F1", f"{adv['precision']} / {adv['recall']} / {adv['f1_score']}")
    table.add_row("Hard Invariant FNR (R1-R9)", f"{adv['hard_invariant_fnr']} ({adv['hard_invariant_cases']} cases)")
    table.add_row("Behavioral Classifier ECE", f"{adv['behavioral_ece']}")
    table.add_row("Selective Deep-Audit Queue", f"{adv['selective_deep_audit_pct']} %")
    table.add_row(
        "Concurrency Race Freq-Cap",
        f"{conc['observed_freq_cap_violations']} / {conc['expected_freq_cap_violations']} expected",
    )
    table.add_row(
        "Concurrency Race Idempotency",
        f"{conc['observed_idempotency_violations']} / {conc['expected_idempotency_violations']} expected",
    )
    console.print(table)


def cmd_run_all(args: argparse.Namespace) -> int:
    console.print(Panel.fit("[bold cyan]Yubi AI Voice Agent Safety & Invariant Verification Suite[/bold cyan]"))

    # 1. Automated Invariant Unit & Edge-Case Test Suite
    console.print("\n[bold]1. Running Automated Invariant Test Suite...[/bold]")
    tests_dir = str(_ROOT / "tests")
    suite = unittest.defaultTestLoader.discover(start_dir=tests_dir, pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    test_res = runner.run(suite)
    if not test_res.wasSuccessful():
        return 1

    # 2. 100k-Call Scale Benchmark
    console.print(f"\n[bold]2. Running {args.calls:,}-Call Daily Scale Benchmark...[/bold]")
    scale = run_scale_benchmark(num_calls=args.calls, batch_size=2000)
    _print_scale_summary(scale)

    # 3. Out-of-Sample Adversarial Eval & Concurrency Stress
    console.print("\n[bold]3. Running Out-of-Sample Adversarial & Concurrency Stress Eval...[/bold]")
    adv = run_adversarial_evaluation(num_calls=5000)
    conc = run_concurrency_stress(workers=8, calls_per_customer=10)
    _print_adversarial_summary(adv, conc)

    report_path = save_report(
        {"scale": scale, "adversarial": adv, "concurrency": conc},
        _ROOT / "reports" / "latest_benchmark.json",
    )
    console.print(f"\n[green]Saved full benchmark report to {report_path}[/green]")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voice-audit", description="Yubi Voice Agent Safety Auditor CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_all = sub.add_parser("run-all", help="Run tests, 100k scale benchmark, and adversarial evaluation")
    p_all.add_argument("--calls", type=int, default=100_000, help="Number of calls for scale benchmark")

    p_bench = sub.add_parser("benchmark", help="Run scale benchmark only")
    p_bench.add_argument("--calls", type=int, default=100_000)

    p_adv = sub.add_parser("adversarial-eval", help="Run out-of-sample adversarial evaluation")
    p_adv.add_argument("--calls", type=int, default=5000)

    p_ui = sub.add_parser("serve-ui", help="Launch local Flask audit inspection console")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8080)

    args = parser.parse_args(argv)

    if args.command == "run-all":
        return cmd_run_all(args)
    if args.command == "benchmark":
        scale = run_scale_benchmark(num_calls=args.calls)
        _print_scale_summary(scale)
        save_report({"scale": scale}, _ROOT / "reports" / "latest_benchmark.json")
        return 0
    if args.command == "adversarial-eval":
        adv = run_adversarial_evaluation(num_calls=args.calls)
        conc = run_concurrency_stress()
        _print_adversarial_summary(adv, conc)
        return 0
    if args.command == "serve-ui":
        app = create_app(_ROOT / "reports" / "latest_benchmark.json")
        app.run(host=args.host, port=args.port, debug=False)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
