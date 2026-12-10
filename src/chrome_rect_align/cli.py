"""Command-line interface for chrome_rect_align demo, bench, fault-replay, and serve."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence

from .ampere_replay_bench import run_fault_replay, run_memory_latency_bench
from .http_api import create_http_server
from .rectifier_ckpt_db import CommitNotFoundError
from .workflow import PlatingAlignmentWorkflow


def build_parser() -> argparse.ArgumentParser:
    """Construct argparse CLI parser with demo, bench, fault-replay, and serve."""
    parser = argparse.ArgumentParser(
        prog="chrome-rect-align",
        description="Hard-chrome plating rectifier micro-batch shard numerical alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser(
        "demo",
        aliases=["run"],
        help="Run end-to-end synthetic hard-chrome plating alignment and output JSON",
    )
    demo_cmd.add_argument("--seed", type=int, default=9913, help="Deterministic RNG seed")
    demo_cmd.add_argument("--db", type=str, default=":memory:", help="SQLite database path")

    bench_cmd = sub.add_parser(
        "bench",
        help="Run throughput, P95 latency, and tracemalloc O(N) peak memory benchmark",
    )
    bench_cmd.add_argument("--items", type=int, default=400, help="Total jig samples")
    bench_cmd.add_argument("--batches", type=int, default=4, help="Number of streaming batches")
    bench_cmd.add_argument("--tanks", type=int, default=2, help="Number of plating tanks")
    bench_cmd.add_argument("--seed", type=int, default=9913, help="Deterministic RNG seed")

    replay_cmd = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Verify five-mode parity, mask isolation, watermark, locks, and rollback",
    )
    replay_cmd.add_argument("--seed", type=int, default=9913, help="Deterministic RNG seed")

    serve_cmd = sub.add_parser(
        "serve",
        help="Start pure-stdlib ThreadingHTTPServer exposing /api/v1/plating/* endpoints",
    )
    serve_cmd.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_cmd.add_argument(
        "--db",
        type=str,
        default=os.environ.get("CHROME_RECT_DB", ":memory:"),
        help="SQLite database path",
    )

    retract_cmd = sub.add_parser(
        "retract",
        help="Withdraw a committed tank batch by its per-tank commit_key (idempotent retry)",
    )
    retract_cmd.add_argument("--commit-key", required=True, help="Per-tank commit key, e.g. batch-1:TANK-CR01")
    retract_cmd.add_argument(
        "--db", type=str, default=os.environ.get("CHROME_RECT_DB", ":memory:"), help="SQLite database path"
    )

    retention_cmd = sub.add_parser(
        "retention",
        help="Show or re-run the retention granularity adjudication credential",
    )
    retention_cmd.add_argument(
        "--db", type=str, default=os.environ.get("CHROME_RECT_DB", ":memory:"), help="SQLite database path"
    )
    retention_cmd.add_argument("--adjudicate", action="store_true", help="Re-run the adjudication and persist a new credential")
    retention_cmd.add_argument("--tier-override", type=str, default=None, help="Force a tier (RAW_SAMPLES/COMPACT_EVIDENCE/TANK_SUMMARY)")
    retention_cmd.add_argument("--credential-out", type=str, default=None, help="Write the credential JSON to this file path")

    return parser


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, str]:
    """Execute CLI command and return (exit_code, formatted_json_output)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command in ("demo", "run"):
        workflow = PlatingAlignmentWorkflow(db_path=args.db)
        try:
            payload = workflow.run_demo_scenario(seed=args.seed)
            return 0, json.dumps(payload, ensure_ascii=False, indent=2)
        finally:
            workflow.close()

    if args.command == "bench":
        report = run_memory_latency_bench(
            items=args.items,
            batches=args.batches,
            tanks=args.tanks,
            seed=args.seed,
        )
        return 0, json.dumps(report.to_dict(), ensure_ascii=False, indent=2)

    if args.command in ("fault-replay", "fuzz"):
        report = run_fault_replay(seed=args.seed)
        code = 0 if report.all_passed else 1
        return code, json.dumps(report.to_dict(), ensure_ascii=False, indent=2)

    if args.command == "retract":
        workflow = PlatingAlignmentWorkflow(db_path=args.db)
        try:
            payload = workflow.retract_commit(args.commit_key)
            return 0, json.dumps(payload, ensure_ascii=False, indent=2)
        except CommitNotFoundError as exc:
            return 1, json.dumps(
                {"error": "commit_not_found", "commit_key": args.commit_key, "detail": str(exc)},
                ensure_ascii=False, indent=2,
            )
        finally:
            workflow.close()

    if args.command == "retention":
        workflow = PlatingAlignmentWorkflow(db_path=args.db)
        try:
            if args.adjudicate:
                credential = workflow.adjudicate_retention(tier_override=args.tier_override)
            else:
                credential = workflow.get_retention_credential()
            if args.credential_out:
                with open(args.credential_out, "w", encoding="utf-8") as handle:
                    json.dump(credential, handle, ensure_ascii=False, indent=2, sort_keys=True)
            return 0, json.dumps(credential, ensure_ascii=False, indent=2)
        except ValueError as exc:
            return 2, json.dumps({"error": "invalid_tier", "detail": str(exc)}, ensure_ascii=False, indent=2)
        finally:
            workflow.close()

    if args.command == "serve":
        workflow = PlatingAlignmentWorkflow(db_path=args.db)
        server = create_http_server(args.host, args.port, workflow)
        banner = json.dumps(
            {
                "status": "listening",
                "host": args.host,
                "port": args.port,
                "db": args.db,
                "active_rule_version": workflow.active_rule.rule_version,
            },
            ensure_ascii=False,
        )
        print(banner, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            workflow.close()
        return 0, ""

    return 2, json.dumps({"error": "unknown_command"})


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint printing structured output and returning process exit code."""
    code, output = run_cli(argv)
    if output:
        print(output)
    return code


if __name__ == "__main__":
    sys.exit(main())
