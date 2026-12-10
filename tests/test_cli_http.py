"""Unit and smoke tests for chrome_rect_align CLI commands and HTTP API routes."""

from __future__ import annotations

import json
import threading
import unittest
from urllib.request import urlopen

from chrome_rect_align.cli import run_cli
from chrome_rect_align.http_api import PlatingHttpRouter, create_http_server
from chrome_rect_align.workflow import PlatingAlignmentWorkflow


class TestCliAndHttpApi(unittest.TestCase):
    """Verify CLI demo/bench/fault-replay and HTTP endpoints including rollback and 404."""

    def test_cli_demo_outputs_valid_alignment_summary(self) -> None:
        code, stdout = run_cli(["demo", "--seed", "9913"])
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertTrue(payload["parity_passed"])
        self.assertLess(payload["parity_max_delta"], 1e-12)
        self.assertEqual(payload["active_rule_version"], 1)
        self.assertGreater(payload["active_samples"], 0)
        self.assertGreater(payload["quarantined_future"], 0)

    def test_cli_bench_outputs_throughput_and_memory(self) -> None:
        code, stdout = run_cli(["bench", "--items", "90", "--batches", "3", "--tanks", "2"])
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertEqual(payload["items"], 90)
        self.assertGreater(payload["throughput_items_per_sec"], 0.0)
        self.assertGreater(payload["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_passes_with_zero_exit(self) -> None:
        code, stdout = run_cli(["fault-replay", "--seed", "9913"])
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertTrue(payload["all_passed"])
        self.assertEqual(payload["passed_count"], payload["total_count"])

    def test_http_healthz_routes_and_not_found(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            router = PlatingHttpRouter(wf)
            s_health, p_health = router.dispatch("GET", "/healthz")
            self.assertEqual(s_health, 200)
            self.assertEqual(p_health["status"], "ok")

            s_routes, p_routes = router.dispatch("GET", "/routes")
            self.assertEqual(s_routes, 200)
            paths = {r["path"] for r in p_routes["routes"]}
            self.assertIn("/api/v1/plating/jigs", paths)
            self.assertIn("/api/v1/plating/state", paths)
            self.assertIn("/api/v1/plating/audit", paths)
            self.assertIn("/api/v1/plating/rollback", paths)

            s_404, p_404 = router.dispatch("GET", "/api/v1/plating/unknown")
            self.assertEqual(s_404, 404)
            self.assertEqual(p_404["error"], "not_found")
        finally:
            wf.close()

    def test_http_jigs_state_audit_and_retract_lifecycle(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            router = PlatingHttpRouter(wf)
            req = {
                "commit_key": "http-batch-1",
                "watermark_ms": 10_000,
                "samples": [
                    {
                        "tank_id": "TANK-CR01",
                        "shard_id": "SHARD-A",
                        "jig_id": "J1",
                        "sample_seq": 1,
                        "sample_ts_ms": 9500,
                        "current_density_ma": 100_000_002.0,
                        "bath_temp_c": 55.0,
                    },
                    {
                        "tank_id": "TANK-CR01",
                        "shard_id": "SHARD-B",
                        "jig_id": "J2",
                        "sample_seq": 2,
                        "sample_ts_ms": 9600,
                        "current_density_ma": 100_000_004.0,
                        "bath_temp_c": 55.4,
                    },
                ],
            }
            s_post, p_post = router.dispatch("POST", "/api/v1/plating/jigs", req)
            self.assertEqual(s_post, 200)
            self.assertEqual(p_post["active_count"], 2)

            s_state, p_state = router.dispatch("GET", "/api/v1/plating/state")
            self.assertEqual(s_state, 200)
            self.assertEqual(len(p_state["checkpoints"]), 1)

            s_audit, p_audit = router.dispatch("GET", "/api/v1/plating/audit?limit=10")
            self.assertEqual(s_audit, 200)
            self.assertEqual(p_audit["summary"]["commit_count"], 1)

            s_ret, p_ret = router.dispatch(
                "POST", "/api/v1/plating/retract", {"commit_key": "http-batch-1:TANK-CR01"}
            )
            self.assertEqual(s_ret, 200)
            self.assertTrue(p_ret["retracted"])
            self.assertEqual(p_ret["checkpoint"]["active_count"], 0)
        finally:
            wf.close()

    def test_http_rollback_and_conflict_status_codes(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            router = PlatingHttpRouter(wf)
            s_reg, p_reg = router.dispatch(
                "POST",
                "/api/v1/plating/rollback",
                {
                    "register": {
                        "rule_version": 2,
                        "target_cd_ma": 100_000_020.0,
                        "burn_threshold": 2.9,
                    }
                },
            )
            self.assertEqual(s_reg, 200)
            self.assertEqual(p_reg["active_version"], 2)

            s_rb, p_rb = router.dispatch("POST", "/api/v1/plating/rollback", {"target_version": 1})
            self.assertEqual(s_rb, 200)
            self.assertEqual(p_rb["previous_version"], 2)
            self.assertEqual(p_rb["active_version"], 1)

            s_miss, _ = router.dispatch("POST", "/api/v1/plating/rollback", {"target_version": 77})
            self.assertEqual(s_miss, 404)

            s_bad, _ = router.dispatch("POST", "/api/v1/plating/jigs", b"{not-json")
            self.assertEqual(s_bad, 400)
        finally:
            wf.close()

    def test_ephemeral_localhost_http_server_smoke(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        server = create_http_server("127.0.0.1", 0, wf)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            wf.close()


if __name__ == "__main__":
    unittest.main()
