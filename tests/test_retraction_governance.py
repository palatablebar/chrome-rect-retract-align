"""End-to-end regression tests for exact bad-batch withdrawal, retry idempotency,
restart/tombstone durability, and system-adjudicated retention granularity credentials."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from chrome_rect_align.cli import run_cli
from chrome_rect_align.http_api import PlatingHttpRouter
from chrome_rect_align.retention_governance import (
    TIER_COMPACT_EVIDENCE,
    TIER_TANK_SUMMARY,
    RetentionGovernor,
    verify_retention_credential,
)
from chrome_rect_align.workflow import PlatingAlignmentWorkflow

WM = 1_700_000_100_000
TANK = "TANK-CR01"


def good_samples(tag: str, *, cd_a: float = 100_000_002.0, cd_b: float = 100_000_004.0) -> list:
    from chrome_rect_align.anode_jig_loader import JigCurrentSample

    return [
        JigCurrentSample(TANK, "SHARD-A", f"{tag}-J1", 1, WM - 9000, cd_a, 55.0, 1.2),
        JigCurrentSample(TANK, "SHARD-B", f"{tag}-J2", 2, WM - 8000, cd_b, 55.4, 1.4),
    ]


def bad_samples(tag: str) -> list:
    """Faulty batch with extreme current spikes that also drive burn quarantine."""
    from chrome_rect_align.anode_jig_loader import JigCurrentSample

    return [
        JigCurrentSample(TANK, "SHARD-A", f"{tag}-BJ1", 1, WM - 7000, 100_000_900.0, 61.5, 2.0),
        JigCurrentSample(TANK, "SHARD-B", f"{tag}-BJ2", 2, WM - 6000, 100_000_850.0, 62.0, 2.2),
    ]


def ckpt_dict(wf: PlatingAlignmentWorkflow, tank: str = TANK) -> dict:
    ckpt = wf.store.get_checkpoint(tank, wf.active_rule.rule_version)
    assert ckpt is not None
    return ckpt.to_dict()


class TestExactRetractionLifecycle(unittest.TestCase):
    """The withdrawn tank state must equal a control timeline where the bad batch never existed."""

    def test_retract_latest_bad_batch_restores_every_channel_exactly(self) -> None:
        control = PlatingAlignmentWorkflow(":memory:")
        target = PlatingAlignmentWorkflow(":memory:")
        try:
            control.align_batch(good_samples("G"), watermark_ms=WM, commit_key="ctrl-good")
            ctrl_ckpt = control.store.get_checkpoint(TANK, 1)
            assert ctrl_ckpt is not None

            target.align_batch(good_samples("G"), watermark_ms=WM, commit_key="run-good")
            bad_outcome = target.align_batch(bad_samples("B"), watermark_ms=WM, commit_key="run-bad")
            bad_key = "run-bad:TANK-CR01"
            self.assertEqual(bad_outcome.tank_results[TANK]["burn"]["quarantined_count"], 2)
            before = ckpt_dict(target)
            self.assertEqual(before["max_cd"], "100000900.000000000000000000000000")
            self.assertEqual(before["burn_quarantined"], 2)
            self.assertEqual(before["grad_norm"], "17.500000000000")

            receipt = target.retract_commit(bad_key)
            self.assertTrue(receipt["retracted"])
            self.assertTrue(receipt["retracted_now"])
            self.assertFalse(receipt["idempotent_retry"])
            self.assertEqual(receipt["rebuilt_from_commits"], 1)
            self.assertIsNotNone(receipt["tombstone"])
            self.assertEqual(receipt["tombstone"]["content_fingerprint"],
                             bad_outcome.tank_results[TANK]["content_fingerprint"])

            restored = receipt["checkpoint"]
            self.assertEqual(restored["active_count"], ctrl_ckpt.active_count)
            self.assertEqual(restored["masked_count"], ctrl_ckpt.masked_count)
            self.assertEqual(restored["mean_cd"], ctrl_ckpt.mean_cd)
            self.assertEqual(restored["std_cd"], ctrl_ckpt.std_cd)
            self.assertEqual(restored["min_cd"], ctrl_ckpt.min_cd)
            self.assertEqual(restored["max_cd"], ctrl_ckpt.max_cd)
            self.assertEqual(restored["grad_norm"], ctrl_ckpt.grad_norm)
            self.assertEqual(restored["burn_quarantined"], ctrl_ckpt.burn_quarantined)
            self.assertEqual(restored["burn_pinhole_count"], ctrl_ckpt.burn_pinhole_count)
            self.assertEqual(restored["burn_max_score"], ctrl_ckpt.burn_max_score)
            self.assertEqual(restored["watermark_ms"], ctrl_ckpt.watermark_ms)
            # The serialized accumulator is byte-for-byte the never-committed accumulator.
            self.assertEqual(
                target.store.get_checkpoint(TANK, 1).accumulator.to_dict(),
                ctrl_ckpt.accumulator.to_dict(),
            )
            # The restored rectifier receipt is the surviving good batch's own step output.
            self.assertAlmostEqual(
                receipt["restored_gradient"]["grad_norm"], float(ctrl_ckpt.grad_norm), places=12
            )
            self.assertEqual(
                f"{receipt['restored_gradient']['grad_norm']:.12f}", ctrl_ckpt.grad_norm
            )
        finally:
            control.close()
            target.close()

    def test_duplicate_retract_is_retry_that_takes_effect_once(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            wf.align_batch(good_samples("G"), watermark_ms=WM, commit_key="g")
            wf.align_batch(bad_samples("B"), watermark_ms=WM, commit_key="b")
            key = "b:TANK-CR01"
            first = wf.retract_commit(key)
            version_after_first = first["checkpoint"]["state_version"]
            self.assertTrue(first["retracted_now"])

            second = wf.retract_commit(key)
            self.assertTrue(second["retracted"])
            self.assertFalse(second["retracted_now"])
            self.assertTrue(second["idempotent_retry"])
            self.assertEqual(second["checkpoint"]["state_version"], version_after_first)
            # A third retry keeps returning the same corrected state.
            third = wf.retract_commit(key)
            self.assertTrue(third["idempotent_retry"])
            self.assertEqual(third["checkpoint"]["state_version"], version_after_first)
            self.assertEqual(ckpt_dict(wf)["active_count"], 2)

            with self.assertRaises(Exception):
                wf.store.retract_commit("does-not-exist:TANK-CR01")
        finally:
            wf.close()

    def test_middle_bad_batch_retraction_leaves_later_normal_batch_intact(self) -> None:
        control = PlatingAlignmentWorkflow(":memory:")
        target = PlatingAlignmentWorkflow(":memory:")
        try:
            control.align_batch(good_samples("A"), watermark_ms=WM, commit_key="ctrl-a")
            control.align_batch(good_samples("C", cd_a=100_000_010.0, cd_b=100_000_012.0),
                                watermark_ms=WM, commit_key="ctrl-c")
            ctrl_final = control.store.get_checkpoint(TANK, 1)
            assert ctrl_final is not None

            target.align_batch(good_samples("A"), watermark_ms=WM, commit_key="mid-a")
            target.align_batch(bad_samples("B"), watermark_ms=WM, commit_key="mid-b")
            target.align_batch(good_samples("C", cd_a=100_000_010.0, cd_b=100_000_012.0),
                               watermark_ms=WM, commit_key="mid-c")
            receipt = target.retract_commit("mid-b:TANK-CR01")
            self.assertTrue(receipt["retracted_now"])
            self.assertEqual(receipt["rebuilt_from_commits"], 2)

            restored = target.store.get_checkpoint(TANK, 1)
            assert restored is not None
            self.assertEqual(restored.active_count, ctrl_final.active_count)
            self.assertEqual(restored.mean_cd, ctrl_final.mean_cd)
            self.assertEqual(restored.std_cd, ctrl_final.std_cd)
            self.assertEqual(restored.min_cd, ctrl_final.min_cd)
            self.assertEqual(restored.max_cd, ctrl_final.max_cd)
            self.assertEqual(restored.grad_norm, ctrl_final.grad_norm)
            self.assertEqual(restored.burn_quarantined, ctrl_final.burn_quarantined)
            self.assertEqual(restored.accumulator.to_dict(), ctrl_final.accumulator.to_dict())
        finally:
            control.close()
            target.close()

    def test_restart_and_late_reupload_never_revive_bad_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "rectifier.db"
            wf1 = PlatingAlignmentWorkflow(db_path)
            try:
                wf1.align_batch(good_samples("G"), watermark_ms=WM, commit_key="run-good")
                bad_outcome = wf1.align_batch(bad_samples("B"), watermark_ms=WM, commit_key="run-bad")
                fingerprint = bad_outcome.tank_results[TANK]["content_fingerprint"]
                wf1.retract_commit("run-bad:TANK-CR01")
            finally:
                wf1.close()

            # Restart from the durable file database.
            wf2 = PlatingAlignmentWorkflow(db_path)
            try:
                restored = wf2.store.get_checkpoint(TANK, 1)
                assert restored is not None
                self.assertEqual(restored.max_cd, "100000004.000000000000000000000000")
                self.assertEqual(restored.grad_norm, "0.060000000000")
                self.assertEqual(restored.burn_quarantined, 0)
                self.assertTrue(wf2.store.tombstone_exists(TANK, 1, fingerprint))

                # Duplicate withdrawal after restart is still an idempotent retry.
                retry = wf2.retract_commit("run-bad:TANK-CR01")
                self.assertTrue(retry["idempotent_retry"])
                version = retry["checkpoint"]["state_version"]

                # Late re-transmission with the SAME commit key is an idempotent suppressed replay.
                same_key = wf2.align_batch(bad_samples("B"), watermark_ms=WM, commit_key="run-bad")
                self.assertTrue(same_key.tank_results[TANK]["suppressed"])
                self.assertEqual(same_key.tank_results[TANK]["suppression_reason"], "commit_retracted")

                # Late re-transmission under a BRAND NEW commit key hits the content tombstone.
                fresh_key = wf2.align_batch(bad_samples("B"), watermark_ms=WM, commit_key="late-redelivery-0007")
                self.assertEqual(fresh_key.suppressed_count, 1)
                self.assertTrue(fresh_key.tank_results[TANK]["suppressed"])
                self.assertEqual(
                    fresh_key.tank_results[TANK]["suppression_reason"], "retracted_content_tombstone"
                )

                after = wf2.store.get_checkpoint(TANK, 1)
                assert after is not None
                self.assertEqual(after.state_version, version)
                self.assertEqual(after.active_count, 2)
                self.assertEqual(after.max_cd, "100000004.000000000000000000000000")
                self.assertEqual(after.burn_quarantined, 0)
                tombs = {t["content_fingerprint"]: t for t in wf2.store.list_tombstones()}
                self.assertGreaterEqual(int(tombs[fingerprint]["hit_count"]), 1)

                # A genuinely different normal payload is still accepted after the tombstone.
                wf2.align_batch(
                    good_samples("NEW", cd_a=100_000_030.0, cd_b=100_000_034.0),
                    watermark_ms=WM, commit_key="post-retract-normal",
                )
                after_new = wf2.store.get_checkpoint(TANK, 1)
                assert after_new is not None
                self.assertEqual(after_new.active_count, 4)
            finally:
                wf2.close()


class TestHttpRetractAndRetentionApi(unittest.TestCase):
    def test_http_double_retract_and_retention_credential(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            router = PlatingHttpRouter(wf)
            body = {
                "commit_key": "http-bad-1",
                "watermark_ms": WM,
                "samples": [s.to_dict() for s in bad_samples("HTTP")],
            }
            status, posted = router.dispatch("POST", "/api/v1/plating/jigs", body)
            self.assertEqual(status, 200, posted)
            self.assertEqual(posted["active_count"], 2)

            key = "http-bad-1:TANK-CR01"
            s1, p1 = router.dispatch("POST", "/api/v1/plating/retract", {"commit_key": key})
            self.assertEqual(s1, 200, p1)
            self.assertTrue(p1["retracted"])
            self.assertTrue(p1["retracted_now"])
            self.assertEqual(p1["checkpoint"]["active_count"], 0)
            # The only commit was the bad batch, so the rebuilt tank is the clean empty state:
            # the bad extreme 100000900 must not survive in max_cd.
            self.assertEqual(p1["checkpoint"]["max_cd"], "0.000000000000000000000000")
            self.assertEqual(p1["checkpoint"]["burn_quarantined"], 0)

            s2, p2 = router.dispatch("POST", "/api/v1/plating/retract", {"commit_key": key})
            self.assertEqual(s2, 200, p2)
            self.assertTrue(p2["idempotent_retry"])
            self.assertFalse(p2["retracted_now"])
            self.assertEqual(p2["checkpoint"]["state_version"], p1["checkpoint"]["state_version"])

            s404, p404 = router.dispatch("POST", "/api/v1/plating/retract", {"commit_key": "nope:TANK-CR01"})
            self.assertEqual(s404, 404)
            self.assertEqual(p404["error"], "commit_not_found")

            sr, pr = router.dispatch("GET", "/api/v1/plating/retention")
            self.assertEqual(sr, 200, pr)
            cred = pr["credential"]
            self.assertEqual(cred["selected_tier"], TIER_COMPACT_EVIDENCE)
            self.assertTrue(verify_retention_credential(cred))
            self.assertTrue(all(c["eligible"] for c in cred["candidates"] if c["tier"] != TIER_TANK_SUMMARY))

            sa, pa = router.dispatch(
                "POST", "/api/v1/plating/retention/adjudicate", {"tier_override": TIER_TANK_SUMMARY}
            )
            self.assertEqual(sa, 200, pa)
            self.assertEqual(pa["credential"]["selected_tier"], TIER_TANK_SUMMARY)
            self.assertTrue(verify_retention_credential(pa["credential"]))

            # Late re-upload under a fresh key over HTTP is suppressed by the tombstone.
            s3, p3 = router.dispatch(
                "POST", "/api/v1/plating/jigs",
                {"commit_key": "http-late-new-key", "watermark_ms": WM,
                 "samples": [s.to_dict() for s in bad_samples("HTTP")]},
            )
            self.assertEqual(s3, 200, p3)
            self.assertEqual(p3["suppressed_count"], 1)
            state_status, state = router.dispatch("GET", "/api/v1/plating/state")
            self.assertEqual(state_status, 200)
            tank_state = next(c for c in state["checkpoints"] if c["tank_id"] == TANK)
            self.assertEqual(tank_state["active_count"], 0)
            self.assertEqual(tank_state["burn_quarantined"], 0)
        finally:
            wf.close()


class TestRetentionGovernorAdjudication(unittest.TestCase):
    def test_governor_measures_and_selects_cheapest_exact_tier_within_red_lines(self) -> None:
        decision = RetentionGovernor().adjudicate()
        self.assertEqual(decision.selected_tier, TIER_COMPACT_EVIDENCE)
        self.assertTrue(verify_retention_credential(decision.to_dict()))
        metrics = {m.tier: m for m in decision.candidates}
        self.assertEqual(len(metrics), 3)
        for tier, metric in metrics.items():
            self.assertGreater(metric.elapsed_ms, 0.0)
            self.assertGreaterEqual(metric.p95_batch_ms, 0.0)
            self.assertGreater(metric.peak_memory_kb, 0.0)
            self.assertGreater(metric.retained_bytes, 0)
            self.assertTrue(metric.within_time_red_line, metric.detail)
            self.assertTrue(metric.within_memory_red_line, metric.detail)
        self.assertTrue(metrics[TIER_COMPACT_EVIDENCE].exact_retraction)
        self.assertTrue(metrics["RAW_SAMPLES"].exact_retraction)
        self.assertFalse(metrics[TIER_TANK_SUMMARY].exact_retraction)
        self.assertTrue(metrics[TIER_COMPACT_EVIDENCE].eligible)
        # Compact evidence is materially cheaper on disk/inventory than raw samples.
        self.assertLess(
            metrics[TIER_COMPACT_EVIDENCE].bytes_per_item,
            metrics["RAW_SAMPLES"].bytes_per_item / 3.0,
        )
        self.assertIn("COMPACT_EVIDENCE", decision.reason)
        self.assertTrue(decision.credential_id.startswith("RET-"))

    def test_credential_is_persisted_in_store_and_tamper_evident(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            durable = wf.store.latest_retention_decision()
            assert durable is not None
            self.assertEqual(durable["selected_tier"], TIER_COMPACT_EVIDENCE)
            self.assertTrue(verify_retention_credential(durable))
            tampered = json.loads(json.dumps(durable))
            tampered["selected_tier"] = TIER_TANK_SUMMARY
            self.assertFalse(verify_retention_credential(tampered))
            audit = wf.get_audit_snapshot()
            self.assertEqual(audit["retention_credential_id"], durable["credential_id"])
        finally:
            wf.close()

    def test_tier_override_is_recorded_but_measurements_remain(self) -> None:
        decision = RetentionGovernor().adjudicate(tier_override=TIER_TANK_SUMMARY)
        self.assertEqual(decision.selected_tier, TIER_TANK_SUMMARY)
        self.assertEqual(decision.tier_override, TIER_TANK_SUMMARY)
        self.assertEqual(len(decision.candidates), 3)
        self.assertTrue(verify_retention_credential(decision.to_dict()))

    def test_cli_retention_command_emits_credential_json(self) -> None:
        code, stdout = run_cli(["retention"])
        self.assertEqual(code, 0, stdout)
        payload = json.loads(stdout)
        self.assertEqual(payload["selected_tier"], TIER_COMPACT_EVIDENCE)
        self.assertTrue(verify_retention_credential(payload))

    def test_cli_retract_on_file_db_with_restart_and_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "cli-rect.db")
            setup = PlatingAlignmentWorkflow(db_path)
            try:
                setup.align_batch(good_samples("G"), watermark_ms=WM, commit_key="cli-good")
                setup.align_batch(bad_samples("B"), watermark_ms=WM, commit_key="cli-bad")
            finally:
                setup.close()

            code, stdout = run_cli(["retract", "--db", db_path, "--commit-key", "cli-bad:TANK-CR01"])
            self.assertEqual(code, 0, stdout)
            first = json.loads(stdout)
            self.assertTrue(first["retracted_now"])
            self.assertEqual(first["checkpoint"]["max_cd"], "100000004.000000000000000000000000")

            # Second CLI invocation is a fresh process-shaped call against the same file DB:
            # duplicate withdrawal must be the one-effect idempotent retry.
            code2, stdout2 = run_cli(["retract", "--db", db_path, "--commit-key", "cli-bad:TANK-CR01"])
            self.assertEqual(code2, 0, stdout2)
            second = json.loads(stdout2)
            self.assertTrue(second["idempotent_retry"])
            self.assertEqual(second["checkpoint"]["state_version"], first["checkpoint"]["state_version"])

            code_missing, stdout_missing = run_cli(
                ["retract", "--db", db_path, "--commit-key", "ghost:TANK-CR01"]
            )
            self.assertEqual(code_missing, 1)
            self.assertEqual(json.loads(stdout_missing)["error"], "commit_not_found")

            out_file = Path(tmp) / "credential.json"
            code3, stdout3 = run_cli(
                ["retention", "--db", db_path, "--adjudicate", "--credential-out", str(out_file)]
            )
            self.assertEqual(code3, 0, stdout3)
            self.assertTrue(out_file.exists())
            credential = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertTrue(verify_retention_credential(credential))


if __name__ == "__main__":
    unittest.main()
