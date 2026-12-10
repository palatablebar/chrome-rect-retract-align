"""Pure-stdlib ThreadingHTTPServer and direct testable HTTP API router."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .anode_jig_loader import JigCurrentSample
from .rectifier_ckpt_db import (
    CommitConflictError,
    CommitNotFoundError,
    OptimisticLockError,
    RuleVersionNotFoundError,
)
from .workflow import PlatingAlignmentWorkflow

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service health and active rule version"},
    {"method": "GET", "path": "/routes", "description": "List all registered HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/plating/jigs", "description": "Ingest and align jig current-density micro-batch"},
    {"method": "GET", "path": "/api/v1/plating/state", "description": "Query active rule version and tank checkpoints"},
    {"method": "GET", "path": "/api/v1/plating/audit", "description": "Query recent jig_commits ledger, retraction tombstones and quarantine summary"},
    {"method": "POST", "path": "/api/v1/plating/rollback", "description": "Switch or rollback active bath_rule_versions"},
    {"method": "POST", "path": "/api/v1/plating/retract", "description": "Retract a late or faulty jig commit (idempotent retry; exact state rebuild)"},
    {"method": "GET", "path": "/api/v1/plating/retention", "description": "Latest retention-granularity adjudication credential with red-line measurements"},
    {"method": "POST", "path": "/api/v1/plating/retention/adjudicate", "description": "Re-run retention granularity adjudication and persist a new credential"},
)


class PlatingHttpRouter:
    """Framework-free JSON request dispatcher testable without network sockets."""

    def __init__(self, workflow: PlatingAlignmentWorkflow) -> None:
        self._workflow = workflow

    @property
    def workflow(self) -> PlatingAlignmentWorkflow:
        return self._workflow

    def dispatch(
        self, method: str, raw_path: str, body: bytes | dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        """Route one HTTP request and return (status_code, json_dict)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        m = method.upper()

        if m == "GET" and path == "/healthz":
            return HTTPStatus.OK.value, {
                "status": "ok",
                "service": "chrome_rect_align",
                "active_rule_version": self._workflow.active_rule.rule_version,
            }
        if m == "GET" and path == "/routes":
            return HTTPStatus.OK.value, {"routes": list(REGISTERED_ROUTES)}
        if m == "GET" and path == "/api/v1/plating/state":
            return HTTPStatus.OK.value, self._workflow.get_state_snapshot()
        if m == "GET" and path == "/api/v1/plating/audit":
            try:
                limit = max(1, min(200, int(query.get("limit", ["30"])[0])))
            except ValueError:
                return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_limit"}
            return HTTPStatus.OK.value, self._workflow.get_audit_snapshot(limit=limit)
        if m == "POST" and path == "/api/v1/plating/jigs":
            return self._handle_post_jigs(body)
        if m == "POST" and path == "/api/v1/plating/rollback":
            return self._handle_post_rollback(body)
        if m == "POST" and path == "/api/v1/plating/retract":
            return self._handle_post_retract(body)
        if m == "GET" and path == "/api/v1/plating/retention":
            return HTTPStatus.OK.value, {"credential": self._workflow.get_retention_credential()}
        if m == "POST" and path == "/api/v1/plating/retention/adjudicate":
            return self._handle_post_retention_adjudicate(body)
        return HTTPStatus.NOT_FOUND.value, {"error": "not_found", "method": m, "path": path}

    @staticmethod
    def _parse_json_body(body: bytes | dict[str, Any] | None) -> tuple[dict[str, Any] | None, str | None]:
        if isinstance(body, dict):
            return body, None
        if not body:
            return None, "empty_body"
        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, f"invalid_json: {exc}"
        return (decoded, None) if isinstance(decoded, dict) else (None, "json_object_required")

    def _handle_post_jigs(self, body: bytes | dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
        payload, err = self._parse_json_body(body)
        if err is not None or payload is None:
            return HTTPStatus.BAD_REQUEST.value, {"error": err or "invalid_body"}
        raw_samples = payload.get("samples")
        if not isinstance(raw_samples, list):
            return HTTPStatus.BAD_REQUEST.value, {"error": "samples_list_required"}
        try:
            samples = [JigCurrentSample.from_dict(item) for item in raw_samples]
            exp_raw = payload.get("expected_state_versions")
            exp_vers = {str(k): int(v) for k, v in exp_raw.items()} if isinstance(exp_raw, dict) else None
            outcome = self._workflow.align_batch(
                samples,
                watermark_ms=int(payload.get("watermark_ms", 1_700_000_100_000)),
                commit_key=None if payload.get("commit_key") is None else str(payload["commit_key"]),
                expected_state_versions=exp_vers,
            )
            return HTTPStatus.OK.value, outcome.to_dict()
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_payload", "detail": str(exc)}
        except (OptimisticLockError, CommitConflictError) as exc:
            return HTTPStatus.CONFLICT.value, {"error": "conflict", "detail": str(exc)}

    def _handle_post_rollback(self, body: bytes | dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
        payload, err = self._parse_json_body(body)
        if err is not None or payload is None:
            return HTTPStatus.BAD_REQUEST.value, {"error": err or "invalid_body"}
        if isinstance(payload.get("register"), dict):
            reg = payload["register"]
            try:
                self._workflow.register_rule(
                    rule_version=int(reg["rule_version"]), target_cd_ma=float(reg["target_cd_ma"]),
                    max_cd_delta=float(reg.get("max_cd_delta", 50.0)),
                    burn_threshold=float(reg.get("burn_threshold", 3.2)),
                    max_grad_norm=float(reg.get("max_grad_norm", 2.0)),
                    learning_rate=float(reg.get("learning_rate", 0.25)),
                    activate=bool(reg.get("activate", True)), note=str(reg.get("note", "")),
                )
            except (KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_rule", "detail": str(exc)}
        if "target_version" not in payload:
            return HTTPStatus.OK.value, {
                "active_version": self._workflow.active_rule.rule_version,
                "active_rule": self._workflow.active_rule.to_dict(),
            }
        try:
            return HTTPStatus.OK.value, self._workflow.rollback_rule(int(payload["target_version"]))
        except (TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_version", "detail": str(exc)}
        except RuleVersionNotFoundError as exc:
            return HTTPStatus.NOT_FOUND.value, {"error": "rule_not_found", "detail": str(exc)}

    def _handle_post_retract(self, body: bytes | dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
        payload, err = self._parse_json_body(body)
        if err is not None or payload is None:
            return HTTPStatus.BAD_REQUEST.value, {"error": err or "invalid_body"}
        commit_key = payload.get("commit_key")
        if not commit_key or not isinstance(commit_key, str):
            return HTTPStatus.BAD_REQUEST.value, {"error": "commit_key_required"}
        try:
            result = self._workflow.retract_commit(commit_key)
            # Unknown keys remain 404; an already-retracted key is an idempotent retry and
            # returns 200 with idempotent_retry=true (the withdrawal takes effect once).
            return HTTPStatus.OK.value, result
        except CommitNotFoundError as exc:
            return HTTPStatus.NOT_FOUND.value, {"error": "commit_not_found", "detail": str(exc)}

    def _handle_post_retention_adjudicate(
        self, body: bytes | dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        if body is None or body == b"":
            payload: dict[str, Any] = {}
        else:
            parsed, err = self._parse_json_body(body)
            if err is not None or parsed is None:
                return HTTPStatus.BAD_REQUEST.value, {"error": err or "invalid_body"}
            payload = parsed
        override = payload.get("tier_override")
        if override is not None and not isinstance(override, str):
            return HTTPStatus.BAD_REQUEST.value, {"error": "tier_override_must_be_string"}
        try:
            credential = self._workflow.adjudicate_retention(tier_override=override)
            return HTTPStatus.OK.value, {"credential": credential}
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_tier", "detail": str(exc)}


def create_http_server(host: str, port: int, workflow: PlatingAlignmentWorkflow) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to a PlatingHttpRouter."""
    router = PlatingHttpRouter(workflow)

    class _PlatingRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._send_json(*router.dispatch("GET", self.path))

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            self._send_json(*router.dispatch("POST", self.path, raw))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

    return ThreadingHTTPServer((host, port), _PlatingRequestHandler)
