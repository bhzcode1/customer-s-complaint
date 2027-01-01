#!/usr/bin/env python3
"""End-to-end HTTP smoke test for a running complaint-extraction service.

Stdlib only, so it works on a bare host, in CI and inside a container without installing
the project's dependencies. Exits non-zero on the first failed check.

Examples:
  python scripts/smoke_test.py --base-url http://127.0.0.1:8000
  python scripts/smoke_test.py --base-url http://127.0.0.1:8000 --api-key "$API_KEY"
  python scripts/smoke_test.py --base-url https://complaints.example.com \\
      --api-key "$API_KEY" --expect-docs-disabled
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

FIELDS = {
    "product_group",
    "issue",
    "company",
    "amount_in_dispute",
    "contacted_company_first",
    "requested_resolution",
}
SECURITY_HEADERS = {
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "no-referrer",
    "cache-control": "no-store",
    "cross-origin-opener-policy": "same-origin",
}
NARRATIVE = "I was charged an unexpected $350 interest fee by Citi and want a refund."


class SmokeFailure(Exception):
    pass


class Smoke:
    def __init__(self, base_url: str, api_key: str | None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.passed = 0

    def request(self, method: str, path: str, *, data: bytes | None = None, headers: dict | None = None):
        req = urllib.request.Request(self.base_url + path, data=data, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                return response.status, dict(response.headers), response.read()
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read()
            except ConnectionError:
                # After rejecting an oversized upload the server closes the connection, which Windows
                # reports as a reset while the body is read. The status has already arrived.
                body = b""
            return exc.code, dict(exc.headers), body

    def get_header(self, headers: dict, name: str) -> str:
        for key, value in headers.items():
            if key.lower() == name.lower():
                return value
        return ""

    def json(self, body: bytes, context: str) -> dict:
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SmokeFailure(f"{context}: response is not JSON: {body[:120]!r}") from exc
        if not isinstance(parsed, dict):
            raise SmokeFailure(f"{context}: expected a JSON object, got {type(parsed).__name__}")
        return parsed

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            raise SmokeFailure(message)
        self.passed += 1
        print(f"PASS {message}")

    def check_security_headers(self, headers: dict, context: str) -> None:
        for name, expected in SECURITY_HEADERS.items():
            actual = self.get_header(headers, name)
            self.check(actual == expected, f"{context}: {name} is {expected!r}")
        csp = self.get_header(headers, "content-security-policy")
        self.check("default-src 'self'" in csp and "frame-ancestors 'none'" in csp, f"{context}: strict CSP")
        self.check("x-request-id" in [k.lower() for k in headers], f"{context}: X-Request-ID present")

    def wait_ready(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        last = "no attempt"
        while True:
            try:
                status, _headers, body = self.request("GET", "/ready")
                if status == 200:
                    return
                last = f"HTTP {status}: {body[:120]!r}"
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = f"{type(exc).__name__}: {exc}"
            if time.monotonic() >= deadline:
                raise SmokeFailure(f"/ready did not become 200 within {seconds:.0f}s ({last})")
            time.sleep(1.0)

    def extract_headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    def post_extract(self, payload: bytes, *, headers: dict | None = None):
        return self.request("POST", "/api/v1/extract", data=payload, headers=headers or self.extract_headers())

    def run(self, *, wait: float, expect_docs_disabled: bool) -> None:
        if wait > 0:
            self.wait_ready(wait)

        # --- liveness / readiness / metadata ------------------------------------------------
        status, headers, body = self.request("GET", "/health")
        health = self.json(body, "GET /health")
        self.check(status == 200 and health.get("status") == "ok", "GET /health -> 200 ok")
        self.check_security_headers(headers, "GET /health")

        status, _headers, body = self.request("GET", "/ready")
        ready = self.json(body, "GET /ready")
        self.check(status == 200 and ready.get("status") == "ready" and ready.get("loaded") is True,
                   "GET /ready -> 200 ready")

        status, _headers, body = self.request("GET", "/api/v1/schema")
        schema = self.json(body, "GET /api/v1/schema")
        self.check(status == 200 and set(schema.get("fields", [])) == FIELDS, "GET /api/v1/schema -> fields")
        max_body = schema.get("max_body_bytes")
        self.check(isinstance(max_body, int) and max_body >= 64, "schema reports max_body_bytes")
        self.check(isinstance(schema.get("max_input_chars"), int), "schema reports max_input_chars")
        auth_required = schema.get("api_key_required") is True
        self.check(isinstance(schema.get("api_key_required"), bool), "schema reports api_key_required")
        if auth_required and not self.api_key:
            raise SmokeFailure("server requires an API key; pass --api-key")

        # --- web UI and static assets -------------------------------------------------------
        status, headers, body = self.request("GET", "/")
        html = body.decode("utf-8", "replace")
        self.check(status == 200 and "text/html" in self.get_header(headers, "content-type"), "GET / -> HTML")
        self.check("app.js" in html and "styles.css" in html, "web UI references local app.js and styles.css")
        self.check_security_headers(headers, "GET /")
        for asset, content_type in (("/app.js", "javascript"), ("/styles.css", "text/css"),
                                    ("/favicon.svg", "image/svg+xml")):
            status, headers, _body = self.request("GET", asset)
            self.check(status == 200 and content_type in self.get_header(headers, "content-type"),
                       f"GET {asset} -> 200 {content_type}")

        # --- docs exposure ------------------------------------------------------------------
        if expect_docs_disabled:
            status, _headers, _body = self.request("GET", "/docs")
            self.check(status == 404, "GET /docs -> 404 (docs disabled)")

        # --- method, media type and size guards ---------------------------------------------
        status, headers, _body = self.request("GET", "/extract")
        self.check(status == 405 and "POST" in self.get_header(headers, "allow"),
                   "GET /extract -> 405 with Allow: POST")

        status, _headers, _body = self.request(
            "POST", "/extract", data=b'{"narrative":"hello"}', headers={"Content-Type": "text/plain"}
        )
        self.check(status == 415, "POST /extract text/plain -> 415")

        oversized = b'{"narrative":"' + b"a" * (max_body + 64) + b'"}'
        status, _headers, _body = self.post_extract(oversized)
        self.check(status == 413, "POST /api/v1/extract oversized body -> 413")

        # --- auth ---------------------------------------------------------------------------
        if auth_required:
            status, _headers, _body = self.post_extract(
                json.dumps({"narrative": "hello"}).encode(), headers={"Content-Type": "application/json"}
            )
            self.check(status == 401, "POST /api/v1/extract without key -> 401")
            status, _headers, _body = self.post_extract(
                json.dumps({"narrative": "hello"}).encode(),
                headers={"Content-Type": "application/json", "X-API-Key": "definitely-wrong"},
            )
            self.check(status == 401, "POST /api/v1/extract wrong key -> 401")

        # --- validation errors are compact and do not echo input ----------------------------
        sentinel = "SMOKE-SENTINEL-VALUE"
        status, _headers, body = self.post_extract(
            json.dumps({"narrative": "hello", "bogus": sentinel}).encode()
        )
        error = self.json(body, "422 response")
        self.check(status == 422 and isinstance(error.get("detail"), list) and error.get("request_id"),
                   "POST /api/v1/extract extra field -> 422 with request_id")
        self.check(sentinel.encode() not in body and b"bogus" in body,
                   "422 names the bad field without echoing its value")

        status, _headers, _body = self.post_extract(json.dumps({"narrative": "   "}).encode())
        self.check(status == 422, "POST /api/v1/extract blank narrative -> 422")

        # --- successful extraction ----------------------------------------------------------
        status, headers, body = self.post_extract(json.dumps({"narrative": NARRATIVE}).encode())
        result = self.json(body, "extract response")
        self.check(status == 200 and result.get("valid") is True, "POST /api/v1/extract -> 200 valid")
        label = result.get("label")
        self.check(isinstance(label, dict) and set(label) == FIELDS, "extract label has exactly the six fields")
        self.check(bool(result.get("request_id")) and result.get("request_id") == self.get_header(headers, "x-request-id"),
                   "extract request_id matches X-Request-ID header")
        self.check(isinstance(result.get("notes"), list) and isinstance(result.get("latency_ms"), int)
                   and result.get("latency_ms") >= 0, "extract returns notes list and latency_ms")
        self.check_security_headers(headers, "POST /api/v1/extract")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke test a running complaint-extraction service.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000",
                        help="Service root URL (default: http://127.0.0.1:8000)")
    parser.add_argument("--api-key", default=None, help="X-API-Key value when auth is enabled")
    parser.add_argument("--wait", type=float, default=0.0,
                        help="Seconds to wait for /ready before running checks (0 = no wait)")
    parser.add_argument("--expect-docs-disabled", action="store_true",
                        help="Assert that GET /docs returns 404 (production default)")
    args = parser.parse_args(argv)

    smoke = Smoke(args.base_url, args.api_key)
    try:
        smoke.run(wait=args.wait, expect_docs_disabled=args.expect_docs_disabled)
    except SmokeFailure as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        print(f"{smoke.passed} check(s) passed before the failure", file=sys.stderr)
        return 1
    print(f"OK: {smoke.passed} smoke checks passed against {args.base_url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
