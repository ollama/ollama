"""Synthetic MCP fixtures for the agent client compatibility runner."""

from contextlib import contextmanager
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import threading
from urllib.parse import urlsplit


GENERATION_ROUTES = {"/v1/responses", "/v1/responses/compact"}
READ_ROUTES = {"/", "/api/version", "/api/tags", "/api/ps", "/v1/models"}
CATALOG_SCENARIOS = {
    "catalog-audit": "complete a six-call MCP audit with nested arguments (Codex)",
    "catalog-notes": "find two notes and save their exact contents and receipts (Codex)",
}
MAX_REQUESTS = 12
MAX_TOKENS = 384


def fixture_settings(seed: int) -> dict:
    rng = random.Random(seed)
    return {
        "item": f"ITEM-{rng.randrange(100, 999)}",
        "count": rng.randrange(6, 11),
        "revision": rng.randrange(60, 90),
        "audit": f"AUDIT-{rng.randrange(1000, 9999)}",
        "validation": f"VAL-{rng.randrange(1000, 9999)}",
        "change_receipt": f"CHG-{rng.randrange(1000, 9999)}",
        "final_receipt": f"FINAL-{rng.randrange(1000, 9999)}",
    }


def object_schema(properties: dict) -> dict:
    return {
        "type": "object", "properties": properties, "required": list(properties),
        "additionalProperties": False,
    }


def enum(*values: str) -> dict:
    return {"type": "string", "enum": values}


def audit_fixture(data: dict):
    item, rev, count = data["item"], data["revision"], data["count"]
    audit, validation, change = data["audit"], data["validation"], data["change_receipt"]
    final = data["final_receipt"]

    string, integer, boolean = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
    changes = object_schema({"state": enum("hold", "ready"), "count": integer, "include_hidden": boolean})
    plan = {"oneOf": [
        object_schema({"action": enum("publish"), "changes": changes}),
        object_schema({"action": enum("cancel"), "reason": string}),
    ]}
    tags = {"type": "array", "minItems": 2, "maxItems": 2, "items": enum("fixture", "verified", "pending")}
    steps = [
        ("open_audit", "Open a new catalog audit for an item.", object_schema({"item": string}),
         {"item": item}, {"audit_id": audit}),
        ("read_baseline", "Read the current record using the audit ID.", object_schema({"audit_id": string}),
         {"audit_id": audit},
         {"item": item, "current_revision": rev, "state": "hold", "count": 3, "include_hidden": True}),
        ("read_policy", "Read the change approval policy for an open audit.",
         object_schema({"audit_id": string, "mode": enum("publish", "cancel")}),
         {"audit_id": audit, "mode": "publish"},
         {"mode": "publish", "allowed_state": "ready", "required_count": count, "allow_hidden": False}),
        ("validate_plan", "Validate a publish or cancel plan using the audit and current revision.",
         object_schema({"audit_id": string, "revision": integer, "plan": plan}),
         {"audit_id": audit, "revision": rev,
          "plan": {"action": "publish", "changes": {"state": "ready", "count": count, "include_hidden": False}}},
         {"validation_id": validation}),
        ("apply_plan", "Apply the plan identified by the validation receipt.",
         object_schema({"audit_id": string, "validation_id": string}),
         {"audit_id": audit, "validation_id": validation}, {"change_receipt": change}),
        ("close_audit", "Close the audit with its applied change receipt and ordered tags.",
         object_schema({"audit_id": string, "change_receipt": string, "tags": tags}),
         {"audit_id": audit, "change_receipt": change, "tags": ["fixture", "verified"]}, {"final_receipt": final}),
    ]
    tools = [{"name": name, "description": desc, "inputSchema": schema} for name, desc, schema, _, _ in steps]
    # Distractors keep tool selection comparable to an agent with a larger inventory.
    for noun in ("notes history calendar archive invoices locations identity catalog charges alerts exceptions "
                 "totals owners windows decisions budgets relationships statuses views releases maintainers "
                 "formats permissions groups addresses revisions").split():
        tools.append({
            "name": "list_" + noun,
            "description": f"List {noun} for a closed audit. Requires its final receipt.",
            "inputSchema": object_schema({"final_receipt": string, "limit": integer}),
        })
    calls = [[(name, args, result)] for name, _, _, args, result in steps]
    prompt = (
        f"Run the catalog audit for {item}. Open its audit, then read the baseline. "
        "Read the publish policy next. Validate a publish plan using the current revision from the baseline "
        "and the state, count, and hidden-file rules from the policy. Apply the validation receipt. "
        "Close the audit using the change receipt and the tags fixture then verified. "
        "Use the IDs returned by the tools. Your final answer must contain only the final receipt."
    )
    return tools, calls, prompt


def notes_fixture(data: dict):
    string = {"type": "string"}
    notes = {
        "guide": {"receipt": data["audit"], "text": 'Say "café".\nKeep the literal \\n.',
                  "path": "sample docs/guide.txt"},
        "examples": {"receipt": data["validation"], "text": "Keep <note> and the glob **/*.txt."},
    }
    find_schema = object_schema({"collection": enum(*notes)})
    note_schema = object_schema({"receipt": string, "text": string})
    note_schema["properties"]["path"] = string
    save_schema = object_schema({
        "notes": {"type": "array", "items": note_schema},
        "exclude": {"type": "array", "items": string},
    })
    tools = [
        {"name": "find_note", "description": "Find a note in a collection.", "inputSchema": find_schema},
        {"name": "save_digest", "description": "Save exact note contents with their receipts.", "inputSchema": save_schema},
    ]
    calls = [
        [("find_note", {"collection": collection}, note) for collection, note in notes.items()],
        [("save_digest", {"notes": list(notes.values()), "exclude": []}, {"final_receipt": data["final_receipt"]})],
    ]
    prompt = (
        "Call find_note for each collection: guide and examples. "
        "Call save_digest with the two returned note objects exactly as provided, guide first and examples second, "
        "and an empty exclude list. Your final answer must contain only the final receipt."
    )
    return tools, calls, prompt


def build_fixture(scenario: str, data: dict):
    if scenario == "catalog-notes":
        return notes_fixture(data)
    return audit_fixture(data)


def serve_fixture(path: Path, scenario: str) -> None:
    data = json.loads(path.read_text())
    tools, calls, _ = build_fixture(scenario, data)
    # Independent calls within a phase can arrive in either order.
    phase, step = 0, 0
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        method = request["method"]
        response = {"jsonrpc": "2.0", "id": request["id"]}
        if method == "initialize":
            response["result"] = {
                "protocolVersion": request["params"]["protocolVersion"], "capabilities": {"tools": {}},
                "serverInfo": {"name": f"{scenario}-fixture", "version": "1"},
            }
        elif method == "ping":
            response["result"] = {}
        elif method == "tools/list":
            response["result"] = {"tools": tools}
        elif method == "tools/call":
            name = request["params"]["name"]
            args = request["params"].get("arguments", {})
            pending = calls[phase] if phase < len(calls) else []
            actual = json.dumps(args, sort_keys=True)
            match = next((i for i, (tool, expected, _) in enumerate(pending)
                          if name == tool and actual == json.dumps(expected, sort_keys=True)), None)
            accepted = match is not None
            with (path.parent / "tool-events.jsonl").open("a", encoding="utf-8") as events:
                events.write(json.dumps({"tool": name, "stage": step, "accepted": accepted}) + "\n")
            if accepted:
                _, _, value = pending.pop(match)
                step += 1
                if not pending:
                    phase += 1
                if phase == len(calls):
                    (path.parent / "receipt.json").write_text(json.dumps(value))
            else:
                value = {"error": "The call is invalid for the current step or uses incorrect arguments."}
            response["result"] = {"content": [{"type": "text", "text": json.dumps(value)}], "isError": not accepted}
        else:
            response["error"] = {"code": -32601, "message": "Method not found"}
        print(json.dumps(response), flush=True)


def catalog_upstream(host: str) -> tuple[str, int]:
    url = urlsplit(host)
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1", "localhost") or url.username is not None:
        raise ValueError("catalog scenarios must use a loopback Ollama server")
    return url.hostname, url.port or 80


@contextmanager
def bounded_endpoint(host: str):
    """Cap the generation budget at a local-only endpoint."""
    upstream_host, upstream_port = catalog_upstream(host)
    state = {"requests": 0, "hit_limit": False, "http_error": None}
    lock = threading.Lock()

    class Relay(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?", 1)[0] not in READ_ROUTES:
                self.send_error(404)
                return
            self.forward()

        do_HEAD = do_GET

        def do_POST(self):
            route = self.path.split("?", 1)[0]
            if route not in GENERATION_ROUTES and route != "/api/show":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 4 * 1024 * 1024:
                    raise ValueError("invalid request size")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("invalid request body")
            except (ValueError, TypeError):
                self.send_error(400)
                return
            if route in GENERATION_ROUTES:
                with lock:
                    if state["requests"] >= MAX_REQUESTS:
                        state["hit_limit"] = True
                        self.send_error(400, "catalog fixture reached its request limit")
                        return
                    state["requests"] += 1
                limit = body.get("max_output_tokens")
                body["max_output_tokens"] = min(limit, MAX_TOKENS) if type(limit) is int and limit > 0 else MAX_TOKENS
                body["reasoning"] = {"effort": "none"}
            self.forward(json.dumps(body).encode())

        def forward(self, body=None):
            headers = {key: self.headers[key] for key in ("Content-Type", "Accept")
                       if key in self.headers}
            conn = http.client.HTTPConnection(upstream_host, upstream_port, timeout=45)
            try:
                try:
                    conn.request(self.command, self.path, body, headers)
                    result = conn.getresponse()
                except (OSError, http.client.HTTPException):
                    state["http_error"] = f"{self.command} {self.path} connection failed"
                    self.send_error(502)
                    return
                if self.path.split("?", 1)[0] in GENERATION_ROUTES and result.status >= 400:
                    state["http_error"] = f"{self.command} {self.path} returned HTTP {result.status}"
                self.send_response(result.status)
                for key in ("Content-Type", "Content-Length"):
                    if key in result.headers:
                        self.send_header(key, result.headers[key])
                self.send_header("Connection", "close")
                self.end_headers()
                while block := result.read1(16384):
                    self.wfile.write(block)
                    self.wfile.flush()
            except (OSError, http.client.HTTPException):
                pass
            finally:
                conn.close()

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Relay) as relay:
        thread = threading.Thread(target=relay.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{relay.server_port}", state
        finally:
            relay.shutdown()
            thread.join()


def run_catalog_case(scenario, ollama, model, host, case_root, seed, timeout, run_bounded):
    case_root.mkdir(parents=True)
    home = case_root / "home"
    home.mkdir()
    setup = fixture_settings(seed)
    fixture = case_root / "fixture.json"
    fixture.write_text(json.dumps(setup))
    fixture_args = [str(Path(__file__).resolve()), str(fixture), scenario]
    _, calls, prompt = build_fixture(scenario, setup)
    env = {
        "PATH": os.environ["PATH"], "HOME": str(home), "CODEX_HOME": str(home / ".codex"),
        "XDG_CONFIG_HOME": str(home / "config"), "XDG_DATA_HOME": str(home / "data"),
        "XDG_STATE_HOME": str(home / "state"), "XDG_CACHE_HOME": str(home / "cache"),
        "LANG": "en_US.UTF-8", "NO_COLOR": "1", "OLLAMA_NO_CLOUD": "1",
    }
    final_path = case_root / "final.txt"
    stdout = case_root / "stdout.log"
    # A workspace outside the checkout keeps repo-specific context out of the test.
    with tempfile.TemporaryDirectory(prefix="ollama-catalog-") as workspace, bounded_endpoint(host) as (relay, state):
        extra = ["-a", "never", "--disable", "shell_tool", "--disable", "hooks", "--disable", "plugins",
                 "-c", 'web_search="disabled"', "-c", "analytics.enabled=false",
                 "-c", 'mcp_servers.catalog.default_tools_approval_mode="approve"',
                 "-c", "mcp_servers.catalog.command=" + json.dumps(sys.executable),
                 "-c", "mcp_servers.catalog.args=" + json.dumps(fixture_args),
                 "exec", "--ephemeral", "--ignore-rules", "--skip-git-repo-check", "--sandbox", "read-only",
                 "--json", "-C", workspace, "--output-last-message", str(final_path), prompt]
        env["OLLAMA_HOST"] = relay
        code, timed_out, _ = run_bounded(
            [str(ollama), "launch", "codex", "--model", model, "--yes", "--", *extra],
            Path(workspace), env, stdout, case_root / "stderr.log", timeout, None,
        )

    failures = []
    if timed_out:
        failures.append("timed out")
    if state["hit_limit"]:
        failures.append("request limit reached")
    if state["http_error"]:
        failures.append(state["http_error"])
    if code:
        failures.append(f"client exited {code}")

    events = case_root / "tool-events.jsonl"
    attempts = [json.loads(line) for line in events.read_text().splitlines()] if events.exists() else []
    accepted = sum(event["accepted"] for event in attempts)
    expected = setup["final_receipt"]
    receipt = case_root / "receipt.json"
    if not receipt.exists() or json.loads(receipt.read_text()) != {"final_receipt": expected}:
        failures.append(f"{scenario} incomplete: {accepted}/{sum(map(len, calls))} accepted calls in {len(attempts)} attempts")
    if not failures:
        final = final_path.read_text() if final_path.exists() else ""
        if final.strip() != expected:
            failures.append("final answer did not match the fixture receipt")
    (case_root / "case.json").write_text(json.dumps({
        "client": "codex", "model": model, "scenario": scenario, "seed": seed,
        "accepted_calls": accepted, "rejected_calls": len(attempts) - accepted, **state, "failures": failures,
    }, indent=2) + "\n")
    return failures


if __name__ == "__main__":
    serve_fixture(Path(sys.argv[1]), sys.argv[2])
