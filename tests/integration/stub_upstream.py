"""A stub of api.openai.com (/v1/responses, /v1/models) and auth.openai.com (/api/accounts/oauth/token) for the
integration test. Standard library only; runs inside the LiteLLM image next to the proxy.

It enforces what the real route documents, so a translation error fails the test instead of passing silently:
``store: false``, ``stream: true``, no rejected parameters, function tools only inside a namespace, function_call
input items with their namespace, a current access token (it rejects the initial one: the provider must refresh
first), and rotating refresh tokens (a reused one is ``invalid_grant``).

Behaviour by request:
- model ``stub-limit``: ``response.failed`` with ``subscription_sharing_usage_limit_exceeded``;
- function tools offered and no ``function_call_output`` in the input: a streamed function call to the first tool;
- otherwise text: "Hello from the stub." or "The tool said: <output>." after a tool result.
``GET /_stub/state`` returns what it saw (requests without the Authorization values, refresh count, rejections).
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REJECTED = {"background", "conversation", "max_output_tokens", "max_tool_calls", "metadata", "moderation",
            "multi_agent", "prompt", "prompt_cache_retention", "safety_identifier", "temperature", "top_logprobs",
            "top_p", "truncation", "user", "previous_response_id", "max_tokens", "messages"}
CLIENT_ID = "oaiapp_integration"


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.access = {"stub-at-initial"}       # issued tokens; the initial one is "expired" for the route
        self.valid: set[str] = set()
        self.refresh_token = "stub-rt-0"
        self.refreshes = 0
        self.refresh_fields: list[dict] = []
        self.rejected_401 = 0
        self.requests: list[dict] = []

    def issue(self) -> dict:
        n = self.refreshes
        at, rt = f"stub-at-{n}-{secrets.token_hex(4)}", f"stub-rt-{n}-{secrets.token_hex(4)}"
        self.valid = {at}                       # only the newest access token counts
        self.refresh_token = rt
        return {"access_token": at, "refresh_token": rt, "expires_in": 3600, "token_type": "Bearer",
                "scope": "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"}


STATE = State()


def violations(body: dict) -> list[str]:
    out = []
    if body.get("store") is not False:
        out.append("store must be false")
    if body.get("stream") is not True:
        out.append("stream must be true")
    out += [f"rejected parameter {k}" for k in sorted(REJECTED & set(body))]
    for t in body.get("tools") or []:
        if t.get("type") == "function":
            out.append("function tool outside a namespace")
        if t.get("type") == "namespace" and not all(x.get("type") == "function" for x in t.get("tools") or []):
            out.append("namespace with a non-function tool")
    for it in body.get("input") or []:
        if not isinstance(it, dict):
            out.append("input item is not an object")
        elif it.get("type") == "function_call" and not it.get("namespace"):
            out.append("function_call item without namespace")
        elif it.get("role") == "system":
            out.append("system message item")
        elif "id" in it:
            out.append("input item with id")
    if not isinstance(body.get("input"), list):
        out.append("input must be a list")
    return out


def events_for(body: dict) -> list[dict]:
    rid = f"resp_{uuid.uuid4().hex[:12]}"
    usage = {"input_tokens": 21, "output_tokens": 5, "total_tokens": 26, "input_tokens_details": {"cached_tokens": 3},
             "output_tokens_details": {"reasoning_tokens": 1}}
    if body.get("model") == "stub-limit":
        return [{"type": "response.created", "response": {"id": rid}},
                {"type": "response.failed", "response": {"id": rid, "status": "failed", "error": {
                    "code": "subscription_sharing_usage_limit_exceeded", "message": "plan usage limit reached"}}}]
    funcs = [f for t in body.get("tools") or [] if t.get("type") == "namespace" for f in t.get("tools") or []]
    outputs = [it for it in body.get("input") or [] if it.get("type") == "function_call_output"]
    evs = [{"type": "response.created", "response": {"id": rid}}]
    if funcs and not outputs:
        f = funcs[0]
        args = json.dumps({"city": "Paris"})
        item = {"type": "function_call", "id": "fc_1", "call_id": "call_stub_1", "name": f["name"],
                "namespace": "caller_tools", "arguments": "", "status": "in_progress"}
        evs += [{"type": "response.output_item.added", "output_index": 0, "item": item},
                {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "output_index": 0,
                 "delta": args[:9]},
                {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "output_index": 0,
                 "delta": args[9:]},
                {"type": "response.function_call_arguments.done", "item_id": "fc_1", "output_index": 0,
                 "arguments": args},
                {"type": "response.output_item.done", "output_index": 0,
                 "item": {**item, "arguments": args, "status": "completed"}}]
    else:
        if any(t.get("type") == "web_search" for t in body.get("tools") or []):
            ws = {"type": "web_search_call", "id": "ws_1", "status": "in_progress"}
            evs += [{"type": "response.output_item.added", "output_index": 0, "item": ws},
                    {"type": "response.web_search_call.searching", "item_id": "ws_1", "output_index": 0},
                    {"type": "response.output_item.done", "output_index": 0, "item": {
                        **ws, "status": "completed", "action": {"type": "search", "query": "weather"}}}]
        text = f"The tool said: {outputs[-1].get('output')}." if outputs else "Hello from the stub."
        msg = {"type": "message", "id": "msg_1", "role": "assistant", "status": "in_progress", "content": []}
        evs += [{"type": "response.output_item.added", "output_index": 0, "item": msg}]
        for i in range(0, len(text), 6):
            evs.append({"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0,
                        "content_index": 0, "delta": text[i:i + 6]})
        evs.append({"type": "response.output_item.done", "output_index": 0, "item": {
            **msg, "status": "completed", "content": [{"type": "output_text", "text": text, "annotations": []}]}})
    # the real route sends an empty output in response.completed
    evs.append({"type": "response.completed", "response": {"id": rid, "status": "completed", "output": [],
                                                           "usage": usage}})
    return evs


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print("stub:", fmt % args, flush=True)

    def _json(self, status: int, obj) -> None:
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def _token_ok(self) -> bool:
        auth = self.headers.get("Authorization") or ""
        with STATE.lock:
            ok = auth.startswith("Bearer ") and auth[7:] in STATE.valid
            if not ok:
                STATE.rejected_401 += 1
        if not ok:
            self._json(401, {"error": {"code": "subscription_sharing_invalid_user", "message": "token not current"}})
        return ok

    def do_GET(self):
        if self.path == "/_stub/state":
            with STATE.lock:
                return self._json(200, {"refreshes": STATE.refreshes, "rejected_401": STATE.rejected_401,
                                        "refresh_fields": STATE.refresh_fields, "requests": STATE.requests})
        if self.path == "/v1/models":
            if not self._token_ok():
                return None
            return self._json(200, {"data": [{"id": "stub-fast", "visibility": "list", "display_name": "Stub"}]})
        return self._json(404, {"error": {"code": "not_found"}})

    def do_POST(self):
        raw = self._body()
        if self.path == "/api/accounts/oauth/token":
            fields = {k: v[0] for k, v in urllib.parse.parse_qs(raw.decode()).items()}
            with STATE.lock:
                STATE.refresh_fields.append({k: v for k, v in fields.items() if k != "refresh_token"})
                if fields.get("grant_type") != "refresh_token" or fields.get("client_id") != CLIENT_ID:
                    return self._json(400, {"error": "invalid_request"})
                if fields.get("refresh_token") != STATE.refresh_token:
                    return self._json(400, {"error": "refresh_token_reused"})
                STATE.refreshes += 1
                tokens = STATE.issue()
            return self._json(200, tokens)
        if self.path != "/v1/responses":
            return self._json(404, {"error": {"code": "not_found"}})
        if not self._token_ok():
            return None
        body = json.loads(raw or b"{}")
        bad = violations(body)
        with STATE.lock:
            STATE.requests.append({"body": body, "violations": bad,
                                   "accept": self.headers.get("Accept"), "user_agent": self.headers.get("User-Agent")})
        if bad:
            return self._json(400, {"error": {"code": "subscription_sharing_unsupported_capability",
                                              "message": "; ".join(bad)}})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for ev in events_for(body):
            self.wfile.write(f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.005)
        self.close_connection = True


def write_credentials(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rec = {"client_id": CLIENT_ID, "ext_agent_host_id": f"urn:uuid:{uuid.uuid4()}", "access_token": "stub-at-initial",
           "refresh_token": "stub-rt-0", "token_type": "Bearer", "expires_in": 3600, "expires_at": time.time() + 60,
           "scopes": ["chatgpt.tokens.use.direct", "offline_access", "openid"], "email": "it@example.org",
           "subject": "it-user"}
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--write-credentials")
    a = ap.parse_args()
    if a.write_credentials:
        write_credentials(a.write_credentials)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.daemon_threads = True
    print(f"stub: listening on 127.0.0.1:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
