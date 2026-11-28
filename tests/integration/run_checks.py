"""Integration checks against a running LiteLLM proxy with the openai_siwc provider and the stub upstream.

    python run_checks.py --proxy http://127.0.0.1:4000 --stub http://127.0.0.1:18080 \
        --credentials /tmp/siwc/credentials.json --log /tmp/litellm.log

Standard library only (runs inside the LiteLLM image). Exercises /v1/chat/completions (stream and not, with and
without function tools) and /v1/responses (stream and not, function tools, the second round with the tool result)
through LiteLLM's Responses -> chat bridge, the usage-limit error, the token refresh against the stub's token
endpoint, and that no token value reaches the proxy log.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import time
import unittest
import urllib.error
import urllib.request

ARGS: argparse.Namespace
TOOL_CHAT = {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
                                              "parameters": {"type": "object", "properties": {
                                                  "city": {"type": "string"}}, "required": ["city"]}}}
TOOL_RESPONSES = {"type": "function", "name": "get_weather", "description": "Weather for a city",
                  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}


def request(path: str, body: dict | None = None, base: str | None = None, timeout: float = 60):
    url = (base or ARGS.proxy) + path
    headers = {"Content-Type": "application/json"}
    if base is None and os.environ.get("LITELLM_MASTER_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["LITELLM_MASTER_KEY"]
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def sse(raw: str) -> list[dict]:
    out = []
    for line in raw.splitlines():
        if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
            try:
                out.append(json.loads(line[5:].strip()))
            except ValueError:
                pass
    return out


def stub_state() -> dict:
    return json.loads(request("/_stub/state", base=ARGS.stub)[1])


def last_upstream() -> dict:
    return stub_state()["requests"][-1]


class Proxy(unittest.TestCase):
    maxDiff = None

    def test_01_chat_non_stream(self):
        status, raw = request("/v1/chat/completions", {
            "model": "siwc-fast", "temperature": 0.3, "max_tokens": 50, "user": "u1",
            "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Say hello."}]})
        self.assertEqual(status, 200, raw)
        js = json.loads(raw)
        self.assertEqual(js["choices"][0]["message"]["content"], "Hello from the stub.")
        self.assertEqual(js["choices"][0]["finish_reason"], "stop")
        self.assertEqual((js["usage"]["prompt_tokens"], js["usage"]["completion_tokens"]), (21, 5))
        up = last_upstream()
        self.assertEqual(up["violations"], [])
        body = up["body"]
        self.assertEqual((body["model"], body["instructions"], body["reasoning"]), ("stub-fast", "Be brief.",
                                                                                     {"effort": "low"}))
        self.assertEqual(body["input"], [{"role": "user", "content": "Say hello."}])
        self.assertEqual(up["accept"], "text/event-stream")
        self.assertTrue(up["user_agent"].startswith("litellm-openai-siwc/"))

    def test_02_chat_stream_with_usage(self):
        status, raw = request("/v1/chat/completions", {
            "model": "siwc-fast", "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "Say hello."}]})
        self.assertEqual(status, 200, raw)
        chunks = sse(raw)
        text = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))
        self.assertEqual(text, "Hello from the stub.")
        finishes = [c["choices"][0].get("finish_reason") for c in chunks if c.get("choices")]
        self.assertIn("stop", finishes)
        self.assertTrue(any((c.get("usage") or {}).get("completion_tokens") == 5 for c in chunks), chunks[-2:])
        self.assertGreater(len([c for c in chunks if c.get("choices") and c["choices"][0]["delta"].get("content")]), 1)

    def test_03_chat_tools(self):
        status, raw = request("/v1/chat/completions", {
            "model": "siwc-fast", "tools": [TOOL_CHAT], "tool_choice": "auto",
            "messages": [{"role": "user", "content": "Weather in Paris?"}]})
        self.assertEqual(status, 200, raw)
        choice = json.loads(raw)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        call = choice["message"]["tool_calls"][0]
        self.assertEqual((call["id"], call["function"]["name"], json.loads(call["function"]["arguments"])),
                         ("call_stub_1", "get_weather", {"city": "Paris"}))
        body = last_upstream()["body"]
        self.assertEqual(body["tools"][0]["type"], "namespace")
        self.assertEqual(body["tools"][0]["tools"][0]["name"], "get_weather")
        self.assertEqual(body["tool_choice"], "auto")
        # the second round: the tool result goes back as function_call + function_call_output with the namespace
        status, raw = request("/v1/chat/completions", {
            "model": "siwc-fast", "tools": [TOOL_CHAT],
            "messages": [{"role": "user", "content": "Weather in Paris?"},
                         {"role": "assistant", "content": None, "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": call["id"], "content": "sunny, 21 C"}]})
        self.assertEqual(status, 200, raw)
        self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "The tool said: sunny, 21 C.")
        items = last_upstream()["body"]["input"]
        self.assertEqual([i.get("type", i.get("role")) for i in items], ["user", "function_call",
                                                                          "function_call_output"])
        self.assertEqual(items[1]["namespace"], "caller_tools")

    def test_04_chat_stream_tools(self):
        status, raw = request("/v1/chat/completions", {
            "model": "siwc-fast", "stream": True, "tools": [TOOL_CHAT],
            "messages": [{"role": "user", "content": "Weather in Paris?"}]})
        self.assertEqual(status, 200, raw)
        deltas = [tc for c in sse(raw) if c.get("choices") for tc in c["choices"][0]["delta"].get("tool_calls") or []]
        self.assertTrue(deltas, raw[:500])
        self.assertEqual(deltas[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads("".join(d["function"].get("arguments") or "" for d in deltas)), {"city": "Paris"})
        finishes = [c["choices"][0].get("finish_reason") for c in sse(raw) if c.get("choices")]
        self.assertIn("tool_calls", finishes)

    def test_05_responses_stream_function_tools(self):
        status, raw = request("/v1/responses", {
            "model": "siwc-fast", "stream": True, "tools": [TOOL_RESPONSES], "max_output_tokens": 100,
            "input": [{"role": "user", "content": "Weather in Paris?"}]})
        self.assertEqual(status, 200, raw)
        events = sse(raw)
        types = [e.get("type") for e in events]
        self.assertIn("response.completed", types, types)
        calls = [e["item"] for e in events if e.get("type") == "response.output_item.done"
                 and (e.get("item") or {}).get("type") == "function_call"]
        self.assertTrue(calls, types)
        call = calls[-1]
        self.assertEqual((call["name"], json.loads(call["arguments"])), ("get_weather", {"city": "Paris"}))
        self.assertEqual(last_upstream()["violations"], [])
        status, raw = request("/v1/responses", {
            "model": "siwc-fast", "stream": True, "tools": [TOOL_RESPONSES],
            "input": [{"role": "user", "content": "Weather in Paris?"},
                      {"type": "function_call", "call_id": call["call_id"], "name": "get_weather",
                       "arguments": call["arguments"]},
                      {"type": "function_call_output", "call_id": call["call_id"], "output": "sunny"}]})
        self.assertEqual(status, 200, raw)
        events = sse(raw)
        text = "".join(e.get("delta") or "" for e in events if e.get("type") == "response.output_text.delta")
        self.assertEqual(text, "The tool said: sunny.")
        self.assertIn("response.completed", [e.get("type") for e in events])
        items = last_upstream()["body"]["input"]
        self.assertIn("function_call_output", [i.get("type") for i in items])

    def test_06_responses_non_stream(self):
        status, raw = request("/v1/responses", {"model": "siwc-fast", "input": "Say hello.",
                                                "instructions": "Be brief."})
        self.assertEqual(status, 200, raw)
        js = json.loads(raw)
        texts = [c.get("text") for o in js.get("output") or [] if o.get("type") == "message"
                 for c in o.get("content") or []]
        self.assertEqual(texts, ["Hello from the stub."])
        self.assertEqual(last_upstream()["body"]["instructions"], "Be brief.")

    def test_07_usage_limit(self):
        before = len([r for r in stub_state()["requests"] if r["body"].get("model") == "stub-limit"])
        status, raw = request("/v1/chat/completions", {"model": "siwc-limit",
                                                       "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(status, 429, raw)
        self.assertIn("subscription_sharing_usage_limit_exceeded", raw)
        status, raw = request("/v1/responses", {"model": "siwc-limit", "stream": True, "input": "x"})
        failed = [e for e in sse(raw) if e.get("type") in ("response.failed", "error")]
        print(f"note: /v1/responses stream with a route error -> HTTP {status}, "
              f"{'response.failed event' if failed else 'no failed event'}", file=sys.stderr)
        self.assertTrue(status == 429 or failed, raw[:500])
        after = len([r for r in stub_state()["requests"] if r["body"].get("model") == "stub-limit"])
        self.assertEqual(after - before, 2)            # one upstream call per request: no retries on the plan

    def test_10_client_parameters(self):
        """What reaches the route of a client's reasoning effort and response format, with and without
        allowed_openai_params (siwc-effort has it, siwc-fast not)."""
        schema = {"type": "json_schema", "json_schema": {"name": "out", "schema": {"type": "object"}}}
        seen = {}
        for model in ("siwc-fast", "siwc-effort"):
            status, raw = request("/v1/chat/completions", {
                "model": model, "reasoning_effort": "high", "response_format": schema,
                "messages": [{"role": "user", "content": "x"}]})
            self.assertEqual(status, 200, raw)
            body = last_upstream()["body"]
            seen[("chat", model)] = ((body.get("reasoning") or {}).get("effort"),
                                     (body.get("text") or {}).get("format"))
            status, raw = request("/v1/responses", {"model": model, "input": "x", "reasoning": {"effort": "high"},
                                                    "text": {"format": {"type": "json_schema", "name": "out",
                                                                        "schema": {"type": "object"}}}})
            self.assertEqual(status, 200, raw)
            body = last_upstream()["body"]
            seen[("responses", model)] = ((body.get("reasoning") or {}).get("effort"),
                                          (body.get("text") or {}).get("format"))
        for k, v in seen.items():
            print(f"note: {k[0]} {k[1]}: effort={v[0]} text.format={'yes' if v[1] else 'no'}", file=sys.stderr)
        # measured with 1.108.11 and 1.111.0 (README, "Limits"): the effort needs allowed_openai_params, the alias
        # default applies without it; the response format passes either way
        for api in ("chat", "responses"):
            self.assertEqual(seen[(api, "siwc-fast")][0], "low")
            self.assertEqual(seen[(api, "siwc-effort")][0], "high")
            for model in ("siwc-fast", "siwc-effort"):
                self.assertEqual(seen[(api, model)][1]["type"], "json_schema")

    def test_11_hosted_web_search(self):
        status, raw = request("/v1/responses", {"model": "siwc-web", "stream": True, "input": "Weather tomorrow?"})
        self.assertEqual(status, 200, raw)
        events = sse(raw)
        text = "".join(e.get("delta") or "" for e in events if e.get("type") == "response.output_text.delta")
        self.assertEqual(text, "Hello from the stub.")
        self.assertEqual(last_upstream()["body"]["tools"], [{"user_location": {"type": "approximate", "country": "US"},
                                                             "type": "web_search"}])
        shown = any((e.get("item") or {}).get("type") == "web_search_call" for e in events)
        print(f"note: web_search_call events reach the client through the bridge: {shown}", file=sys.stderr)
        self.assertFalse(shown)                         # README, "Limits"
        with open(ARGS.log, encoding="utf-8", errors="replace") as fh:
            self.assertIn("searches=1", fh.read())

    def test_12_refresh(self):
        st = stub_state()
        self.assertGreaterEqual(st["refreshes"], 1)
        self.assertEqual(st["rejected_401"], 0)        # refreshed before the first request, not after a 401
        for f in st["refresh_fields"]:
            self.assertEqual(f, {"grant_type": "refresh_token", "client_id": "oaiapp_integration",
                                 "resource": "https://api.openai.com/v1"})
        with open(ARGS.credentials, encoding="utf-8") as fh:
            rec = json.load(fh)
        self.assertNotEqual(rec["refresh_token"], "stub-rt-0")
        self.assertTrue(rec["access_token"].startswith("stub-at-"))
        self.assertEqual(rec["client_id"], "oaiapp_integration")
        self.assertEqual(stat.S_IMODE(os.stat(ARGS.credentials).st_mode), 0o600)

    def test_13_no_tokens_in_the_log(self):
        with open(ARGS.log, encoding="utf-8", errors="replace") as fh:
            log = fh.read()
        self.assertIn("openai-siwc", log)                  # the provider's own lines are there
        for marker in ("stub-at-", "stub-rt-", "Bearer stub"):
            self.assertNotIn(marker, log)


def wait_ready(timeout: float = 180) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if request("/health/liveliness", timeout=5)[0] == 200:
                return
        except OSError:
            pass
        try:
            with open(ARGS.log, encoding="utf-8", errors="replace") as fh:
                if "Application startup failed" in fh.read():
                    raise SystemExit("proxy startup failed")
        except OSError:
            pass
        time.sleep(1)
    raise SystemExit("proxy did not become ready")


def main() -> int:
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", default="http://127.0.0.1:4000")
    ap.add_argument("--stub", default="http://127.0.0.1:18080")
    ap.add_argument("--credentials", required=True)
    ap.add_argument("--log", required=True)
    ARGS = ap.parse_args()
    wait_ready()
    suite = unittest.TestLoader().loadTestsFromTestCase(Proxy)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
