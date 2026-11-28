"""The standalone server in-process against the fake route on 127.0.0.1."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import unittest
import urllib.error
import urllib.request

from litellm_openai_siwc import server as srv_mod
from litellm_openai_siwc.config import Alias, Config
from litellm_openai_siwc.service import Service
from litellm_openai_siwc.translate import NAMESPACE, sse_events
from tests.helpers import FakeCreds, FakeUpstream

COMPLETED = {"type": "response.completed", "response": {"id": "resp_1", "status": "completed", "output": [],
                                                        "usage": {"input_tokens": 9, "output_tokens": 3}}}


class ServerCase(unittest.TestCase):
    api_key: str | None = None

    def setUp(self):
        self.up = FakeUpstream()
        self.addCleanup(self.up.close)
        self.creds = FakeCreds()
        cfg = Config(credentials="/nonexistent", api_base=self.up.base + "/v1", timeout_s=10, aliases={
            "fast-web": Alias("fast-web", "gpt-x", "low", {"type": "web_search"}),
            "unset": Alias("unset", None)})
        self.service = Service(cfg, creds=self.creds)
        self.srv = srv_mod.serve(self.service, "127.0.0.1", 0, self.api_key)
        threading.Thread(target=self.srv.serve_forever, args=(0.05,), daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.base = f"http://127.0.0.1:{self.srv.server_port}"

    def call(self, path, body=None, headers=None, method=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()


class Responses(ServerCase):
    def setUp(self):
        super().setUp()
        self.up.events = [{"type": "response.created", "response": {"id": "resp_1"}},
                          {"type": "response.output_item.done", "item": {"type": "web_search_call", "id": "ws_1"}},
                          {"type": "response.output_text.delta", "delta": "Cloudy."},
                          {"type": "response.completed", "response": {
                              "id": "resp_1", "status": "completed",
                              "output": [{"type": "message", "content": [{"type": "output_text", "text": "Cloudy."}]}],
                              "usage": {"input_tokens": 9, "output_tokens": 3}}}]

    def test_stream_passes_events_on(self):
        status, raw = self.call("/v1/responses", {"model": "fast-web", "stream": True, "input": "Weather tomorrow?",
                                                  "temperature": 0.3})
        self.assertEqual(status, 200)
        got = list(sse_events(raw.splitlines()))
        self.assertEqual([e["type"] for e in got], [e["type"] for e in self.up.events])
        self.assertIn("event: response.completed\n", raw)
        sent = self.up.responses_bodies()[0]
        self.assertEqual((sent["model"], sent["stream"], sent["store"], sent["tools"], sent["reasoning"]),
                         ("gpt-x", True, False, [{"type": "web_search"}], {"effort": "low"}))
        self.assertNotIn("temperature", sent)
        headers = self.up.requests[-1][2]
        self.assertEqual(headers["Authorization"], "Bearer fake-token")
        self.assertEqual(headers["Accept"], "text/event-stream")

    def test_without_stream_the_final_response(self):
        status, raw = self.call("/v1/responses", {"model": "fast-web", "input": "Weather tomorrow?"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["output"][0]["content"][0]["text"], "Cloudy.")

    def test_empty_final_output_filled_from_items(self):
        call = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "get_state",
                "namespace": NAMESPACE, "arguments": "{}"}
        self.up.events = [{"type": "response.output_item.done", "output_index": 0, "item": call},
                          {"type": "response.completed", "response": {"id": "resp_1", "output": [], "usage": {}}}]
        status, raw = self.call("/v1/responses", {"model": "fast-web", "stream": True, "input": "x"})
        done = [e for e in sse_events(raw.splitlines()) if e["type"] == "response.completed"][0]
        self.assertEqual((status, done["response"]["output"]), (200, [call]))
        status, raw = self.call("/v1/responses", {"model": "fast-web", "input": "x"})
        self.assertEqual((status, json.loads(raw)["output"]), (200, [call]))

    def test_function_tools_go_into_the_namespace(self):
        self.call("/v1/responses", {"model": "fast-web", "input": "x", "tools": [
            {"type": "function", "name": "get_state", "parameters": {"type": "object", "properties": {}}}]})
        tools = self.up.responses_bodies()[0]["tools"]
        self.assertEqual([t.get("name", t["type"]) for t in tools], [NAMESPACE, "web_search"])

    def test_errors(self):
        self.up.events = [{"type": "response.failed", "response": {"error": {
            "code": "subscription_sharing_usage_limit_exceeded", "message": "limit"}}}]
        status, raw = self.call("/v1/responses", {"model": "fast-web", "input": "x"})
        self.assertEqual((status, json.loads(raw)["error"]["code"]), (429, "subscription_sharing_usage_limit_exceeded"))
        status, raw = self.call("/v1/responses", {"model": "fast-web", "stream": True, "input": "x"})
        self.assertEqual(status, 200)             # already streaming: the failure event is passed on
        self.assertIn("response.failed", raw)
        self.up.status, self.up.error_body = 503, b'{"detail": "direct routing unavailable"}'
        status, raw = self.call("/v1/responses", {"model": "fast-web", "stream": True, "input": "x"})
        self.assertEqual((status, json.loads(raw)["error"]["code"]), (503, "admission"))   # before the stream
        self.up.status = 200
        self.up.events = [{"type": "response.output_text.delta", "delta": "Hal"}]
        status, raw = self.call("/v1/responses", {"model": "fast-web", "input": "x"})
        self.assertEqual((status, json.loads(raw)["error"]["code"]), (502, "stream_ended"))
        status, raw = self.call("/v1/responses", {"model": "unset", "input": "x"})
        self.assertEqual((status, json.loads(raw)["error"]["code"]), (503, "no_model_configured"))


class Chat(ServerCase):
    def test_non_stream_text_and_usage(self):
        self.up.events = [{"type": "response.output_text.delta", "delta": "Hel"},
                          {"type": "response.output_text.delta", "delta": "lo"}, COMPLETED]
        status, raw = self.call("/v1/chat/completions", {"model": "gpt-direct", "max_tokens": 5, "messages": [
            {"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]})
        self.assertEqual(status, 200)
        js = json.loads(raw)
        self.assertEqual((js["object"], js["model"]), ("chat.completion", "gpt-direct"))
        self.assertEqual(js["choices"][0], {"index": 0, "message": {"role": "assistant", "content": "Hello"},
                                            "finish_reason": "stop"})
        self.assertEqual(js["usage"], {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12})
        sent = self.up.responses_bodies()[0]
        self.assertEqual((sent["model"], sent["instructions"]), ("gpt-direct", "Be brief."))  # unknown alias = slug
        self.assertNotIn("max_tokens", sent)

    def test_stream_with_tool_call_chunks_and_usage(self):
        self.up.events = [
            {"type": "response.output_item.added", "item": {"type": "function_call", "id": "fc_1", "call_id": "c1",
                                                            "name": "get_state", "arguments": ""}},
            {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": "{\"a\":"},
            {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": "1}"},
            {"type": "response.output_item.done", "item": {"type": "function_call", "id": "fc_1", "call_id": "c1",
                                                           "name": "get_state", "arguments": "{\"a\":1}"}},
            COMPLETED]
        status, raw = self.call("/v1/chat/completions", {
            "model": "fast-web", "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"type": "function", "function": {"name": "get_state", "parameters": {}}}]})
        self.assertEqual(status, 200)
        self.assertTrue(raw.rstrip().endswith("data: [DONE]"))
        chunks = list(sse_events(raw.splitlines()))
        self.assertEqual(chunks[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})
        calls = [c["choices"][0]["delta"]["tool_calls"][0] for c in chunks[1:4]]
        self.assertEqual(calls[0], {"index": 0, "id": "c1", "type": "function",
                                    "function": {"name": "get_state", "arguments": ""}})
        self.assertEqual("".join(c["function"]["arguments"] for c in calls), "{\"a\":1}")
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual((chunks[-1]["choices"], chunks[-1]["usage"]["total_tokens"]), ([], 12))
        self.assertTrue(all(c["object"] == "chat.completion.chunk" and c["id"] == chunks[0]["id"] for c in chunks))

    def test_error_in_the_stream(self):
        self.up.events = [{"type": "response.output_text.delta", "delta": "a"},
                          {"type": "response.failed", "response": {"error": {
                              "code": "subscription_sharing_usage_unavailable", "message": "later"}}}]
        status, raw = self.call("/v1/chat/completions", {"model": "fast-web", "stream": True,
                                                         "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(status, 200)
        chunks = list(sse_events(raw.splitlines()))
        self.assertEqual(chunks[-1]["error"]["code"], "subscription_sharing_usage_unavailable")
        self.assertTrue(raw.rstrip().endswith("data: [DONE]"))
        status, raw = self.call("/v1/chat/completions", {"model": "fast-web",
                                                         "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(status, 503)

    def test_401_refreshes_once_and_retries(self):
        self.up.statuses = [401]
        self.up.events = [{"type": "response.output_text.delta", "delta": "ok"}, COMPLETED]
        status, raw = self.call("/v1/chat/completions", {"model": "fast-web",
                                                         "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual((status, json.loads(raw)["choices"][0]["message"]["content"]), (200, "ok"))
        self.assertEqual(self.creds.forced, ["fake-token"])
        auths = [h["Authorization"] for m, p, h, _ in self.up.requests if p == "/v1/responses"]
        self.assertEqual(auths, ["Bearer fake-token", "Bearer fake-token-2"])
        self.up.statuses = [401, 401]
        self.up.error_body = b'{"error": {"code": "subscription_sharing_invalid_user"}}'
        status, raw = self.call("/v1/chat/completions", {"model": "fast-web",
                                                         "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual((status, json.loads(raw)["error"]["code"]), (401, "subscription_sharing_invalid_user"))
        self.assertEqual(len(self.creds.notices), 1)

    def test_login_needed_is_503_and_nothing_is_sent(self):
        self.creds.fail = "no credential file"
        status, raw = self.call("/v1/chat/completions", {"model": "fast-web",
                                                         "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual((status, json.loads(raw)["error"]["code"]), (503, "login_needed"))
        self.assertEqual(self.up.responses_bodies(), [])

    def test_unreachable_route(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        self.service.cfg = Config(credentials="/x", api_base=f"http://127.0.0.1:{port}/v1")
        status, raw = self.call("/v1/chat/completions", {"model": "x", "messages": []})
        self.assertEqual((status, json.loads(raw)["error"]["code"]), (502, "upstream_unreachable"))


class Endpoints(ServerCase):
    def test_health_and_models(self):
        status, raw = self.call("/health")
        js = json.loads(raw)
        self.assertEqual((status, js["credentials"]), (200, "ok"))
        self.assertIn("version", js)
        status, raw = self.call("/v1/models")
        ids = [m["id"] for m in json.loads(raw)["data"]]
        self.assertEqual(ids, ["fast-web", "gpt-x"])             # alias first, hidden models left out
        self.call("/v1/models")
        self.assertEqual(len([r for r in self.up.requests if r[1] == "/v1/models"]), 1)   # cached

    def test_bad_requests(self):
        self.assertEqual(self.call("/v1/other", {})[0], 404)
        self.assertEqual(self.call("/nope")[0], 404)
        self.assertEqual(self.call("/v1/chat/completions", [1])[0], 400)
        self.assertEqual(self.call("/v1/responses", {"input": "x"})[0], 400)          # no model
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=b"{bad", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(e.exception.code, 400)
        conn = http.client.HTTPConnection("127.0.0.1", self.srv.server_port, timeout=5)
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Content-Length", str(srv_mod.MAX_BODY + 1))
        conn.endheaders()
        self.assertEqual(conn.getresponse().status, 413)
        conn.close()


class ApiKey(ServerCase):
    api_key = "server-key"

    def test_key_required_except_for_health(self):
        self.assertEqual(self.call("/health")[0], 200)
        self.assertEqual(self.call("/v1/models")[0], 401)
        body = {"model": "x", "messages": [{"role": "user", "content": "x"}]}
        self.assertEqual(self.call("/v1/chat/completions", body)[0], 401)
        self.assertEqual(self.call("/v1/chat/completions", body, {"Authorization": "Bearer wrong"})[0], 401)
        self.assertEqual(self.call("/v1/chat/completions", body, {"Authorization": "Bearer server-key"})[0], 200)
        self.assertEqual(self.up.responses_bodies().__len__(), 1)


class Main(unittest.TestCase):
    def test_configuration_error_exits_2(self):
        import os
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            f.write('{"bad_key": 1}')
        self.addCleanup(os.unlink, f.name)
        self.assertEqual(srv_mod.main(["--config", f.name]), 2)


if __name__ == "__main__":
    unittest.main()
