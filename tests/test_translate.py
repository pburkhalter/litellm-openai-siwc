"""Chat/Responses -> route requests, the SSE parser, the collector and error mapping."""

from __future__ import annotations

import json
import unittest

from litellm_openai_siwc import translate as tr
from tests import helpers  # noqa: F401  (sys.path)

TOOL = {"type": "function", "function": {"name": "light_on", "description": "Turn a light on",
                                         "parameters": {"type": "object", "properties": {"area": {"oneOf": [
                                             {"const": "kitchen"}]}}, "required": ["area"]}}}


class ChatToResponses(unittest.TestCase):
    def test_messages_tools_and_rules_of_the_route(self):
        body = {"model": "fast", "max_tokens": 160, "temperature": 0.7, "top_p": 0.8, "stream": False,
                "stop": ["x"], "user": "u", "seed": 1, "n": 1, "logprobs": True, "metadata": {"a": 1},
                "tool_choice": "auto", "tools": [TOOL],
                "messages": [{"role": "system", "content": "Be brief."}, {"role": "developer", "content": "English."},
                             {"role": "user", "content": "Light on."},
                             {"role": "assistant", "content": None, "tool_calls": [
                                 {"id": "call_1", "type": "function",
                                  "function": {"name": "light_on", "arguments": "{\"area\":\"kitchen\"}"}}]},
                             {"role": "tool", "tool_call_id": "call_1", "content": "{\"ok\":true}"},
                             {"role": "user", "content": [{"type": "text", "text": "Thanks"}]}]}
        r = tr.chat_to_responses(body, "gpt-x", "low")
        self.assertEqual((r["model"], r["store"], r["stream"]), ("gpt-x", False, True))
        self.assertEqual(r["instructions"], "Be brief.\n\nEnglish.")
        for k in ("max_tokens", "max_output_tokens", "temperature", "top_p", "stop", "user", "messages", "seed", "n",
                  "logprobs", "metadata"):
            self.assertNotIn(k, r)
        self.assertEqual(r["input"][0], {"role": "user", "content": "Light on."})
        self.assertEqual(r["input"][1], {"type": "function_call", "call_id": "call_1", "name": "light_on",
                                         "namespace": tr.NAMESPACE, "arguments": "{\"area\":\"kitchen\"}"})
        self.assertEqual(r["input"][2], {"type": "function_call_output", "call_id": "call_1",
                                         "output": "{\"ok\":true}"})
        self.assertEqual(r["input"][3], {"role": "user", "content": [{"type": "input_text", "text": "Thanks"}]})
        ns = r["tools"][0]
        self.assertEqual((ns["type"], ns["name"]), ("namespace", tr.NAMESPACE))
        self.assertEqual(ns["tools"][0]["name"], "light_on")
        self.assertEqual(ns["tools"][0]["parameters"], TOOL["function"]["parameters"])  # oneOf/const untouched
        self.assertEqual(r["tool_choice"], "auto")
        self.assertEqual(r["reasoning"], {"effort": "low"})

    def test_plain_question_effort_and_tool_choice(self):
        r = tr.chat_to_responses({"messages": [{"role": "user", "content": "Hi"}]}, "gpt-x")
        self.assertEqual(r, {"model": "gpt-x", "input": [{"role": "user", "content": "Hi"}], "store": False,
                             "stream": True})
        r = tr.chat_to_responses({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "high"},
                                 "m", "low")
        self.assertEqual(r["reasoning"], {"effort": "high"})
        r = tr.chat_to_responses({"messages": [], "tools": [TOOL], "tool_choice": {
            "type": "function", "function": {"name": "light_on"}}, "parallel_tool_calls": False}, "m")
        self.assertEqual((r["tool_choice"], r["parallel_tool_calls"]),
                         ({"type": "function", "name": "light_on"}, False))
        r = tr.chat_to_responses({"messages": [], "tool_choice": "auto", "parallel_tool_calls": True}, "m")
        self.assertNotIn("tool_choice", r)     # no tools: no tool_choice
        self.assertNotIn("parallel_tool_calls", r)

    def test_hosted_tools_next_to_the_namespace(self):
        ws = {"type": "web_search", "user_location": {"type": "approximate", "country": "US"}}
        r = tr.chat_to_responses({"messages": [{"role": "user", "content": "Weather?"}]}, "m", "low", [ws])
        self.assertEqual(r["tools"], [ws])
        r = tr.chat_to_responses({"messages": [], "tools": [TOOL], "tool_choice": "auto"}, "m", None, [ws])
        self.assertEqual([t["type"] for t in r["tools"]], ["namespace", "web_search"])
        r["tools"][1]["user_location"]["country"] = "changed"
        self.assertEqual(ws["user_location"]["country"], "US")   # the config is never changed by a request

    def test_images_files_and_unsupported_parts(self):
        r = tr.chat_to_responses({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "low"}},
            {"type": "image_url", "image_url": "https://example.org/a.png"},
            {"type": "file", "file": {"file_data": "data:application/pdf;base64,AAAA", "filename": "a.pdf"}},
            {"type": "file", "file": {}},
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
            "not a part"]}]}, "m")
        self.assertEqual(r["input"][0]["content"], [
            {"type": "input_text", "text": "What is this?"},
            {"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "low"},
            {"type": "input_image", "image_url": "https://example.org/a.png"},
            {"type": "input_file", "file_data": "data:application/pdf;base64,AAAA", "filename": "a.pdf"}])

    def test_response_format(self):
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        r = tr.chat_to_responses({"messages": [], "response_format": {"type": "json_schema", "json_schema": {
            "name": "out", "schema": schema, "strict": True}}}, "m")
        self.assertEqual(r["text"], {"format": {"type": "json_schema", "name": "out", "schema": schema,
                                                "strict": True}})
        r = tr.chat_to_responses({"messages": [], "response_format": {"type": "json_object"}}, "m")
        self.assertEqual(r["text"], {"format": {"type": "json_object"}})
        r = tr.chat_to_responses({"messages": [], "response_format": {"type": "text"}}, "m")
        self.assertNotIn("text", r)

    def test_malformed_parts_are_skipped(self):
        r = tr.chat_to_responses({"messages": ["x", {"role": "assistant", "content": [
            {"type": "output_text", "text": "a"}], "tool_calls": ["bad"]}, {"role": "other"}],
            "tools": [{"type": "function", "function": {}}, {"type": "web_search"}, "x"]}, "m")
        self.assertEqual(r["input"], [{"role": "assistant", "content": "a"}])
        self.assertNotIn("tools", r)


class ResponsesToRoute(unittest.TestCase):
    def test_request(self):
        ws = {"type": "web_search", "user_location": {"type": "approximate", "country": "US"}}
        body = {"model": "fast-web", "stream": True, "store": True, "temperature": 0.2, "top_p": 0.9,
                "max_output_tokens": 160, "metadata": {"a": 1}, "user": "u", "truncation": "auto",
                "previous_response_id": "resp_1", "include": ["reasoning.encrypted_content"], "background": False,
                "instructions": "Be brief.", "tool_choice": "auto", "parallel_tool_calls": True,
                "input": [{"role": "system", "content": "Answer in English."},
                          {"role": "user", "content": "Is the office light on?"},
                          {"type": "reasoning", "id": "rs_1", "summary": []},
                          {"type": "web_search_call", "id": "ws_1", "status": "completed"},
                          {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "get_state",
                           "arguments": "{}"},
                          {"type": "function_call_output", "call_id": "call_1", "output": "off"},
                          {"type": "message", "id": "msg_1", "role": "assistant",
                           "content": [{"type": "output_text", "text": "Off."}]},
                          {"type": "item_reference", "id": "x"}, "junk"],
                "tools": [{"type": "function", "name": "get_state", "description": "State",
                           "parameters": {"type": "object", "properties": {}}, "strict": False},
                          {"type": "web_search"}, {"type": "file_search", "vector_store_ids": ["v"]},
                          {"type": "mcp", "server_label": "x"}, {"type": "function"}]}
        r = tr.responses_to_route(body, "gpt-x", "low", [ws])
        self.assertEqual((r["model"], r["store"], r["stream"]), ("gpt-x", False, True))
        for k in ("temperature", "top_p", "max_output_tokens", "metadata", "user", "truncation",
                  "previous_response_id", "include", "background"):
            self.assertNotIn(k, r)
        self.assertEqual((r["instructions"], r["tool_choice"], r["parallel_tool_calls"]),
                         ("Be brief.", "auto", True))
        self.assertEqual(r["reasoning"], {"effort": "low"})
        self.assertEqual([i.get("type", i.get("role")) for i in r["input"]],
                         ["developer", "user", "function_call", "function_call_output", "message"])
        self.assertEqual(r["input"][0], {"role": "developer", "content": "Answer in English."})
        self.assertTrue(all("id" not in i for i in r["input"]))
        self.assertEqual(r["input"][2]["namespace"], tr.NAMESPACE)
        ns, search = r["tools"]  # file_search and mcp dropped, the caller's web_search not doubled by the alias's
        self.assertEqual((ns["type"], ns["name"], [t["name"] for t in ns["tools"]]),
                         ("namespace", tr.NAMESPACE, ["get_state"]))
        self.assertEqual(search, {"type": "web_search"})
        self.assertEqual(body["input"][0]["role"], "system")     # the caller's body is not changed

    def test_plain_and_effort(self):
        r = tr.responses_to_route({"input": "Hi", "reasoning": {"effort": "medium"}}, "m", "low")
        self.assertEqual(r, {"model": "m", "store": False, "stream": True, "input": [{"role": "user", "content": "Hi"}],
                             "reasoning": {"effort": "medium"}})
        r = tr.responses_to_route({"input": [], "reasoning": {"summary": "auto"}}, "m", "low")
        self.assertEqual(r["reasoning"], {"summary": "auto", "effort": "low"})
        r = tr.responses_to_route({"input": [], "tool_choice": "auto", "parallel_tool_calls": False}, "m")
        self.assertNotIn("tool_choice", r)
        self.assertNotIn("tools", r)
        self.assertNotIn("parallel_tool_calls", r)


def collect(events):
    c = tr.Collector()
    deltas = []
    for e in events:
        deltas += c.feed(e)
    return c, deltas


class Collect(unittest.TestCase):
    def test_text_and_usage(self):
        c, d = collect([{"type": "response.created"}, {"type": "response.output_text.delta", "delta": "Hel"},
                        {"type": "response.output_text.delta", "delta": ""},
                        {"type": "response.output_text.delta", "delta": "lo"},
                        {"type": "response.completed", "response": {"usage": {
                            "input_tokens": 12, "output_tokens": 3, "total_tokens": 15,
                            "input_tokens_details": {"cached_tokens": 8},
                            "output_tokens_details": {"reasoning_tokens": 2}}}}])
        self.assertTrue(c.completed)
        self.assertEqual(d, [{"content": "Hel"}, {"content": "lo"}])
        m = tr.completion(c, "fast", "id1", 1)
        self.assertEqual(m["choices"][0]["message"], {"role": "assistant", "content": "Hello"})
        self.assertEqual(m["choices"][0]["finish_reason"], "stop")
        self.assertEqual(m["usage"], {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15,
                                      "prompt_tokens_details": {"cached_tokens": 8},
                                      "completion_tokens_details": {"reasoning_tokens": 2}})

    def test_function_call_streamed_in_chunks(self):
        c, d = collect([
            {"type": "response.output_item.added", "item": {"type": "function_call", "id": "fc_1", "call_id": "call_9",
                                                            "name": "light_on", "namespace": tr.NAMESPACE,
                                                            "arguments": ""}},
            {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": "{\"area\":"},
            {"type": "response.function_call_arguments.delta", "item_id": "fc_unknown", "delta": "x"},
            {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": "\"kitchen\"}"},
            {"type": "response.function_call_arguments.done", "item_id": "fc_1", "arguments": "{\"area\":\"kitchen\"}"},
            {"type": "response.output_item.done", "item": {"type": "function_call", "id": "fc_1", "call_id": "call_9",
                                                           "name": "light_on", "arguments": "{\"area\":\"kitchen\"}"}},
            {"type": "response.completed", "response": {"usage": {}}}])
        self.assertEqual(c.finish_reason(), "tool_calls")
        msg = c.message()
        self.assertIsNone(msg["content"])
        self.assertEqual(msg["tool_calls"], [{"id": "call_9", "type": "function",
                                              "function": {"name": "light_on", "arguments": "{\"area\":\"kitchen\"}"}}])
        self.assertEqual(d[0]["tool_calls"][0]["id"], "call_9")
        self.assertEqual("".join(x["tool_calls"][0]["function"]["arguments"] for x in d), "{\"area\":\"kitchen\"}")
        self.assertEqual(c.call_for("fc_1")["arguments"], "{\"area\":\"kitchen\"}")
        self.assertIsNone(c.call_for("nope"))

    def test_two_parallel_calls_keep_their_index(self):
        c, d = collect([
            {"type": "response.output_item.added", "item": {"type": "function_call", "id": "a", "call_id": "ca",
                                                            "name": "f", "arguments": ""}},
            {"type": "response.output_item.added", "item": {"type": "function_call", "id": "b", "call_id": "cb",
                                                            "name": "g", "arguments": ""}},
            {"type": "response.function_call_arguments.delta", "item_id": "b", "delta": "{}"},
            {"type": "response.function_call_arguments.delta", "item_id": "a", "delta": "{\"x\":1}"},
            {"type": "response.output_item.done", "item": {"type": "function_call", "id": "a", "call_id": "ca",
                                                           "name": "f", "arguments": "{\"x\":1}"}},
            {"type": "response.output_item.done", "item": {"type": "function_call", "id": "b", "call_id": "cb",
                                                           "name": "g", "arguments": "{}"}}])
        self.assertEqual([x["tool_calls"][0]["index"] for x in d], [0, 1, 1, 0])
        self.assertEqual([t["function"]["arguments"] for t in c.message()["tool_calls"]], ["{\"x\":1}", "{}"])

    def test_arguments_completed_by_the_done_event(self):
        c, d = collect([
            {"type": "response.output_item.added", "item": {"type": "function_call", "id": "a", "call_id": "ca",
                                                            "name": "f", "arguments": ""}},
            {"type": "response.function_call_arguments.delta", "item_id": "a", "delta": "{\"x\""},
            {"type": "response.output_item.done", "item": {"type": "function_call", "id": "a", "call_id": "ca",
                                                           "name": "f", "arguments": "{\"x\":1}"}}])
        self.assertEqual("".join(x["tool_calls"][0]["function"]["arguments"] for x in d), "{\"x\":1}")
        c, d = collect([{"type": "response.output_item.done", "item": {"type": "function_call", "id": "fc_2",
                                                                       "call_id": "c2", "name": "f", "arguments": ""}}])
        self.assertEqual(c.message()["tool_calls"][0]["function"]["arguments"], "{}")
        c, d = collect([
            {"type": "response.output_item.added", "item": {"type": "function_call", "id": "a", "call_id": "ca",
                                                            "name": "f", "arguments": ""}},
            {"type": "response.output_item.done", "item": {"type": "function_call", "id": "a", "call_id": "ca",
                                                           "name": "f", "arguments": "{\"y\":2}"}}])
        self.assertEqual(d[-1], {"tool_calls": [{"index": 0, "function": {"arguments": "{\"y\":2}"}}]})

    def test_web_search_is_counted_not_shown(self):
        c, d = collect([
            {"type": "response.output_item.added", "item": {"type": "web_search_call", "id": "ws_1"}},
            {"type": "response.web_search_call.searching", "item_id": "ws_1"},
            {"type": "response.output_item.done", "item": {"type": "web_search_call", "id": "ws_1",
                                                           "status": "completed"}},
            {"type": "response.output_text.delta", "delta": "Cloudy tomorrow."},
            {"type": "response.completed", "response": {"usage": {}}}])
        self.assertEqual((c.searches, c.finish_reason(), c.calls), (1, "stop", []))
        self.assertEqual(d, [{"content": "Cloudy tomorrow."}])

    def test_failures_and_incomplete(self):
        c, _ = collect([{"type": "response.output_text.delta", "delta": "a"},
                        {"type": "response.failed", "response": {"error": {
                            "code": "subscription_sharing_usage_limit_exceeded", "message": "limit"}}}])
        self.assertEqual((c.error.status, c.error.code), (429, "subscription_sharing_usage_limit_exceeded"))
        c, _ = collect([{"type": "response.failed", "response": {"error": {
            "code": "subscription_sharing_unsupported_capability", "message": "no", "param": "tools[1]"}}}])
        self.assertEqual((c.error.status, c.error.param), (400, "tools[1]"))
        self.assertIn("(param: tools[1])", c.error.message)
        c, _ = collect([{"type": "response.failed", "response": {"error": {
            "code": "subscription_sharing_user_unavailable"}}}])
        self.assertEqual(c.error.status, 503)
        c, _ = collect([{"type": "response.incomplete", "response": {
            "usage": {"input_tokens": 1, "output_tokens": 9}}}])
        self.assertEqual((c.finish_reason(), c.usage["total_tokens"]), ("length", 10))
        c, _ = collect([{"type": "response.incomplete", "response": {
            "incomplete_details": {"reason": "content_filter"}}}])
        self.assertEqual(c.finish_reason(), "content_filter")
        c, _ = collect([{"type": "error", "code": "server_error", "message": "x"}])
        self.assertEqual((c.error.status, c.error.code), (502, "server_error"))
        c, _ = collect([{"type": "error", "error": {"type": "invalid_request_error", "code": "model_not_found"}}])
        self.assertEqual((c.error.status, c.error.code), (400, "model_not_found"))
        c, _ = collect([{"type": "response.failed", "response": {}}])
        self.assertEqual((c.error.status, c.error.code), (502, "upstream_error"))
        self.assertIsNone(tr.failure({"type": "response.completed"}))

    def test_sse_parser(self):
        lines = [b"event: response.output_text.delta\n", b'data: {"type":"response.output_text.delta","delta":"x"}\r\n',
                 b"\n", b": keep-alive\n", b"data:\n", b"data: [DONE]\n", b"data: not-json\n", b"data: [1, 2]\n",
                 'data: {"type":"response.completed"}\n', b"data: \xff\xfe\n"]
        self.assertEqual(list(tr.sse_events(lines)), [{"type": "response.output_text.delta", "delta": "x"},
                                                      {"type": "response.completed"}])

    def test_http_errors(self):
        e = tr.upstream_error(403, json.dumps({"error": {"code": "subscription_sharing_user_not_eligible"}}).encode())
        self.assertEqual((e.status, e.code), (403, "subscription_sharing_user_not_eligible"))
        e = tr.upstream_error(400, json.dumps({"error": {
            "code": "subscription_sharing_usage_limit_exceeded"}}).encode())
        self.assertEqual(e.status, 429)                   # the documented status wins
        e = tr.upstream_error(404, json.dumps({"error": {"type": "invalid_request_error",
                                                         "code": "model_not_found", "message": "m" * 999}}).encode())
        self.assertEqual((e.status, e.code, len(e.message)), (404, "model_not_found", tr.MESSAGE_LIMIT))
        e = tr.upstream_error(503, b'{"detail": "direct routing unavailable"}')
        self.assertEqual((e.status, e.code, e.message), (503, "admission", "direct routing unavailable"))
        for raw in (b"<html>", b"[1]", b""):
            e = tr.upstream_error(500, raw)
            self.assertEqual((e.status, e.code), (500, "upstream_error"))

    def test_chunks(self):
        ch = tr.chunk("fast", "id", 1, {"content": "a"})
        self.assertEqual(ch["choices"][0]["delta"], {"content": "a"})
        self.assertIsNone(ch["choices"][0]["finish_reason"])
        u = tr.chunk("fast", "id", 1, usage={"prompt_tokens": 1})
        self.assertEqual((u["choices"], u["usage"]), ([], {"prompt_tokens": 1}))
        f = tr.chunk("fast", "id", 1, {}, "stop")
        self.assertEqual(f["choices"][0], {"index": 0, "delta": {}, "finish_reason": "stop"})


if __name__ == "__main__":
    unittest.main()
