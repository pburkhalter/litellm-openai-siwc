"""The LiteLLM custom provider without LiteLLM: stand-in base classes, the fake route on 127.0.0.1."""

from __future__ import annotations

import asyncio
import logging
import os
import time
import unittest
from unittest import mock

from litellm_openai_siwc import PROVIDER, credentials
from litellm_openai_siwc import provider as pv
from litellm_openai_siwc.config import Alias, Config
from litellm_openai_siwc.service import Service
from litellm_openai_siwc.tools import ToolSelect, load_tool_texts
from litellm_openai_siwc.translate import NAMESPACE
from tests.helpers import FakeCreds, FakeUpstream, TempDir, WordRanker


def chat_tool(name, desc, props=None):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props or {"area": {"type": "string", "description": "long"}}}}}


TOOLS = [chat_tool("home-get_state", "state of lights and devices"), chat_tool("media-get_queue", "downloads queue")]
COMPLETED = {"type": "response.completed", "response": {"id": "resp_1", "status": "completed", "output": [],
                                                        "usage": {"input_tokens": 90, "output_tokens": 7}}}


class Obj:
    """Stands in for LiteLLM's pydantic message parts."""

    def __init__(self, **kw):
        self.kw = kw

    def model_dump(self, exclude_none=False):
        return {k: v for k, v in self.kw.items() if not (exclude_none and v is None)}


def collect(agen):
    async def run():
        return [c async for c in agen]
    return asyncio.run(run())


class Lines(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


class ChatBody(unittest.TestCase):
    def test_messages_become_plain_and_only_route_fields_stay(self):
        call = Obj(id="call_1", type="function", function=Obj(name="home-get_state", arguments='{"area":"office"}'),
                   index=None)
        body = pv.chat_body(
            [{"role": "system", "content": "Be brief."},
             {"role": "user", "content": [{"type": "input_text", "text": "Lights?"}]},
             Obj(role="assistant", content=None, tool_calls=[call]),
             {"role": "tool", "tool_call_id": "call_1", "content": "off"}],
            {"tools": TOOLS, "tool_choice": "auto", "max_tokens": 160, "temperature": 0.7, "stream_options":
             {"include_usage": True}, "reasoning_effort": {"effort": "low", "summary": None},
             "response_format": {"type": "json_object"}})
        self.assertEqual(sorted(body), ["messages", "reasoning_effort", "response_format", "tool_choice", "tools"])
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertEqual(body["messages"][1]["content"], [{"type": "text", "text": "Lights?"}])
        self.assertEqual(body["messages"][2], {"role": "assistant", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "home-get_state",
                                                              "arguments": '{"area":"office"}'}}]})
        self.assertEqual(pv.chat_body([], {"reasoning_effort": {"summary": "auto"}}), {"messages": []})
        self.assertEqual(pv.chat_body(None, None), {"messages": []})

    def test_alias_and_name(self):
        self.assertEqual((pv.alias_of(f"{PROVIDER}/assistant"), pv.alias_of("assistant")), ("assistant", "assistant"))
        self.assertNotIn(PROVIDER, ("openai", "chatgpt", "azure", "custom"))   # a built-in name would win
        self.assertIsInstance(pv.handler, pv.OpenAISIWC)

    def test_timeout_kwarg(self):
        self.assertEqual(pv._timeout({"timeout": 30}), 30.0)
        for v in (None, 0, True, "30", object()):
            self.assertIsNone(pv._timeout({"timeout": v}))


class ProviderCase(unittest.TestCase):
    def setUp(self):
        self.up = FakeUpstream()
        self.addCleanup(self.up.close)
        self.up.events = [{"type": "response.created", "response": {"id": "resp_1"}},
                          {"type": "response.output_item.done", "item": {"type": "web_search_call", "id": "ws_1"}},
                          {"type": "response.output_text.delta", "delta": "Cloudy "},
                          {"type": "response.output_text.delta", "delta": "tomorrow."}, COMPLETED]
        self.d = TempDir()
        self.addCleanup(self.d.cleanup)
        texts = load_tool_texts(self.d.write_json("texts.json", {
            "home-get_state": {"description": "Read the state.", "params": {"area": "room"}},
            "web_search": {"description": "weather and forecasts on the web"}}))
        self.cfg = Config(credentials="/nonexistent", api_base=self.up.base + "/v1", timeout_s=10, aliases={
            "assistant": Alias("assistant", "gpt-x", "low", {"type": "web_search"}, texts,
                               ToolSelect(mode="all", top_k=1, defer_web_search=True)),
            "unset": Alias("unset", None)})
        self.log = Lines()
        logger = logging.getLogger("litellm_openai_siwc")
        logger.addHandler(self.log)
        old_level = logger.level
        logger.setLevel(logging.INFO)
        self.addCleanup(logger.setLevel, old_level)
        self.addCleanup(logger.removeHandler, self.log)

    def provider(self, creds=None):
        return pv.OpenAISIWC(Service(self.cfg, creds=creds or FakeCreds(), ranker=WordRanker()))

    def stream(self, p, question="weather and forecasts tomorrow?", messages=None, **kw):
        msgs = messages or [{"role": "system", "content": "Be brief."}, {"role": "user", "content": question}]
        return collect(p.astreaming("assistant", msgs, optional_params={
            "tools": TOOLS, "tool_choice": "auto", "max_tokens": 160, "temperature": 0.7,
            "stream_options": {"include_usage": True}}, **kw))


class Streaming(ProviderCase):
    def test_text_streams_and_the_request_follows_the_route(self):
        chunks = self.stream(self.provider())
        self.assertEqual([c["text"] for c in chunks], ["Cloudy ", "tomorrow.", ""])
        self.assertTrue(all(set(c) >= {"text", "tool_use", "is_finished", "finish_reason", "usage"} for c in chunks))
        self.assertEqual([c["is_finished"] for c in chunks], [False, False, True])
        self.assertEqual(chunks[-1]["finish_reason"], "stop")
        self.assertEqual(chunks[-1]["usage"], {"prompt_tokens": 90, "completion_tokens": 7, "total_tokens": 97})
        sent = self.up.responses_bodies()[0]
        self.assertEqual((sent["model"], sent["store"], sent["stream"], sent["instructions"], sent["reasoning"]),
                         ("gpt-x", False, True, "Be brief.", {"effort": "low"}))
        for k in ("max_tokens", "max_output_tokens", "temperature", "stream_options", "messages"):
            self.assertNotIn(k, sent)
        ns = sent["tools"][0]
        self.assertEqual((ns["type"], [t["name"] for t in ns["tools"]]), ("namespace", ["home-get_state",
                                                                                         "media-get_queue"]))
        self.assertEqual(ns["tools"][0]["description"], "Read the state.")       # short text of tool_texts
        self.assertEqual(sent["tools"][1], {"type": "web_search"})               # picked for a weather question
        ok = [m for m in self.log.lines if m.startswith("ok ")][-1]
        self.assertIn("searches=1", ok)
        self.assertIn("texts=short selected=all,web_search", ok)

    def test_web_search_only_when_picked(self):
        self.stream(self.provider(), question="downloads queue now")
        self.assertEqual([t["type"] for t in self.up.responses_bodies()[0]["tools"]], ["namespace"])

    def test_function_calls_come_whole_with_their_index(self):
        self.up.events = [
            {"type": "response.output_item.added", "item": {"type": "function_call", "id": "fc_1", "call_id": "c1",
                                                            "name": "home-get_state", "arguments": ""}},
            {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": '{"area":'},
            {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": '"office"}'},
            {"type": "response.output_item.done", "item": {"type": "function_call", "id": "fc_1", "call_id": "c1",
                                                           "name": "home-get_state", "arguments": '{"area":"office"}'}},
            {"type": "response.output_item.added", "item": {"type": "function_call", "id": "fc_3", "call_id": "c3",
                                                            "name": "media-get_queue", "arguments": ""}},
            {"type": "response.function_call_arguments.delta", "item_id": "fc_3", "delta": '{"x":1}'},
            {"type": "response.output_item.done", "item": {"type": "function_call", "id": "fc_3", "call_id": "c3",
                                                           "name": "media-get_queue"}},
            {"type": "response.output_item.done", "item": {"type": "function_call", "id": "fc_2", "call_id": "c2",
                                                           "name": "media-get_queue", "arguments": ""}},
            COMPLETED]
        chunks = self.stream(self.provider())
        tools = [c["tool_use"] for c in chunks if c["tool_use"]]
        self.assertEqual(tools, [
            {"id": "c1", "type": "function", "index": 0, "function": {"name": "home-get_state",
                                                                      "arguments": '{"area":"office"}'}},
            {"id": "c3", "type": "function", "index": 1, "function": {"name": "media-get_queue",
                                                                      "arguments": '{"x":1}'}},
            {"id": "c2", "type": "function", "index": 2, "function": {"name": "media-get_queue", "arguments": "{}"}}])
        self.assertEqual(chunks[-1]["finish_reason"], "tool_calls")

    def test_second_round_of_the_tool_loop(self):
        """What LiteLLM's MCP loop sends after a tool ran: the history with the call and its result."""
        call = Obj(id="c1", type="function", function=Obj(name="home-get_state", arguments='{"area":"office"}'))
        self.stream(self.provider(), messages=[
            {"role": "system", "content": "Be brief."}, {"role": "user", "content": "Is the office light on?"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": '{"state": "off"}'}])
        inp = self.up.responses_bodies()[0]["input"]
        self.assertEqual([i.get("type", i.get("role")) for i in inp], ["user", "function_call", "function_call_output"])
        self.assertEqual((inp[1]["call_id"], inp[1]["namespace"], inp[2]["call_id"]), ("c1", NAMESPACE, "c1"))

    def test_errors_carry_the_route_status(self):
        cases = [
            ({"events": [{"type": "response.failed", "response": {"error": {
                "code": "subscription_sharing_usage_limit_exceeded", "message": "limit"}}}]}, 429,
             "subscription_sharing_usage_limit_exceeded"),
            ({"events": [{"type": "response.output_text.delta", "delta": "Hal"}]}, 502, "stream_ended"),
            ({"status": 403, "error_body": b'{"error": {"code": "subscription_sharing_user_not_eligible"}}'}, 403,
             "subscription_sharing_user_not_eligible"),
            ({"events": [b"data: {broken\n\n", COMPLETED]}, None, None),
        ]
        for setup, status, code in cases:
            self.up.status, self.up.error_body = 200, b""
            for k, v in setup.items():
                setattr(self.up, k, v)
            with self.subTest(code=code):
                if status is None:
                    self.assertEqual(self.stream(self.provider())[-1]["finish_reason"], "stop")   # junk line skipped
                    continue
                with self.assertRaises(pv.CustomLLMError) as e:
                    self.stream(self.provider())
                self.assertEqual(e.exception.status_code, status)
                self.assertIn(code, e.exception.message)

    def test_login_and_model_errors_are_503(self):
        with self.assertRaises(pv.CustomLLMError) as e:
            self.stream(self.provider(FakeCreds(fail="no credential file")))
        self.assertEqual(e.exception.status_code, 503)
        self.assertIn("login_needed", e.exception.message)
        with self.assertRaises(pv.CustomLLMError) as e:
            collect(self.provider().astreaming("unset", [{"role": "user", "content": "x"}], optional_params={}))
        self.assertEqual((e.exception.status_code, self.up.responses_bodies()), (503, []))

    def test_event_loop_keeps_running_while_the_route_thinks(self):
        self.up.delay = 0.4
        p = self.provider()
        ticks = []

        async def run():
            async def tick():
                while True:
                    ticks.append(time.time())
                    await asyncio.sleep(0.02)
            t = asyncio.create_task(tick())
            chunks = [c async for c in p.astreaming("assistant", [{"role": "user", "content": "x"}],
                                                    optional_params={})]
            t.cancel()
            return chunks
        chunks = asyncio.run(run())
        self.assertEqual("".join(c["text"] for c in chunks), "Cloudy tomorrow.")
        self.assertGreater(len(ticks), 10)  # the upstream wait did not block the loop

    def test_caller_leaving_stops_the_request(self):
        self.up.pause = 1.0
        self.up.events = [{"type": "response.output_text.delta", "delta": "First "}] + self.up.events[2:]
        p = self.provider()

        async def run():
            agen = p.astreaming("assistant", [{"role": "user", "content": "x"}], optional_params={})
            first = await agen.__anext__()
            t = time.time()
            await agen.aclose()
            return first, time.time() - t
        first, took = asyncio.run(run())
        self.assertEqual(first["text"], "First ")
        self.assertLess(took, 0.5)          # the caller does not wait for the route
        deadline = time.time() + 5          # the thread stops at the next event and closes the connection
        while time.time() < deadline and not any(m.startswith("cancelled") for m in self.log.lines):
            time.sleep(0.05)
        self.assertTrue(any(m.startswith("cancelled model=gpt-x alias=assistant") for m in self.log.lines),
                        self.log.lines)
        self.assertFalse(any(m.startswith("ok ") for m in self.log.lines))

    def test_sync_streaming_closed_early(self):
        gen = self.provider().streaming("assistant", [{"role": "user", "content": "x"}], optional_params={})
        self.assertEqual(next(gen)["text"], "Cloudy ")
        gen.close()
        self.assertTrue(any(m.startswith("cancelled") for m in self.log.lines))

    def test_timeout_reaches_the_socket(self):
        self.up.delay = 1.0
        with self.assertRaises(pv.CustomLLMError) as e:
            collect(self.provider().astreaming("assistant", [{"role": "user", "content": "x"}], optional_params={},
                                               timeout=0.2))
        self.assertEqual(e.exception.status_code, 504)


class Completion(ProviderCase):
    def setUp(self):
        super().setUp()
        self.up.events = [{"type": "response.output_text.delta", "delta": "Yes."},
                          {"type": "response.output_item.done", "item": {"type": "function_call", "call_id": "c1",
                                                                         "name": "home-get_state", "arguments": "{}"}},
                          COMPLETED]

    def test_acompletion_and_sync_paths(self):
        with mock.patch.object(pv, "model_response", lambda d: d):   # ModelResponse(**d) only with LiteLLM
            d = asyncio.run(self.provider().acompletion(f"{PROVIDER}/assistant", [{"role": "user", "content": "x"}],
                                                        optional_params={}))
            self.assertEqual(d["model"], "assistant")
            self.assertEqual(d["choices"][0]["message"], {"role": "assistant", "content": "Yes.", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "home-get_state", "arguments": "{}"}}]})
            self.assertEqual(d["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(d["usage"]["total_tokens"], 97)
            d = self.provider().completion("assistant", [{"role": "user", "content": "x"}], optional_params={})
            self.assertEqual(d["choices"][0]["message"]["content"], "Yes.")
        sync = list(self.provider().streaming("assistant", [{"role": "user", "content": "x"}], optional_params={}))
        self.assertEqual(sync[0]["text"], "Yes.")

    def test_acompletion_cancelled_stops_the_thread(self):
        self.up.pause = 1.0
        self.up.events = [{"type": "response.output_text.delta", "delta": "a"}] + self.up.events
        p = self.provider()

        async def run():
            task = asyncio.create_task(p.acompletion("assistant", [{"role": "user", "content": "x"}],
                                                     optional_params={}))
            await asyncio.sleep(0.3)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        asyncio.run(run())
        deadline = time.time() + 5
        while time.time() < deadline and not any(m.startswith("cancelled") for m in self.log.lines):
            time.sleep(0.05)
        self.assertTrue(any(m.startswith("cancelled") for m in self.log.lines), self.log.lines)


class FromEnvironment(ProviderCase):
    def env(self, **values):
        patcher = mock.patch.dict(os.environ, values)
        patcher.start()
        self.addCleanup(patcher.stop)
        for k in ("OPENAI_SIWC_CONFIG", "OPENAI_SIWC_CREDENTIALS", "OPENAI_SIWC_REFRESH"):
            if k not in values:
                os.environ.pop(k, None)
        self.addCleanup(credentials.stop_refreshers)

    def test_config_file_and_environment(self):
        path = self.d.write_json("openai-siwc.json", {
            "credentials": "missing.json", "api_base": self.up.base + "/v1",
            "models": {"assistant": {"model": "gpt-x", "reasoning_effort": "low", "tool_texts": "texts.json"}}})
        self.env(OPENAI_SIWC_CONFIG=path, OPENAI_SIWC_REFRESH="0")
        p = pv.OpenAISIWC()
        svc = p.service()
        self.assertEqual(svc.cfg.alias("assistant").model, "gpt-x")
        self.assertFalse(svc.creds.can_refresh)
        self.assertIn("home-get_state", svc.cfg.aliases["assistant"].tool_texts)   # relative to the config file
        self.assertTrue(any("refresh off" in m for m in self.log.lines))
        with self.assertRaises(pv.CustomLLMError) as e:  # no credential file: 503, nothing sent
            collect(p.astreaming("assistant", [{"role": "user", "content": "x"}]))
        self.assertEqual((e.exception.status_code, self.up.responses_bodies()), (503, []))

    def test_autostart_starts_the_refresher_at_import_time(self):
        path = self.d.write_json("c.json", {"credentials": "creds.json"})
        self.env(OPENAI_SIWC_CONFIG=path)
        p = pv.OpenAISIWC(autostart=True)
        self.assertIsNotNone(p._service)
        self.assertIn(os.path.realpath(self.d.join("creds.json")), credentials._refreshers)

    def test_no_autostart_without_environment(self):
        self.env()
        self.assertIsNone(pv.OpenAISIWC(autostart=True)._service)

    def test_configuration_errors(self):
        path = self.d.write_json("bad.json", {"modles": {}})
        self.env(OPENAI_SIWC_CONFIG=path)
        p = pv.OpenAISIWC(autostart=True)              # logged, LiteLLM still starts
        self.assertIsNone(p._service)
        with self.assertRaises(pv.CustomLLMError) as e:
            collect(p.astreaming("assistant", [{"role": "user", "content": "x"}]))
        self.assertEqual(e.exception.status_code, 500)
        self.assertIn("unknown keys modles", e.exception.message)


if __name__ == "__main__":
    unittest.main()
