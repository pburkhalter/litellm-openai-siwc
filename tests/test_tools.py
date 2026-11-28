"""Short tool texts, the embedding ranker and the tool selection modes."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from litellm_openai_siwc import tools as tl
from litellm_openai_siwc.tools import ToolSelect
from litellm_openai_siwc.translate import NAMESPACE, responses_to_route
from tests.helpers import TempDir, WordRanker


def fn(name, desc):
    return {"type": "function", "name": name, "description": desc, "parameters": {"type": "object", "properties": {}}}


TOOLS = [fn("home-get_state", "state of lights and devices"), fn("media-get_queue", "downloads queue"),
         fn("notes-search", "search the knowledge store"), fn("media-get_calendar", "episodes airing soon")]


def built(text, extra_input=(), tools=TOOLS, hosted=None):
    return responses_to_route({"input": [{"role": "user", "content": text}, *extra_input], "tools": tools},
                              "m", "low", hosted)


class Semantic(unittest.TestCase):
    def test_keeps_top_k_and_called_tools(self):
        call = {"type": "function_call", "call_id": "c1", "name": "notes-search", "arguments": "{}"}
        req = built("downloads queue now?", [call, {"type": "function_call_output", "call_id": "c1", "output": "-"}])
        rounds, note = tl.select_tools(req, ToolSelect(mode="semantic", top_k=1), WordRanker(), None)
        self.assertIsNone(rounds)
        self.assertEqual([t["name"] for t in req["tools"][0]["tools"]], ["notes-search", "media-get_queue"])
        self.assertIn("selected=notes-search,media-get_queue", note)

    def test_request_without_functions_is_left_alone(self):
        req = responses_to_route({"input": "x"}, "m")
        self.assertEqual(tl.select_tools(req, ToolSelect(mode="semantic"), WordRanker(), None), (None, ""))


class Search(unittest.TestCase):
    def test_runs_rounds_until_a_real_call(self):
        ranker, sent = WordRanker(), []
        search = {"type": "response.output_item.done", "item": {
            "type": "function_call", "call_id": "s1", "name": tl.SEARCH_TOOL,
            "arguments": '{"query": "downloads queue"}'}}
        real = {"type": "response.output_item.done", "item": {
            "type": "function_call", "call_id": "c2", "name": "media-get_queue", "arguments": "{}"}}
        answers = [[search], [real]]

        def run(req):
            sent.append(json.loads(json.dumps(req)))
            return answers[len(sent) - 1]
        req = built("Is anything downloading?")
        rounds, note = tl.select_tools(req, ToolSelect(mode="search", top_k=1), ranker, run)
        self.assertEqual(rounds, [real])
        first, second = sent
        self.assertEqual([t["name"] for t in first["tools"][0]["tools"]], [tl.SEARCH_TOOL])
        self.assertIn("media-get_calendar", first["tools"][0]["tools"][0]["description"])  # every name listed
        self.assertEqual([t["name"] for t in second["tools"][0]["tools"]], [tl.SEARCH_TOOL, "media-get_queue"])
        self.assertEqual([i.get("type") for i in second["input"][-2:]], ["function_call", "function_call_output"])
        self.assertEqual(json.loads(second["input"][-1]["output"])[0]["name"], "media-get_queue")
        self.assertEqual(ranker.queries, ["downloads queue"])
        self.assertIn("search_rounds=2", note)

    def test_stops_offering_itself_after_the_last_round(self):
        search = [{"type": "response.output_item.done", "item": {
            "type": "function_call", "call_id": "s", "name": tl.SEARCH_TOOL, "arguments": "not json"}}]
        sent = []

        def run(req):
            sent.append([t["name"] for t in (req["tools"][0]["tools"] if req.get("tools") else [])])
            return search
        tl.select_tools(built("x"), ToolSelect(mode="search", top_k=1), WordRanker(), run)
        self.assertEqual(len(sent), tl.SEARCH_ROUNDS + 1)
        self.assertNotIn(tl.SEARCH_TOOL, sent[-1])

    def test_needs_a_runner(self):
        with self.assertRaises(ValueError):
            tl.select_tools(built("x"), ToolSelect(mode="search"), WordRanker(), None)

    def test_hybrid_preselects_and_offers_search(self):
        sent = []

        def run(req):
            sent.append([t["name"] for t in req["tools"][0]["tools"]])
            return [{"type": "response.output_text.delta", "delta": "Nothing."}]
        rounds, note = tl.select_tools(built("downloads queue?"), ToolSelect(mode="hybrid", top_k=1), WordRanker(), run)
        self.assertEqual(rounds, [{"type": "response.output_text.delta", "delta": "Nothing."}])
        self.assertEqual(sent, [[tl.SEARCH_TOOL, "media-get_queue"]])
        self.assertIn("search_rounds=1", note)


class DeferWebSearch(unittest.TestCase):
    def built(self, text, tools=TOOLS):
        return built(text, tools=tools, hosted=[{"type": "web_search"}])

    def test_semantic_sends_web_search_only_when_picked(self):
        sel = ToolSelect(mode="semantic", top_k=1, defer_web_search=True)
        req = self.built("weather forecasts tomorrow")
        tl.select_tools(req, sel, WordRanker(), None)
        self.assertEqual([t["type"] for t in req["tools"]], ["web_search"])
        req = self.built("downloads queue")
        tl.select_tools(req, sel, WordRanker(), None)
        self.assertEqual([t["type"] for t in req["tools"]], ["namespace"])
        self.assertEqual([t["name"] for t in req["tools"][0]["tools"]], ["media-get_queue"])

    def test_search_finds_web_search(self):
        sent = []
        answers = [[{"type": "response.output_item.done", "item": {"type": "function_call", "call_id": "s",
                                                                   "name": tl.SEARCH_TOOL,
                                                                   "arguments": '{"query": "weather forecasts"}'}}],
                   [{"type": "response.output_text.delta", "delta": "Cold."}]]

        def run(req):
            sent.append([t.get("name", t["type"]) for t in req["tools"]])
            return answers[len(sent) - 1]
        tl.select_tools(self.built("Weather tomorrow?"), ToolSelect(mode="search", top_k=1, defer_web_search=True),
                        WordRanker(), run)
        self.assertEqual(sent, [[NAMESPACE], [NAMESPACE, "web_search"]])

    def test_all_sends_every_function_and_web_search_only_in_the_top_k(self):
        sel = ToolSelect(mode="all", top_k=1, defer_web_search=True)
        req = self.built("weather forecasts tomorrow")
        rounds, note = tl.select_tools(req, sel, WordRanker(), None)
        self.assertIsNone(rounds)
        self.assertEqual([t.get("name", t["type"]) for t in req["tools"]], [NAMESPACE, "web_search"])
        self.assertEqual(len(req["tools"][0]["tools"]), len(TOOLS))
        self.assertEqual(note, " selected=all,web_search")
        req = self.built("downloads queue")
        tl.select_tools(req, sel, WordRanker(), None)
        self.assertEqual([t.get("name", t["type"]) for t in req["tools"]], [NAMESPACE])
        self.assertEqual(len(req["tools"][0]["tools"]), len(TOOLS))

    def test_no_acting_tools_next_to_web_search(self):
        tools = TOOLS + [fn("home-switch", "switch devices with a sentence")]
        sel = ToolSelect(mode="all", top_k=1, defer_web_search=True, exclude_with_web_search=("home-switch", "absent"))
        req = self.built("weather forecasts tomorrow", tools)
        _, note = tl.select_tools(req, sel, WordRanker(), None)
        names = [t["name"] for t in req["tools"][0]["tools"]]
        self.assertNotIn("home-switch", names)
        self.assertEqual((len(names), note), (len(TOOLS), " selected=all,web_search without=1"))
        req = self.built("downloads queue", tools)       # no web search: every tool, the switch too
        _, note = tl.select_tools(req, sel, WordRanker(), None)
        self.assertIn("home-switch", [t["name"] for t in req["tools"][0]["tools"]])
        self.assertEqual(note, " selected=all")

    def test_exclusion_also_when_web_search_is_always_offered(self):
        tools = [fn("home-switch", "switch devices")]
        sel = ToolSelect(mode="all", exclude_with_web_search=("home-switch",))
        req = self.built("anything", tools)
        tl.select_tools(req, sel, WordRanker(), None)
        self.assertEqual([t["type"] for t in req["tools"]], ["web_search"])   # namespace emptied and removed

    def test_only_excluded_tools_and_no_web_search_left(self):
        req = built("x", tools=[fn("a", "a")])
        sel = ToolSelect(mode="semantic", top_k=0)
        req["tool_choice"] = "auto"
        tl.select_tools(req, sel, WordRanker(), None)
        self.assertNotIn("tools", req)
        self.assertNotIn("tool_choice", req)

    def test_short_follow_up_ranked_with_the_turn_before(self):
        sel = ToolSelect(mode="all", top_k=1, defer_web_search=True)
        req = responses_to_route({"input": [
            {"role": "user", "content": "rain later today"},
            {"role": "assistant", "content": "Do you mean the weather forecasts for here?"},
            {"role": "user", "content": "Yes."}], "tools": TOOLS}, "m", "low", [{"type": "web_search"}])
        ranker = WordRanker()
        _, note = tl.select_tools(req, sel, ranker, None)
        self.assertEqual(note, " selected=all,web_search")
        self.assertEqual(ranker.queries, ["rain later today Do you mean the weather forecasts for here? Yes."])
        self.assertEqual(tl.selection_text([{"role": "user", "content": "a b"},
                                            {"role": "user", "content": "the downloads queue now"}]),
                         "the downloads queue now")
        self.assertEqual(tl.selection_text([{"role": "assistant", "content": "x"}]), "")
        self.assertEqual(tl.selection_text([{"role": "user", "content": "ok"}]), "ok")

    def test_hosted_text_from_the_tool_texts(self):
        req = self.built("Wetter morgen")
        tl.select_tools(req, ToolSelect(mode="all", top_k=1, defer_web_search=True), WordRanker(), None,
                        {"web_search": "Wetter und Vorhersagen"})
        self.assertIn("web_search", [t["type"] for t in req["tools"]])


class ToolTexts(unittest.TestCase):
    SCHEMA = {"type": "object", "properties": {"query": {"type": "string", "description": "long text"},
                                               "page": {"type": "integer"}, "project": {"type": "string"}},
              "required": ["project"]}
    TEXTS = {"notes-search": {"description": "Search the notes.", "params": {"query": "search words", "absent": "x"},
                              "omit": ["page", "project"]}}

    def built(self):
        body = {"input": "x", "tools": [{"type": "function", "name": "notes-search", "description": "long",
                                         "parameters": self.SCHEMA},
                                        {"type": "function", "name": "home-get_state", "description": "state"}]}
        return body, responses_to_route(body, "m")

    def test_texts_replaced_optional_params_left_out(self):
        body, req = self.built()
        missing = tl.apply_tool_texts(req, self.TEXTS)
        search, state = req["tools"][0]["tools"]
        self.assertEqual(missing, ["home-get_state"])
        self.assertEqual(search["description"], "Search the notes.")
        self.assertEqual(search["parameters"]["properties"]["query"]["description"], "search words")
        self.assertEqual(sorted(search["parameters"]["properties"]), ["project", "query"])  # required stays
        self.assertEqual(state["description"], "state")
        self.assertIn("page", body["tools"][0]["parameters"]["properties"])  # the caller's schema is untouched
        self.assertEqual(body["tools"][0]["parameters"]["properties"]["query"]["description"], "long text")

    def test_file_loading_and_errors(self):
        d = TempDir()
        self.addCleanup(d.cleanup)
        good = d.write_json("good.json", {"_about": "comment", **self.TEXTS, "web_search": {"description": "Web"}})
        texts = tl.load_tool_texts(good)
        self.assertEqual(sorted(texts), ["notes-search", "web_search"])
        self.assertEqual(texts["web_search"], {"description": "Web", "params": {}, "omit": []})
        for bad in ({"a": {"params": {"x": "y"}}}, {"a": {"description": " "}}, {"a": "text"},
                    {"a": {"description": "d", "params": {"x": 1}}}, {"a": {"description": "d", "omit": "x"}}, [1]):
            with self.assertRaises(ValueError, msg=bad):
                tl.load_tool_texts(d.write_json("bad.json", bad))

    def test_example_file_loads(self):
        import os
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples",
                            "tool_texts.json")
        self.assertIn("web_search", tl.load_tool_texts(path))


class EmbeddingServer:
    """A fake /v1/embeddings: a vector per text from word hashes."""

    VOCAB = ["weather", "forecast", "downloads", "queue", "lights", "state", "search", "notes"]

    def __init__(self, fail=False):
        test = self
        self.calls: list[dict] = []
        self.fail = fail

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                test.calls.append({"body": body, "auth": self.headers.get("Authorization")})
                if test.fail:
                    self.send_response(500)
                    self.end_headers()
                    return
                data = [{"index": i, "embedding": [float(w in t.lower()) for w in test.VOCAB]}
                        for i, t in enumerate(body["input"])][::-1]   # out of order on purpose
                out = json.dumps({"data": data}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, args=(0.05,), daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}/v1/embeddings"

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class RankerOverHTTP(unittest.TestCase):
    def test_ranks_by_cosine_and_embeds_each_tool_once(self):
        emb = EmbeddingServer()
        self.addCleanup(emb.close)
        tools = [fn(f"t{i}", d) for i, d in enumerate(["the downloads queue", "state of the lights", "weather forecast",
                                                        "search notes", "x", "y", "z", "w", "v"])]
        r = tl.Ranker(emb.url, "m", api_key="emb-key")
        self.assertEqual([t["name"] for t in r.rank("weather forecast tomorrow", tools, 1)], ["t2"])
        self.assertEqual(len(emb.calls), 2)                      # 9 tool texts + the query in batches of 8
        self.assertEqual(emb.calls[0]["auth"], "Bearer emb-key")
        self.assertEqual([t["name"] for t in r.rank("downloads queue", tools, 2)][0], "t0")
        self.assertEqual(emb.calls[-1]["body"]["input"], ["downloads queue"])   # tools cached, only the query
        self.assertEqual(r.rank("", tools, 2), tools[:2])
        self.assertEqual(r.rank("x", [], 2), [])

    def test_errors_surface(self):
        emb = EmbeddingServer(fail=True)
        self.addCleanup(emb.close)
        with self.assertRaises(OSError):
            tl.Ranker(emb.url, "m").rank("q", [fn("a", "b")], 1)


if __name__ == "__main__":
    unittest.main()
