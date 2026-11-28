"""Function tools for the route: short description overrides and optional embedding-based selection.

Short texts (alias option ``tool_texts``, a JSON file). Tool descriptions written by MCP servers for every client
can be long; per alias they are replaced before ranking and sending::

    {"<tool name>": {"description": "...", "params": {"<param>": "description"}, "omit": ["<optional param>"]},
     "web_search": {"description": "the text the hosted web search is ranked under"}}

Keys starting with "_" are comments. Tools without an entry keep their text; required parameters are never omitted.

Selection (alias option ``tool_select``, needs ``embedding``). The model gets only some of the caller's function
tools, ranked by cosine similarity between the newest user message and each tool's text:

- ``all``: every function tool; only useful with ``defer_web_search``;
- ``semantic``: the ``top_k`` closest tools, plus tools already called in this conversation;
- ``search`` (experimental): only a ``find_tools`` function that lists every tool name; its calls are answered here
  (``top_k`` by the model's query), the found tools are added and the round is repeated (at most
  ``SEARCH_ROUNDS``), so the caller sees only the last round, without streaming;
- ``hybrid`` (experimental): ``semantic`` plus ``find_tools`` for the rest.

With ``defer_web_search`` the alias's hosted web search is ranked like a function under a short description and
sent only when it is within the ``top_k`` (or found): offering it costs input tokens in every round even without a
search. ``exclude_with_web_search`` lists tools that are never offered next to web search: text from a web page
must not reach a tool that writes or acts in the same request (prompt-injection guard).
"""

from __future__ import annotations

import json
import math
import threading
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

from . import __version__
from .translate import NAMESPACE, text_of

SELECT_MODES = ("all", "semantic", "search", "hybrid")
SEARCH_TOOL = "find_tools"
SEARCH_ROUNDS = 2
SEARCH_DESC = ("Load the tools you need for this request. Only this function is available at first; it returns the "
               "best matching tools (name and description), which you can call right after. Search with a few words "
               "describing the task. Tools that exist: ")
HOSTED_DESC = {"web_search": "Search the web for current or public information: weather and forecasts, news, sports "
                             "results, opening hours, prices, facts about places, people and events."}
#: a user message with fewer words is ranked together with the turn before it ("Yes." after a question)
SHORT_FOLLOW_UP = 4
EMBED_BATCH = 8
CACHE_LIMIT = 4096


@dataclass(frozen=True)
class ToolSelect:
    mode: str = "all"
    top_k: int = 5
    defer_web_search: bool = False
    exclude_with_web_search: tuple[str, ...] = ()


# ------------------------------------------------------------------------------------------------ short texts

def load_tool_texts(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a JSON object")
    out = {}
    for name, e in raw.items():
        if name.startswith("_"):
            continue
        if not isinstance(e, dict) or not str(e.get("description") or "").strip():
            raise ValueError(f"{path}: {name} has no description")
        params, omit = e.get("params") or {}, e.get("omit") or []
        if not isinstance(params, dict) or not all(isinstance(v, str) for v in params.values()) \
                or not isinstance(omit, list):
            raise ValueError(f"{path}: {name}: params maps names to texts, omit is a list")
        out[name] = {"description": str(e["description"]), "params": params, "omit": [str(p) for p in omit]}
    return out


def apply_tool_texts(req: dict, texts: dict) -> list[str]:
    """The short texts into the function tools of a built request (in place; every parameter schema is copied
    before it changes). Returns the names of the tools without an entry."""
    missing = []
    for ns in req.get("tools") or []:
        if ns.get("type") != "namespace":
            continue
        for t in ns.get("tools") or []:
            e = texts.get(t.get("name"))
            if e is None:
                missing.append(str(t.get("name")))
                continue
            t["description"] = e["description"]
            params = json.loads(json.dumps(t.get("parameters") or {"type": "object", "properties": {}}))
            props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
            required = set(params.get("required") or [])
            for p in e["omit"]:
                if p not in required:
                    props.pop(p, None)
            for p, d in e["params"].items():
                if isinstance(props.get(p), dict):
                    props[p]["description"] = d
            t["parameters"] = params
    return missing


# ---------------------------------------------------------------------------------------------------- ranking

def tool_text(t: dict) -> str:
    return f"{t.get('name')}: {(t.get('description') or '')[:1000]}"


def selection_text(items) -> str:
    """The newest user message, with the previous user and assistant messages in front when it is short."""
    msgs = [(it.get("role"), text_of(it.get("content"))) for it in items or []
            if isinstance(it, dict) and it.get("role") in ("user", "assistant")]
    last = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i][0] == "user"), None)
    if last is None:
        return ""
    if len(msgs[last][1].split()) >= SHORT_FOLLOW_UP:
        return msgs[last][1]
    before = next((i for i in range(last - 1, -1, -1) if msgs[i][0] == "user"), None)
    return " ".join(t for _, t in msgs[last if before is None else before:last + 1] if t)


class Ranker:
    """Cosine ranking over an OpenAI-compatible ``/v1/embeddings`` endpoint; each tool text is embedded once."""

    def __init__(self, url: str, model: str, api_key: str | None = None, timeout: float = 10):
        self.url, self.model, self.timeout = url, model, timeout
        self._api_key = api_key
        self._cache: dict[str, tuple[list[float], float]] = {}
        self._lock = threading.Lock()

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        headers = {"Content-Type": "application/json", "User-Agent": f"litellm-openai-siwc/{__version__}"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        for i in range(0, len(texts), EMBED_BATCH):
            batch = texts[i:i + EMBED_BATCH]
            req = urllib.request.Request(self.url, data=json.dumps({"model": self.model, "input": batch}).encode(),
                                         headers=headers)
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.load(r)["data"]
            if len(data) != len(batch):
                raise ValueError("embedding endpoint returned a different number of vectors")
            out += [d["embedding"] for d in sorted(data, key=lambda d: d.get("index", 0))]
        return out

    @staticmethod
    def _norm(v: list[float]) -> float:
        return math.sqrt(sum(a * a for a in v))

    def rank(self, query: str, tools: list[dict], k: int) -> list[dict]:
        if not tools or not query.strip():
            return tools[:k]
        texts = [tool_text(t) for t in tools]
        with self._lock:
            known = {t: self._cache[t] for t in texts if t in self._cache}
        missing = [t for t in dict.fromkeys(texts) if t not in known]
        vecs = self.embed([*missing, query])        # one request for the new tool texts and the query
        q, qn = vecs[-1], self._norm(vecs[-1])
        fresh = {t: (v, self._norm(v)) for t, v in zip(missing, vecs[:-1], strict=True)}
        known.update(fresh)
        if fresh:
            with self._lock:
                if len(self._cache) + len(fresh) > CACHE_LIMIT:
                    self._cache.clear()
                self._cache.update(fresh)

        def cos(text: str) -> float:
            v, n = known[text]
            return sum(a * b for a, b in zip(q, v, strict=True)) / (n * qn) if n and qn else 0.0
        order = sorted(range(len(tools)), key=lambda i: cos(texts[i]), reverse=True)
        return [tools[i] for i in order[:k]]


# -------------------------------------------------------------------------------------------------- selection

def select_tools(req: dict, sel: ToolSelect, ranker, run: Callable[[dict], list[dict]] | None,
                 hosted_desc: dict | None = None) -> tuple[list[dict] | None, str]:
    """Narrow the function tools of a built request in place. ``run(req)`` sends one upstream round and returns its
    events (modes ``search``/``hybrid``); ``hosted_desc`` overrides ``HOSTED_DESC`` (from the short texts).
    Returns the events of the last round (``search``/``hybrid``) or None (send ``req`` as usual), and a log note."""
    ns = next((t for t in req.get("tools") or [] if t.get("type") == "namespace"), None)
    if not ns or not ns.get("tools"):
        return None, ""
    funcs, k = list(ns["tools"]), sel.top_k
    hosted: dict[str, dict] = {}
    desc = {**HOSTED_DESC, **(hosted_desc or {})}
    if sel.defer_web_search:
        hosted = {t["type"]: t for t in req["tools"] if t.get("type") in HOSTED_DESC}
        req["tools"] = [t for t in req["tools"] if t.get("type") not in hosted]
        funcs += [{"type": "hosted", "name": h, "description": desc[h]} for h in hosted]

    def apply(chosen: list[dict]) -> None:
        ns["tools"] = [t for t in chosen if t["type"] != "hosted"]
        req["tools"] = [t for t in req["tools"] if t.get("type") not in hosted] + [
            hosted[t["name"]] for t in chosen if t["type"] == "hosted"]
        if not ns["tools"]:
            req["tools"] = [t for t in req["tools"] if t is not ns]
        elif not any(t is ns for t in req["tools"]):
            req["tools"].insert(0, ns)
        has_web = any(t.get("type") in HOSTED_DESC for t in req["tools"])
        if has_web and sel.exclude_with_web_search:
            ns["tools"] = [t for t in ns["tools"] if t["name"] not in sel.exclude_with_web_search]
            if not ns["tools"]:
                req["tools"] = [t for t in req["tools"] if t is not ns]
        if not req["tools"]:
            req.pop("tools")
            req.pop("tool_choice", None)
            req.pop("parallel_tool_calls", None)

    def note_web() -> str:
        return "".join("," + t["type"] for t in req.get("tools") or [] if t.get("type") in HOSTED_DESC)

    def excluded() -> str:
        if not any(t.get("type") in HOSTED_DESC for t in req.get("tools") or []):
            return ""
        n = len([t for t in funcs if t["name"] in sel.exclude_with_web_search])
        return f" without={n}" if n else ""

    if sel.mode == "all":
        picked = {t["name"] for t in ranker.rank(selection_text(req.get("input")), funcs, k)
                  if t["type"] == "hosted"} if hosted else set()
        apply([t for t in funcs if t["type"] != "hosted" or t["name"] in picked])
        return None, " selected=all" + note_web() + excluded()
    called = {it.get("name") for it in req.get("input") or [] if it.get("type") == "function_call"}
    loaded = [t for t in funcs if t["name"] in called]
    rest = [t for t in funcs if t["name"] not in called]
    if sel.mode == "semantic":
        apply(loaded + ranker.rank(selection_text(req.get("input")), rest, k))
        return None, " selected=" + ",".join(t["name"] for t in ns["tools"]) + note_web() + excluded()
    if run is None:
        raise ValueError(f"tool_select mode {sel.mode} needs an upstream runner")
    if sel.mode == "hybrid":
        loaded = loaded + ranker.rank(selection_text(req.get("input")), rest, k)
    search_fn = {"type": "function", "name": SEARCH_TOOL,
                 "description": SEARCH_DESC + ", ".join(t["name"] for t in funcs) + ".",
                 "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}
    events: list[dict] = []
    rounds, used = 0, []
    for i in range(SEARCH_ROUNDS + 1):
        apply(([search_fn] if i < SEARCH_ROUNDS else []) + loaded)
        events, rounds = run(req), i + 1
        used += [((ev.get("response") or {}).get("usage") or {}).get("input_tokens") or 0
                 for ev in events if ev.get("type") in ("response.completed", "response.incomplete")]
        asks = [ev["item"] for ev in events if ev.get("type") == "response.output_item.done"
                and (ev.get("item") or {}).get("type") == "function_call" and ev["item"].get("name") == SEARCH_TOOL]
        if not asks:
            break
        for it in asks:
            try:
                q = str(json.loads(it.get("arguments") or "{}").get("query") or "")
            except (ValueError, AttributeError):
                q = ""
            found = ranker.rank(q, [t for t in funcs if t not in loaded], k)
            loaded = loaded + found
            req["input"] = req["input"] + [
                {"type": "function_call", "call_id": it.get("call_id"), "name": SEARCH_TOOL, "namespace": NAMESPACE,
                 "arguments": it.get("arguments") or "{}"},
                {"type": "function_call_output", "call_id": it.get("call_id"), "output": json.dumps(
                    [{"name": t["name"], "description": t.get("description", "")} for t in found],
                    ensure_ascii=False)}]
    return events, (f" search_rounds={rounds} round_tokens_in={'+'.join(map(str, used))} loaded="
                    + ",".join(t["name"] for t in loaded))
