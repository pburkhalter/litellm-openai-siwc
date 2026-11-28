"""Translation between OpenAI-style requests and the ChatGPT-plan route (Responses API at api.openai.com).

Rules of the route ("Models and inference" and "Preview limitations" of the Sign in with ChatGPT docs):

- every request with ``store: false`` and ``stream: true``; ``input`` carries the whole history (no
  ``previous_response_id``);
- system messages become ``instructions`` (explicit system message items are rejected);
- function tools only inside a namespace (or ``additional_tools`` items): the caller's function tools go into one
  namespace, ``caller_tools``; assistant tool calls go back as ``function_call`` items of that namespace;
- rejected parameters are left out: ``max_output_tokens``/``max_tokens``, ``temperature``, ``top_p``, ``metadata``,
  ``user``, ``truncation``, ``prompt``, ``background``, ``conversation`` and the like (an allowlist keeps only what
  the route takes);
- OpenAI's hosted web search may be added per alias; image generation, file search, code interpreter, hosted MCP
  and ``tool_search`` are not supported by the route and are dropped from callers' tool lists.

The stream comes back as Responses events. ``Collector`` turns them into chat-completion deltas and the final
message; ``response.failed`` and ``error`` events become ``UpstreamError`` with an HTTP status.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator

NAMESPACE = "caller_tools"
NAMESPACE_DESCRIPTION = "Functions provided by the caller."

#: structured error codes of the route -> HTTP status ("Errors and recovery", "Structured Responses errors")
STATUS_BY_CODE = {
    "subscription_sharing_usage_limit_exceeded": 429,
    "subscription_sharing_usage_unavailable": 503,
    "subscription_sharing_user_unavailable": 503,
    "subscription_sharing_unsupported_capability": 400,
    "subscription_sharing_route_not_supported": 403,
    "subscription_sharing_user_not_eligible": 403,
    "subscription_sharing_invalid_user": 401,
    "chatpass_v2_scope_not_authorized": 403,
    "chatpass_v2_invalid_authorization_context": 403,
}
MESSAGE_LIMIT = 300

#: fields of a caller's Responses body the route takes; everything else is dropped
RESPONSES_FIELDS = ("instructions", "tool_choice", "parallel_tool_calls", "reasoning", "text")
HOSTED_TYPES = ("web_search", "web_search_preview")
#: input items left out: an unstored response cannot be referenced, MCP items belong to the caller's own loop
INPUT_SKIP = ("reasoning", "web_search_call", "mcp_list_tools", "mcp_call", "mcp_approval_request",
              "mcp_approval_response", "item_reference")


class UpstreamError(Exception):
    """An error for the caller: HTTP ``status``, a machine ``code`` and a short ``message`` (no secrets)."""

    def __init__(self, status: int, code: str, message: str = "", param: str | None = None):
        self.status, self.code, self.param = status, code, param
        self.message = message + (f" (param: {param})" if param else "")
        super().__init__(f"{status} {code} {self.message}".strip())


def error_from(err: dict, http_status: int | None = None) -> UpstreamError:
    """An ``error`` object of the route (in ``response.failed``, an ``error`` event or an HTTP body). The status is
    the documented one for the route's codes, else the HTTP status, else 400 for an invalid request and 502."""
    code = str(err.get("code") or err.get("type") or "upstream_error")
    if code in STATUS_BY_CODE:
        status = STATUS_BY_CODE[code]
    elif http_status:
        status = http_status
    else:
        status = 400 if err.get("type") == "invalid_request_error" else 502
    param = err.get("param")
    return UpstreamError(status, code, str(err.get("message") or "")[:MESSAGE_LIMIT],
                         str(param) if param else None)


def upstream_error(status: int, body: bytes) -> UpstreamError:
    """The error of an HTTP answer before the stream opened (``{"error": {...}}`` or ``{"detail": "..."}``)."""
    try:
        js = json.loads(body or b"{}")
    except ValueError:
        js = {}
    if not isinstance(js, dict):
        js = {}
    err = js.get("error")
    if isinstance(err, dict):
        return error_from(err, status)
    detail = js.get("detail")
    # direct admission failures answer {"detail": "..."}; the text is diagnostic only
    return UpstreamError(status, "admission" if detail else "upstream_error", str(detail or "")[:MESSAGE_LIMIT])


# ----------------------------------------------------------------------------------------- chat -> Responses

def text_of(content) -> str:
    """The text of a message content (a string or a list of text parts)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(p.get("text") or "") for p in content if isinstance(p, dict)
                       and p.get("type") in ("text", "input_text", "output_text"))
    return str(content)


def _user_content(content):
    if not isinstance(content, list):
        return text_of(content)
    parts = []
    for p in content:
        if not isinstance(p, dict):
            continue
        kind = p.get("type")
        if kind in ("text", "input_text"):
            parts.append({"type": "input_text", "text": str(p.get("text") or "")})
        elif kind == "image_url":
            img = p.get("image_url")
            part = {"type": "input_image", "image_url": img.get("url") if isinstance(img, dict) else img}
            if isinstance(img, dict) and img.get("detail"):
                part["detail"] = img["detail"]
            parts.append(part)
        elif kind == "input_image":
            parts.append(p)
        elif kind == "file" and isinstance(p.get("file"), dict):
            f = p["file"]
            part = {"type": "input_file"}
            for k in ("file_data", "file_id", "filename"):
                if f.get(k):
                    part[k] = f[k]
            if len(part) > 1:
                parts.append(part)
        elif kind == "input_file":
            parts.append(p)
        # audio and other parts are not supported by the route and are left out
    return parts


def _chat_tool(t) -> dict | None:
    if not isinstance(t, dict) or t.get("type") != "function":
        return None
    f = t.get("function") or {}
    if not f.get("name"):
        return None
    out = {"type": "function", "name": f["name"], "description": f.get("description") or "",
           "parameters": f.get("parameters") or {"type": "object", "properties": {}}}
    if "strict" in f:
        out["strict"] = bool(f["strict"])
    return out


def _namespace(funcs: list[dict]) -> dict:
    return {"type": "namespace", "name": NAMESPACE, "description": NAMESPACE_DESCRIPTION, "tools": funcs}


def _text_format(fmt) -> dict | None:
    """Chat ``response_format`` -> Responses ``text.format``."""
    if not isinstance(fmt, dict):
        return None
    if fmt.get("type") == "json_object":
        return {"type": "json_object"}
    if fmt.get("type") == "json_schema" and isinstance(fmt.get("json_schema"), dict):
        js = fmt["json_schema"]
        out = {"type": "json_schema", "name": js.get("name") or "response", "schema": js.get("schema") or {}}
        for k in ("strict", "description"):
            if k in js:
                out[k] = js[k]
        return out
    return None


def chat_to_responses(body: dict, model: str, effort: str | None = None, hosted: list | None = None) -> dict:
    """A route request from a chat-completions body. ``effort`` is the alias's default reasoning effort,
    ``hosted`` its hosted tools (web search), sent next to the caller's namespace."""
    instructions, items = [], []
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role in ("system", "developer"):
            t = text_of(m.get("content"))
            if t:
                instructions.append(t)
        elif role == "user":
            items.append({"role": "user", "content": _user_content(m.get("content"))})
        elif role == "assistant":
            t = text_of(m.get("content"))
            if t:
                items.append({"role": "assistant", "content": t})
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                f = tc.get("function") or {}
                items.append({"type": "function_call", "call_id": tc.get("id"), "name": f.get("name"),
                              "namespace": NAMESPACE, "arguments": f.get("arguments") or "{}"})
        elif role == "tool":
            items.append({"type": "function_call_output", "call_id": m.get("tool_call_id"),
                          "output": text_of(m.get("content"))})
    out: dict = {"model": model, "input": items, "store": False, "stream": True}
    if instructions:
        out["instructions"] = "\n\n".join(instructions)
    funcs = [x for x in (_chat_tool(t) for t in body.get("tools") or []) if x]
    tools = [_namespace(funcs)] if funcs else []
    tools += [json.loads(json.dumps(t)) for t in hosted or []]
    if tools:
        out["tools"] = tools
        tc = body.get("tool_choice")
        if tc in ("auto", "none", "required"):
            out["tool_choice"] = tc
        elif isinstance(tc, dict) and (tc.get("function") or {}).get("name") and funcs:
            out["tool_choice"] = {"type": "function", "name": tc["function"]["name"]}
        if funcs and "parallel_tool_calls" in body:
            out["parallel_tool_calls"] = bool(body["parallel_tool_calls"])
    fmt = _text_format(body.get("response_format"))
    if fmt:
        out["text"] = {"format": fmt}
    e = body.get("reasoning_effort") or effort
    if e:
        out["reasoning"] = {"effort": e}
    return out


def responses_to_route(body: dict, model: str, effort: str | None = None, hosted: list | None = None) -> dict:
    """A route request from a caller's Responses body: same rules, the caller's fields filtered."""
    out: dict = {"model": model, "store": False, "stream": True}
    for k in RESPONSES_FIELDS:
        if body.get(k) is not None:
            out[k] = json.loads(json.dumps(body[k]))
    inp = body.get("input")
    items = [{"role": "user", "content": inp}] if isinstance(inp, str) else []
    for it in inp if isinstance(inp, list) else []:
        if not isinstance(it, dict) or it.get("type") in INPUT_SKIP:
            continue
        it = {k: v for k, v in it.items() if k != "id"}
        if it.get("role") == "system":
            it["role"] = "developer"     # explicit system message items are rejected by the route
        if it.get("type") == "function_call":
            it.setdefault("namespace", NAMESPACE)
        items.append(it)
    out["input"] = items
    funcs, tools, seen = [], [], set()
    for t in body.get("tools") or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and t.get("name"):
            funcs.append({k: t[k] for k in ("type", "name", "description", "parameters", "strict") if k in t})
        elif t.get("type") in HOSTED_TYPES and t["type"] not in seen:
            tools.append(dict(t))
            seen.add(t["type"])
    tools += [json.loads(json.dumps(t)) for t in hosted or [] if t.get("type") not in seen]
    if funcs:
        tools.insert(0, _namespace(funcs))
    if tools:
        out["tools"] = tools
    else:
        out.pop("tool_choice", None)
        out.pop("parallel_tool_calls", None)
    if effort and not (out.get("reasoning") or {}).get("effort"):
        out["reasoning"] = {**(out.get("reasoning") or {}), "effort": effort}
    return out


# ----------------------------------------------------------------------------------------------- the stream

def sse_events(lines: Iterable) -> Iterator[dict]:
    """The JSON objects of the ``data:`` lines of a server-sent event stream (bytes or str lines)."""
    for raw in lines:
        line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        line = line.rstrip("\r\n")
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            ev = json.loads(payload)
        except ValueError:
            continue
        if isinstance(ev, dict):
            yield ev


def failure(ev: dict) -> UpstreamError | None:
    """The error of a ``response.failed`` or ``error`` event, else None."""
    t = ev.get("type")
    if t == "response.failed":
        err = (ev.get("response") or {}).get("error") or {}
    elif t == "error":
        err = ev.get("error") if isinstance(ev.get("error"), dict) else ev
    else:
        return None
    return error_from(err if isinstance(err, dict) else {})


def chat_usage(u: dict | None) -> dict:
    """Responses usage -> chat-completions usage (with cached and reasoning tokens when the route reports them)."""
    u = u or {}
    inp, outp = int(u.get("input_tokens") or 0), int(u.get("output_tokens") or 0)
    out = {"prompt_tokens": inp, "completion_tokens": outp, "total_tokens": int(u.get("total_tokens") or inp + outp)}
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens")
    if cached is not None:
        out["prompt_tokens_details"] = {"cached_tokens": int(cached)}
    reasoning = (u.get("output_tokens_details") or {}).get("reasoning_tokens")
    if reasoning is not None:
        out["completion_tokens_details"] = {"reasoning_tokens": int(reasoning)}
    return out


class Collector:
    """Turns route events into chat-completion deltas and the assembled message."""

    def __init__(self) -> None:
        self.text: list[str] = []
        self.calls: list[dict] = []          # {"id", "name", "arguments", "item_id", "streamed"}
        self.usage: dict | None = None
        self.finish: str | None = None
        self.error: UpstreamError | None = None
        self.completed = False
        self.searches = 0                    # web_search_call items (run by the route; the caller sees the text)

    def call_for(self, item_id) -> dict | None:
        """The collected function call of that output item (arguments assembled from the deltas)."""
        return self._call(item_id)[1]

    def _call(self, item_id) -> tuple[int | None, dict | None]:
        if item_id is not None:
            for i, c in enumerate(self.calls):
                if c["item_id"] == item_id:
                    return i, c
        return None, None

    def _new_call(self, it: dict, streamed: bool) -> list[dict]:
        self.calls.append({"id": it.get("call_id"), "name": it.get("name"), "arguments": it.get("arguments") or "",
                           "item_id": it.get("id"), "streamed": streamed})
        return [{"tool_calls": [{"index": len(self.calls) - 1, "id": it.get("call_id"), "type": "function",
                                 "function": {"name": it.get("name"), "arguments": it.get("arguments") or ""}}]}]

    def feed(self, ev: dict) -> list[dict]:
        """The chat ``delta`` objects for one event."""
        t = ev.get("type", "")
        item = ev.get("item") if isinstance(ev.get("item"), dict) else {}
        if t == "response.output_text.delta":
            d = ev.get("delta") or ""
            self.text.append(d)
            return [{"content": d}] if d else []
        if t == "response.output_item.added" and item.get("type") == "function_call":
            return self._new_call(item, streamed=bool(item.get("arguments")))
        if t == "response.function_call_arguments.delta":
            i, c = self._call(ev.get("item_id"))
            if c is None or not ev.get("delta"):
                return []
            c["arguments"] += ev["delta"]
            c["streamed"] = True
            return [{"tool_calls": [{"index": i, "function": {"arguments": ev["delta"]}}]}]
        if t == "response.output_item.done" and item.get("type") == "web_search_call":
            self.searches += 1
            return []
        if t == "response.output_item.done" and item.get("type") == "function_call":
            i, c = self._call(item.get("id"))
            if c is None:
                return self._new_call(item, streamed=True)
            final = item.get("arguments") or ""
            if not c["streamed"] and final:
                c["arguments"], c["streamed"] = final, True
                return [{"tool_calls": [{"index": i, "function": {"arguments": final}}]}]
            if final and final.startswith(c["arguments"]) and len(final) > len(c["arguments"]):
                rest, c["arguments"] = final[len(c["arguments"]):], final   # deltas were cut short
                return [{"tool_calls": [{"index": i, "function": {"arguments": rest}}]}]
            return []
        if t in ("response.completed", "response.incomplete"):
            r = ev.get("response") or {}
            self.usage = chat_usage(r.get("usage"))
            if t == "response.incomplete":
                reason = (r.get("incomplete_details") or {}).get("reason")
                self.finish = "content_filter" if reason == "content_filter" else "length"
            self.completed = True
            return []
        err = failure(ev)
        if err is not None:
            self.error = err
        return []

    def finish_reason(self) -> str:
        if self.finish:
            return self.finish
        return "tool_calls" if self.calls else "stop"

    def message(self) -> dict:
        msg: dict = {"role": "assistant", "content": "".join(self.text) or None}
        if self.calls:
            msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                  "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                                 for c in self.calls]
        return msg


def completion(c: Collector, model: str, rid: str, created: int) -> dict:
    out = {"id": rid, "object": "chat.completion", "created": created, "model": model,
           "choices": [{"index": 0, "message": c.message(), "finish_reason": c.finish_reason()}]}
    if c.usage:
        out["usage"] = c.usage
    return out


def chunk(model: str, rid: str, created: int, delta: dict | None = None, finish: str | None = None,
          usage: dict | None = None) -> dict:
    """A chat.completion.chunk; a usage-only chunk (``delta`` and ``finish`` None) has no choices."""
    usage_only = usage is not None and delta is None and finish is None
    ch: dict = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [] if usage_only else [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
    if usage is not None:
        ch["usage"] = usage
    return ch
