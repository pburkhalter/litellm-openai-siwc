"""LiteLLM custom provider ``openai_siwc``: the ChatGPT-plan route inside the LiteLLM process.

    litellm_settings:
      custom_provider_map:
        - {provider: openai_siwc, custom_handler: litellm_openai_siwc.provider.handler}
    model_list:
      - model_name: chatgpt-fast
        litellm_params: {model: openai_siwc/fast}

The package must be importable by LiteLLM (installed, or on PYTHONPATH). Configuration comes from the JSON file in
OPENAI_SIWC_CONFIG and the environment (``config.py``); ``api_base``/``api_key`` of the LiteLLM entry are ignored.

How requests arrive. LiteLLM's ``CustomLLM`` knows chat completions only (``completion``, ``acompletion``,
``streaming``, ``astreaming``). ``/v1/responses`` reaches this provider through LiteLLM's Responses -> chat bridge,
including every round of LiteLLM's MCP tool loop. Each chat request becomes a route request again, and the route's
events become LiteLLM's generic stream chunks: text deltas as they arrive, each function call whole once the route
finished it, the finish reason and usage last.

The upstream request is blocking; ``astreaming`` runs it in a thread per request so LiteLLM's event loop never
waits on the network. When the caller goes away the thread stops at the next upstream event and closes the
connection. With ``refresh: true`` (default) the process refreshes the sign-in in a background thread; run a single
LiteLLM worker (``--num_workers 1``) or set ``OPENAI_SIWC_REFRESH=0`` on all but one process.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time

from . import PROVIDER
from ._log import log, setup_logging
from .config import ConfigError
from .service import Service
from .translate import Collector, UpstreamError, sse_events

try:
    from litellm.llms.custom_llm import CustomLLM, CustomLLMError
except ImportError:  # unit tests and tools without LiteLLM
    class CustomLLM:  # type: ignore[no-redef]
        def __init__(self) -> None:
            pass

    class CustomLLMError(Exception):  # type: ignore[no-redef]
        def __init__(self, status_code, message):
            super().__init__(message)
            self.status_code, self.message = status_code, message

#: fields of LiteLLM's optional_params that matter for the route; max_tokens, temperature, top_p, stop, user,
#: metadata and the like are left out because the route rejects them
CHAT_FIELDS = ("tools", "tool_choice", "parallel_tool_calls", "reasoning_effort", "response_format")


class _Stopped(Exception):
    pass


def plain(obj):
    """JSON-like copy of what LiteLLM hands over (its messages may hold pydantic objects, e.g. tool calls)."""
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump(exclude_none=True)
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    return obj


def chat_body(messages, optional_params) -> dict:
    """A chat-completions body from LiteLLM's messages and optional_params."""
    msgs = []
    for m in plain(list(messages or [])):
        if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), list):
            # Responses-style text parts the bridge left as they were
            m = {**m, "content": [{**p, "type": "text"} if isinstance(p, dict) and p.get("type") in
                                  ("input_text", "output_text") else p for p in m["content"]]}
        msgs.append(m)
    body: dict = {"messages": msgs}
    op = plain(dict(optional_params or {}))
    for k in CHAT_FIELDS:
        if op.get(k) is not None:
            body[k] = op[k]
    effort = body.get("reasoning_effort")
    if isinstance(effort, dict):  # the bridge may hand over {"effort": ..., "summary": ...}
        if effort.get("effort"):
            body["reasoning_effort"] = effort["effort"]
        else:
            body.pop("reasoning_effort")
    return body


def alias_of(model: str) -> str:
    return model[len(PROVIDER) + 1:] if model.startswith(PROVIDER + "/") else model


def gchunk(text: str = "", tool: dict | None = None, finish: str | None = None, usage: dict | None = None) -> dict:
    """LiteLLM's GenericStreamingChunk (litellm/types/utils.py)."""
    return {"text": text, "tool_use": tool, "is_finished": finish is not None, "finish_reason": finish or "",
            "usage": usage, "index": 0}


def model_response(d: dict):
    """A chat.completion dict as LiteLLM's ModelResponse (the dict itself without LiteLLM)."""
    try:
        from litellm.types.utils import ModelResponse
    except ImportError:
        return d
    return ModelResponse(**d)


def _timeout(kwargs: dict) -> float | None:
    t = kwargs.get("timeout")
    return float(t) if isinstance(t, (int, float)) and not isinstance(t, bool) and t > 0 else None


async def in_thread(make, stop: threading.Event):
    """The items of the blocking generator ``make()`` as an async generator. When the consumer stops early, ``stop``
    is set; the worker checks it at every item and closes the generator (and with it the upstream connection) in
    its own thread, so the event loop never waits on a socket."""
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()

    def put(item) -> None:
        try:
            loop.call_soon_threadsafe(q.put_nowait, item)
        except RuntimeError:  # loop closed: nobody is listening any more
            pass

    def work() -> None:
        gen = make()
        try:
            for x in gen:
                if stop.is_set():
                    break
                put((0, x))
            put((1, None))
        except BaseException as e:  # noqa: BLE001  handed to the consumer
            put((2, e))
        finally:
            gen.close()

    threading.Thread(target=work, name="openai-siwc-request", daemon=True).start()
    try:
        while True:
            kind, x = await q.get()
            if kind == 0:
                yield x
            elif kind == 1:
                return
            else:
                raise x
    finally:
        stop.set()


class OpenAISIWC(CustomLLM):
    """The provider. ``service`` only for tests; otherwise it is built from the environment on first use (or at
    import of this module when OPENAI_SIWC_CONFIG or OPENAI_SIWC_CREDENTIALS is set, so the refresher runs
    from the start)."""

    def __init__(self, service: Service | None = None, *, autostart: bool = False):
        super().__init__()
        self._service = service
        self._lock = threading.Lock()
        if autostart and service is None and (os.environ.get("OPENAI_SIWC_CONFIG")
                                              or os.environ.get("OPENAI_SIWC_CREDENTIALS")):
            try:
                self.service()
            except Exception as e:  # noqa: BLE001  LiteLLM must start; the error comes back at the first request
                setup_logging().error("provider not started: %s", e)

    def service(self) -> Service:
        with self._lock:
            if self._service is None:
                setup_logging()
                svc = Service.from_env()
                svc.start()
                log.info("provider %s ready: %s", PROVIDER, svc.describe())
                self._service = svc
            return self._service

    def _chunks(self, model: str, messages, optional_params, stop: threading.Event | None = None,
                timeout: float | None = None):
        """Generic stream chunks for one request (blocking). Errors as CustomLLMError with the HTTP status of the
        route; ``stop`` ends it quietly."""
        stop = stop or threading.Event()
        t0 = time.monotonic()
        alias = slug = alias_of(model)
        col, first, n, note, resp = Collector(), None, 0, "", None
        try:
            try:
                svc = self.service()
            except ConfigError as e:
                raise CustomLLMError(500, f"{PROVIDER} configuration error: {e}") from None
            if timeout is not None:
                timeout = min(timeout, svc.cfg.timeout_s)
            prep = svc.from_chat(alias, chat_body(messages, optional_params), timeout)
            slug, note = prep.model, prep.note
            if prep.rounds is None:
                resp = svc.open("POST", "/responses", prep.request, timeout)
            for ev in prep.rounds if prep.rounds is not None else sse_events(resp):
                if stop.is_set():
                    raise _Stopped
                col.feed(ev)
                if col.error:
                    raise col.error
                t = ev.get("type")
                item = ev.get("item") if isinstance(ev.get("item"), dict) else {}
                if t == "response.output_text.delta" and ev.get("delta"):
                    if first is None:
                        first = time.monotonic() - t0
                    yield gchunk(text=ev["delta"])
                elif t == "response.output_item.done" and item.get("type") == "function_call":
                    call = col.call_for(item.get("id")) or {}
                    yield gchunk(tool={"id": item.get("call_id"), "type": "function", "index": n, "function": {
                        "name": item.get("name"), "arguments": item.get("arguments") or call.get("arguments") or "{}"}})
                    n += 1
            if not col.completed:
                raise UpstreamError(502, "stream_ended", "stream ended without response.completed")
        except (_Stopped, GeneratorExit):
            log.info("cancelled model=%s alias=%s ms=%d", slug, alias, (time.monotonic() - t0) * 1000)
            return
        except UpstreamError as e:
            log.warning("error model=%s alias=%s status=%s code=%s ms=%d", slug, alias, e.status, e.code,
                        (time.monotonic() - t0) * 1000)
            raise CustomLLMError(e.status, f"{e.code}: {e.message}" if e.message else e.code) from None
        except CustomLLMError:
            raise
        except Exception as e:  # noqa: BLE001  network, timeouts, a closed connection
            if stop.is_set():
                log.info("cancelled model=%s alias=%s ms=%d", slug, alias, (time.monotonic() - t0) * 1000)
                return
            log.warning("error model=%s alias=%s %s ms=%d", slug, alias, e.__class__.__name__,
                        (time.monotonic() - t0) * 1000)
            raise CustomLLMError(502, f"upstream_error: {e.__class__.__name__}") from None
        finally:
            if resp is not None:
                resp.close()
        u = col.usage or {}
        log.info("ok model=%s alias=%s ms=%d first_text_ms=%s tools=%d searches=%d tokens_in=%s tokens_out=%s%s",
                 slug, alias, (time.monotonic() - t0) * 1000,
                 int(first * 1000) if first is not None else "-", len(col.calls), col.searches,
                 u.get("prompt_tokens"), u.get("completion_tokens"), note)
        yield gchunk(finish=col.finish_reason(), usage=col.usage)

    def _complete(self, model: str, messages, optional_params, stop: threading.Event | None = None,
                  timeout: float | None = None):
        text, calls, usage, finish = [], [], None, "stop"
        for c in self._chunks(model, messages, optional_params, stop, timeout):
            text.append(c["text"])
            if c["tool_use"]:
                calls.append(c["tool_use"])
            if c["is_finished"]:
                finish, usage = c["finish_reason"], c["usage"]
        if stop is not None and stop.is_set():
            raise CustomLLMError(499, "cancelled")
        msg: dict = {"role": "assistant", "content": "".join(text) or None}
        if calls:
            msg["tool_calls"] = [{"id": t["id"], "type": "function", "function": t["function"]} for t in calls]
        d = {"id": f"chatcmpl-{os.urandom(12).hex()}", "object": "chat.completion", "created": int(time.time()),
             "model": alias_of(model), "choices": [{"index": 0, "message": msg, "finish_reason": finish}]}
        if usage:
            d["usage"] = usage
        return model_response(d)

    # LiteLLM calls these with keyword arguments (litellm/main.py, _complete_custom_providers); model, messages,
    # optional_params and timeout matter here

    def completion(self, model, messages, *args, **kwargs):
        return self._complete(model, messages, kwargs.get("optional_params"), timeout=_timeout(kwargs))

    async def acompletion(self, model, messages, *args, **kwargs):
        stop = threading.Event()
        try:
            return await asyncio.to_thread(self._complete, model, messages, kwargs.get("optional_params"), stop,
                                           _timeout(kwargs))
        except asyncio.CancelledError:
            stop.set()          # the thread stops at the next upstream event
            raise

    def streaming(self, model, messages, *args, **kwargs):
        yield from self._chunks(model, messages, kwargs.get("optional_params"), timeout=_timeout(kwargs))

    async def astreaming(self, model, messages, *args, **kwargs):
        stop = threading.Event()
        chunks = in_thread(lambda: self._chunks(model, messages, kwargs.get("optional_params"), stop,
                                                _timeout(kwargs)), stop)
        try:
            async for c in chunks:
                yield c
        finally:
            stop.set()
            await chunks.aclose()


#: the instance LiteLLM loads (custom_handler: litellm_openai_siwc.provider.handler)
handler = OpenAISIWC(autostart=True)
