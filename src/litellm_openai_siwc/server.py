"""Standalone mode: an OpenAI-compatible HTTP server in front of the ChatGPT-plan route, without LiteLLM.

    python -m litellm_openai_siwc.server [--config FILE] [--host 127.0.0.1] [--port 4100]

Endpoints: ``GET /health`` (sign-in state, no secrets), ``GET /v1/models`` (aliases and the account's models),
``POST /v1/chat/completions`` (stream and not), ``POST /v1/responses`` (stream and not; the route's events are
passed on unchanged, and the empty ``output`` of ``response.completed`` is filled from the streamed items so
callers that read the final response find their function calls).

Anyone who reaches the port uses the signed-in ChatGPT plan: it listens on 127.0.0.1 by default, and with
OPENAI_SIWC_SERVER_API_KEY set every request except ``/health`` needs ``Authorization: Bearer <that key>``.
Standard library only (``ThreadingHTTPServer``, one thread per request).
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from ._log import log, setup_logging
from .config import ConfigError, load_config
from .service import Service
from .translate import Collector, UpstreamError, chunk, completion, failure, sse_events

MAX_BODY = 32 * 1024 * 1024


def make_handler(service: Service, api_key: str | None = None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = f"litellm-openai-siwc/{__version__}"

        def log_message(self, *a):  # request lines may carry nothing secret, but stay quiet like the proxy
            pass

        # ------------------------------------------------------------------------------------ helpers

        def _json(self, status: int, obj: dict) -> None:
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
            self.close_connection = True

        def _error(self, e: UpstreamError) -> None:
            self._json(e.status, {"error": {"message": e.message or e.code, "type": "openai_siwc", "code": e.code}})

        def _stream_start(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def _send(self, obj: dict) -> None:
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()

        def _done(self) -> None:
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def _authorized(self) -> bool:
            if not api_key:
                return True
            got = self.headers.get("Authorization") or ""
            if got.startswith("Bearer ") and hmac.compare_digest(got[7:].strip().encode(), api_key.encode()):
                return True
            self._json(401, {"error": {"message": "missing or wrong API key", "type": "openai_siwc",
                                       "code": "unauthorized"}})
            return False

        def _body(self) -> dict | None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                self._json(413 if length > MAX_BODY else 400, {"error": {
                    "message": "request body too large" if length > MAX_BODY else "bad Content-Length",
                    "type": "openai_siwc", "code": "bad_request"}})
                return None
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                body = None
            if not isinstance(body, dict):
                self._json(400, {"error": {"message": "expected a JSON object", "type": "openai_siwc",
                                           "code": "bad_request"}})
                return None
            return body

        # ----------------------------------------------------------------------------------- routes

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/health":
                return self._json(200, {**service.creds.status(), "version": __version__})
            if not self._authorized():
                return None
            if path == "/v1/models":
                aliases = [{"id": a.name, "object": "model", "owned_by": "chatgpt-plan", "slug": a.model}
                           for a in service.cfg.aliases.values() if a.model]
                try:
                    data = service.models()
                except UpstreamError as e:
                    return self._error(e)
                except Exception as e:  # noqa: BLE001
                    return self._error(UpstreamError(502, "upstream_error", e.__class__.__name__))
                return self._json(200, {"object": "list", "data": aliases + data})
            return self._json(404, {"error": {"message": "not found", "type": "openai_siwc", "code": "not_found"}})

        def do_POST(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path not in ("/v1/chat/completions", "/v1/responses"):
                return self._json(404, {"error": {"message": "not found", "type": "openai_siwc",
                                                  "code": "not_found"}})
            if not self._authorized():
                return None
            body = self._body()
            if body is None:
                return None
            if not isinstance(body.get("model"), str) or not body["model"]:
                return self._json(400, {"error": {"message": "model is required", "type": "openai_siwc",
                                                  "code": "bad_request"}})
            if path == "/v1/responses":
                return self._responses(body)
            return self._chat(body)

        def _chat(self, body: dict) -> None:
            t0 = time.monotonic()
            stream = bool(body.get("stream"))
            usage_chunk = bool((body.get("stream_options") or {}).get("include_usage"))
            alias = slug = str(body.get("model") or "")
            created, rid = int(time.time()), f"chatcmpl-{os.urandom(12).hex()}"
            col, started, note = Collector(), False, ""
            try:
                prep = service.from_chat(alias, body)
                slug, note = prep.model, prep.note
                source, resp = (prep.rounds, None) if prep.rounds is not None else (
                    None, service.open("POST", "/responses", prep.request))
                try:
                    if stream:
                        self._stream_start()
                        started = True
                        self._send(chunk(alias, rid, created, {"role": "assistant", "content": ""}))
                    for ev in source if source is not None else sse_events(resp):
                        for d in col.feed(ev):
                            if stream:
                                self._send(chunk(alias, rid, created, d))
                        if col.error:
                            raise col.error
                finally:
                    if resp is not None:
                        resp.close()
                if not col.completed:
                    raise UpstreamError(502, "stream_ended", "stream ended without response.completed")
            except UpstreamError as e:
                log.warning("error model=%s alias=%s api=chat status=%s code=%s ms=%d", slug, alias, e.status, e.code,
                            (time.monotonic() - t0) * 1000)
                if started:
                    self._send({"error": {"message": e.message or e.code, "type": "openai_siwc", "code": e.code}})
                    self._done()
                    return None
                return self._error(e)
            except Exception as e:  # noqa: BLE001  a broken caller or upstream connection
                log.warning("error model=%s alias=%s api=chat %s ms=%d", slug, alias, e.__class__.__name__,
                            (time.monotonic() - t0) * 1000)
                if not started:
                    self._error(UpstreamError(502, "upstream_error", e.__class__.__name__))
                return None
            u = col.usage or {}
            log.info("ok model=%s alias=%s api=chat ms=%d stream=%s tools=%d searches=%d tokens_in=%s tokens_out=%s%s",
                     slug, alias, (time.monotonic() - t0) * 1000, stream, len(col.calls), col.searches,
                     u.get("prompt_tokens"), u.get("completion_tokens"), note)
            if stream:
                self._send(chunk(alias, rid, created, {}, col.finish_reason()))
                if usage_chunk and col.usage:
                    self._send(chunk(alias, rid, created, usage=col.usage))
                self._done()
            else:
                self._json(200, completion(col, alias, rid, created))
            return None

        def _responses(self, body: dict) -> None:
            """Responses in, Responses out. The upstream connection opens before the caller gets a 200, so an
            HTTP error (429, 503) still reaches the caller as a status."""
            t0 = time.monotonic()
            stream = bool(body.get("stream"))
            alias = slug = str(body.get("model") or "")
            searches = calls = 0
            usage, final, failed, started, done_items, filled, note = {}, None, None, False, {}, False, ""
            try:
                prep = service.from_responses(alias, body)
                slug, note = prep.model, prep.note
                resp = None if prep.rounds is not None else service.open("POST", "/responses", prep.request)
                try:
                    if stream:
                        self._stream_start()
                        started = True
                    for ev in prep.rounds if resp is None else sse_events(resp):
                        t = ev.get("type", "")
                        if t == "response.output_item.done":
                            kind = (ev.get("item") or {}).get("type")
                            searches += kind == "web_search_call"
                            calls += kind == "function_call"
                            done_items[ev.get("output_index", len(done_items))] = ev.get("item") or {}
                        elif t in ("response.completed", "response.incomplete"):
                            final = ev.setdefault("response", {})
                            usage = final.get("usage") or {}
                            if not final.get("output") and done_items:
                                final["output"] = [done_items[k] for k in sorted(done_items)]
                                filled = True
                        else:
                            failed = failure(ev) or failed
                        if stream:
                            self.wfile.write(f"event: {t}\ndata: ".encode() + json.dumps(ev).encode() + b"\n\n")
                            self.wfile.flush()
                finally:
                    if resp is not None:
                        resp.close()
                if failed:
                    raise failed
                if final is None:
                    raise UpstreamError(502, "stream_ended", "stream ended without response.completed")
            except UpstreamError as e:
                log.warning("error model=%s alias=%s api=responses status=%s code=%s ms=%d", slug, alias, e.status,
                            e.code, (time.monotonic() - t0) * 1000)
                return None if started else self._error(e)
            except Exception as e:  # noqa: BLE001
                log.warning("error model=%s alias=%s api=responses %s ms=%d", slug, alias, e.__class__.__name__,
                            (time.monotonic() - t0) * 1000)
                return None if started else self._error(UpstreamError(502, "upstream_error", e.__class__.__name__))
            log.info("ok model=%s alias=%s api=responses ms=%d stream=%s tools=%d searches=%d tokens_in=%s "
                     "tokens_out=%s%s%s", slug, alias, (time.monotonic() - t0) * 1000, stream, calls, searches,
                     usage.get("input_tokens"), usage.get("output_tokens"), " output_filled" if filled else "", note)
            if not stream:
                self._json(200, final)
            return None

    return Handler


def serve(service: Service, host: str, port: int, api_key: str | None = None) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), make_handler(service, api_key))
    srv.daemon_threads = True
    return srv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m litellm_openai_siwc.server",
                                 description="OpenAI-compatible server for the ChatGPT-plan route.")
    ap.add_argument("--config", help="config file (default: OPENAI_SIWC_CONFIG)")
    ap.add_argument("--host", help="listen address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, help="port (default 4100)")
    a = ap.parse_args(argv)
    setup_logging()
    try:
        cfg = load_config(a.config)
    except ConfigError as e:
        log.error("configuration error: %s", e)
        return 2
    host, port = a.host or cfg.host, a.port if a.port is not None else cfg.port
    service = Service(cfg)
    service.start()
    if host not in ("127.0.0.1", "::1", "localhost") and not cfg.server_api_key:
        log.warning("listening on %s without OPENAI_SIWC_SERVER_API_KEY: everyone who reaches the port uses the "
                    "signed-in ChatGPT plan", host)
    srv = serve(service, host, port, cfg.server_api_key)
    log.info("server %s on %s:%d, %s", __version__, host, srv.server_port, service.describe())

    def stop(*_):
        threading.Thread(target=srv.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
