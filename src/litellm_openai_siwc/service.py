"""What the LiteLLM provider and the standalone server share: aliases, building route requests, the upstream call.

The upstream call is blocking (urllib). It sends ``Authorization: Bearer <access token>`` to ``api_base`` only; on a
401 it refreshes once (or re-reads the file in a read-only process) and retries once.
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from . import credentials as creds_mod
from . import oauth
from ._log import log
from .config import Alias, Config, load_config
from .tools import HOSTED_DESC, Ranker, apply_tool_texts, select_tools
from .translate import UpstreamError, chat_to_responses, responses_to_route, sse_events, upstream_error

MODELS_CACHE_S = 600


@dataclass(frozen=True)
class Prepared:
    """A route request ready to send, or the events of rounds already run (tool selection ``search``)."""
    alias: str
    model: str
    request: dict
    rounds: list[dict] | None
    note: str


class Service:
    def __init__(self, cfg: Config, creds: creds_mod.Credentials | None = None, ranker=None):
        self.cfg = cfg
        self.creds = creds or creds_mod.Credentials(cfg.credentials, can_refresh=cfg.refresh,
                                                    notifier=cfg.notify.notifier(), issuer=cfg.auth_base)
        self.ranker = ranker if ranker is not None else (
            Ranker(cfg.embedding.url, cfg.embedding.model, cfg.embedding.api_key, cfg.embedding.timeout_s)
            if cfg.embedding else None)
        self._models: tuple[float, list] = (0.0, [])
        self._untexted: dict[str, set] = {}

    @classmethod
    def from_env(cls, path: str | None = None) -> Service:
        return cls(load_config(path))

    def start(self) -> None:
        """Start the background refresher (when this process refreshes)."""
        creds_mod.start_refresher(self.creds)

    def describe(self) -> str:
        aliases = ", ".join(f"{a.name}={a.model}" for a in self.cfg.aliases.values()) or "none"
        state = self.creds.status().get("credentials")
        return (f"config {self.cfg.path or '(environment only)'}, credentials {state}, "
                f"refresh {'on' if self.creds.can_refresh else 'off'}, aliases {aliases}")

    # ------------------------------------------------------------------------------------------ requests

    def alias(self, name: str) -> Alias:
        a = self.cfg.alias(name)
        if not a.model:
            raise UpstreamError(503, "no_model_configured", f"alias {name!r} has no model slug configured")
        return a

    def from_chat(self, name: str, body: dict, timeout: float | None = None) -> Prepared:
        a = self.alias(name)
        req = chat_to_responses(body, a.model, a.reasoning_effort, a.hosted_tools)
        return self._prepare(a, req, timeout)

    def from_responses(self, name: str, body: dict, timeout: float | None = None) -> Prepared:
        a = self.alias(name)
        req = responses_to_route(body, a.model, a.reasoning_effort, a.hosted_tools)
        return self._prepare(a, req, timeout)

    def _shorten(self, a: Alias, req: dict) -> dict | None:
        if not a.tool_texts:
            return None
        seen = self._untexted.setdefault(a.name, set())
        new = [n for n in apply_tool_texts(req, a.tool_texts) if n not in seen]
        if new:
            seen.update(new)
            log.info("tool_texts alias=%s: no short text for %s", a.name, ",".join(new))
        return {h: a.tool_texts[h]["description"] for h in HOSTED_DESC if h in a.tool_texts}

    def _prepare(self, a: Alias, req: dict, timeout: float | None) -> Prepared:
        """Short texts and tool selection. A failing selection (embeddings down) sends every tool."""
        hosted_desc = self._shorten(a, req)
        note = " texts=short" if hosted_desc is not None else ""
        rounds = None
        if a.tool_select and self.ranker is not None:
            plain = json.loads(json.dumps(req))
            try:
                rounds, picked = select_tools(req, a.tool_select, self.ranker,
                                              lambda r: self.run(r, timeout), hosted_desc)
                note += picked
            except UpstreamError:
                raise
            except (OSError, ValueError, KeyError, TypeError) as e:
                req, rounds = plain, None
                note += f" select_failed={e.__class__.__name__}"
                log.warning("tool selection for alias %s failed (%s); sending every tool", a.name,
                            e.__class__.__name__)
        return Prepared(a.name, a.model or "", req, rounds, note)

    # ----------------------------------------------------------------------------------------- upstream

    def _token(self, rejected: str | None = None) -> str:
        try:
            return self.creds.force_refresh(rejected) if rejected else self.creds.token()
        except creds_mod.NeedLogin as e:
            raise UpstreamError(503, "login_needed", f"ChatGPT sign-in needed: {e}") from None
        except oauth.OAuthError as e:
            raise UpstreamError(503, "refresh_failed", f"token refresh failed ({e.code}), retry later") from None
        except OSError as e:
            raise UpstreamError(503, "refresh_failed", f"token refresh failed ({e.__class__.__name__})") from None

    def _request(self, method: str, path: str, body: dict | None, token: str) -> urllib.request.Request:
        return urllib.request.Request(
            self.cfg.api_base + path, method=method, data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                     "Accept": "text/event-stream" if body is not None else "application/json",
                     "User-Agent": oauth.USER_AGENT})

    def open(self, method: str, path: str, body: dict | None = None, timeout: float | None = None):
        """The upstream HTTP response (a context manager). HTTP errors before the stream opened are UpstreamError
        with the route's status; a 401 refreshes once and retries once."""
        timeout = timeout or self.cfg.timeout_s
        token = self._token()
        for attempt in (1, 2):
            try:
                return urllib.request.urlopen(self._request(method, path, body, token), timeout=timeout)
            except urllib.error.HTTPError as e:
                err = upstream_error(e.code, e.read())
                if e.code != 401:
                    raise err from None
                if attempt == 2:
                    self.creds.notify(f"the route rejected a refreshed access token ({err.code})")
                    raise err from None
                log.info("route answered 401 (%s); refreshing the access token once", err.code)
                token = self._token(rejected=token)
            except TimeoutError:
                raise UpstreamError(504, "upstream_timeout", f"no answer from the route within {timeout:g} s") \
                    from None
            except urllib.error.URLError as e:
                raise UpstreamError(502, "upstream_unreachable", e.reason.__class__.__name__
                                    if not isinstance(e.reason, str) else e.reason[:100]) from None
            except (OSError, http.client.HTTPException) as e:
                raise UpstreamError(502, "upstream_unreachable", e.__class__.__name__) from None
        raise AssertionError("unreachable")  # pragma: no cover

    def run(self, req: dict, timeout: float | None = None) -> list[dict]:
        """One upstream round, buffered."""
        with self.open("POST", "/responses", req, timeout) as r:
            return list(sse_events(r))

    def models(self) -> list[dict]:
        """The account's models (``visibility == "list"``), cached for 10 minutes."""
        t, cached = self._models
        if cached and time.monotonic() - t < MODELS_CACHE_S:
            return cached
        with self.open("GET", "/models") as r:
            js = json.load(r)
        items = js.get("models") if isinstance(js, dict) and "models" in js else (
            js.get("data") if isinstance(js, dict) else []) or []
        out = []
        for m in items:
            if not isinstance(m, dict):
                continue
            slug = m.get("slug") or m.get("id")
            if slug and m.get("visibility", "list") == "list":
                out.append({"id": slug, "object": "model", "owned_by": "chatgpt-plan",
                            "display_name": m.get("display_name") or slug})
        self._models = (time.monotonic(), out)
        return out
