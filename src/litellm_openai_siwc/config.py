"""Configuration: one JSON file (path in OPENAI_SIWC_CONFIG, optional) plus environment overrides.

The file holds no secrets; keys for the notice channels, the embedding endpoint and the standalone server come from
the environment only. Example (all keys optional; keys starting with "_" are comments)::

    {
      "credentials": "/data/credentials.json",
      "models": {
        "fast": {"model": "gpt-6.2-sol", "reasoning_effort": "low"},
        "web": {"model": "gpt-6.2-sol", "web_search": {"user_location": {"type": "approximate", "country": "US"}},
                "tool_texts": "tool_texts.json", "tool_select": {"mode": "all", "top_k": 5, "defer_web_search": true}}
      },
      "embedding": {"url": "http://embeddings:8080/v1/embeddings", "model": "my-embedding-model"},
      "notify": {"webhook_url": "https://hooks.example.org/siwc", "every_s": 21600}
    }

A model name that is not an alias is passed to the route as the model slug (``openai_siwc/gpt-6.2-sol``).
"""

from __future__ import annotations

import json
import os
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field

from . import notify, oauth
from .tools import SELECT_MODES, ToolSelect, load_tool_texts

ENV_CONFIG = "OPENAI_SIWC_CONFIG"
DEFAULT_API_BASE = "https://api.openai.com/v1"
LOOPBACK = {"127.0.0.1", "::1", "localhost"}
TOP_KEYS = {"credentials", "refresh", "api_base", "auth_base", "timeout_s", "host_id", "client_id", "models",
            "embedding", "notify", "server"}
ALIAS_KEYS = {"model", "reasoning_effort", "web_search", "tool_texts", "tool_select"}
SELECT_KEYS = {"mode", "top_k", "defer_web_search", "exclude_with_web_search"}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Alias:
    """A model alias: the account's model slug, a default reasoning effort, OpenAI's hosted web search (sent
    next to the caller's tools), short tool texts and an optional tool selection."""
    name: str
    model: str | None
    reasoning_effort: str | None = None
    web_search: dict | None = None
    tool_texts: dict | None = None
    tool_select: ToolSelect | None = None

    @property
    def hosted_tools(self) -> list[dict]:
        return [json.loads(json.dumps(self.web_search))] if self.web_search else []


@dataclass(frozen=True)
class Embedding:
    url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    timeout_s: float = 10.0


@dataclass(frozen=True)
class Notify:
    webhook_url: str | None = None
    webhook_token: str | None = field(default=None, repr=False)
    pushover_token: str | None = field(default=None, repr=False)
    pushover_user: str | None = field(default=None, repr=False)
    every_s: float = 6 * 3600
    message: str = notify.DEFAULT_MESSAGE
    title: str = "litellm-openai-siwc"

    def notifier(self) -> notify.Notifier:
        channels: list = []
        if self.webhook_url:
            channels.append(notify.webhook(self.webhook_url, self.webhook_token))
        if self.pushover_token and self.pushover_user:
            channels.append(notify.pushover(self.pushover_token, self.pushover_user, self.title))
        return notify.Notifier(channels, self.every_s, self.message)


@dataclass(frozen=True)
class Config:
    credentials: str
    path: str | None = None
    refresh: bool = True
    api_base: str = DEFAULT_API_BASE
    auth_base: str = oauth.DEFAULT_ISSUER
    timeout_s: float = 300.0
    host_id: str | None = None
    client_id: str | None = None
    aliases: Mapping[str, Alias] = field(default_factory=dict)
    embedding: Embedding | None = None
    notify: Notify = field(default_factory=Notify)
    host: str = "127.0.0.1"
    port: int = 4100
    server_api_key: str | None = field(default=None, repr=False)

    def alias(self, name: str) -> Alias:
        """The alias of that name, or a plain alias that passes the name on as the model slug."""
        return self.aliases.get(name) or Alias(name=name, model=name)


def default_credentials_path(env: Mapping[str, str] = os.environ) -> str:
    base = env.get("XDG_CONFIG_HOME") or os.path.join(env.get("HOME") or os.path.expanduser("~"), ".config")
    return os.path.join(base, "litellm-openai-siwc", "credentials.json")


def _bool(name: str, value) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{name}: expected a boolean, got {value!r}")


def _number(name: str, value, minimum: float = 0, integer: bool = False):
    if isinstance(value, bool):
        raise ConfigError(f"{name}: expected a number")
    try:
        n = int(value) if integer else float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name}: expected a number, got {value!r}") from None
    if n < minimum:
        raise ConfigError(f"{name}: must be at least {minimum}")
    return n


def _str(name: str, value, optional: bool = True) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name}: expected a non-empty string")
    return value.strip()


def _url(name: str, value: str, allow_insecure: bool) -> str:
    """Tokens go to these URLs: https only, except for loopback (tests) or with OPENAI_SIWC_ALLOW_INSECURE_URLS."""
    u = urllib.parse.urlsplit(value)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ConfigError(f"{name}: not an http(s) URL")
    if u.scheme == "http" and u.hostname not in LOOPBACK and not allow_insecure:
        raise ConfigError(f"{name}: must use https (the access token is sent there); plain http only for "
                          "loopback addresses or with OPENAI_SIWC_ALLOW_INSECURE_URLS=1")
    return value.rstrip("/")


def _keys(name: str, obj: dict, allowed: set[str]) -> None:
    unknown = sorted(k for k in obj if not k.startswith("_") and k not in allowed)
    if unknown:
        raise ConfigError(f"{name}: unknown keys {', '.join(unknown)}")


def _tool_select(name: str, raw) -> ToolSelect:
    if not isinstance(raw, dict):
        raise ConfigError(f"{name}: expected an object")
    _keys(name, raw, SELECT_KEYS)
    mode = raw.get("mode", "all")
    if mode not in SELECT_MODES:
        raise ConfigError(f"{name}.mode: one of {', '.join(SELECT_MODES)}")
    exclude = raw.get("exclude_with_web_search") or []
    if not isinstance(exclude, list) or not all(isinstance(x, str) for x in exclude):
        raise ConfigError(f"{name}.exclude_with_web_search: expected a list of tool names")
    return ToolSelect(mode=mode, top_k=_number(f"{name}.top_k", raw.get("top_k", 5), 1, integer=True),
                      defer_web_search=_bool(f"{name}.defer_web_search", raw.get("defer_web_search", False)),
                      exclude_with_web_search=tuple(exclude))


def _alias(name: str, raw, base_dir: str) -> Alias:
    where = f"models.{name}"
    if raw is None or isinstance(raw, str):
        return Alias(name=name, model=_str(where, raw))
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: expected a model slug or an object")
    _keys(where, raw, ALIAS_KEYS)
    ws = raw.get("web_search")
    if ws is True:
        ws = {"type": "web_search"}
    elif ws in (None, False):
        ws = None
    elif isinstance(ws, dict):
        if ws.get("type", "web_search") != "web_search":
            raise ConfigError(f"{where}.web_search: only the hosted tool type web_search")
        ws = {**ws, "type": "web_search"}
    else:
        raise ConfigError(f"{where}.web_search: expected true, false or an object")
    texts = None
    if raw.get("tool_texts") is not None:
        path = _str(f"{where}.tool_texts", raw["tool_texts"], optional=False)
        try:
            texts = load_tool_texts(os.path.join(base_dir, path))
        except (OSError, ValueError) as e:
            raise ConfigError(f"{where}.tool_texts: {e}") from None
    select = _tool_select(f"{where}.tool_select", raw["tool_select"]) if raw.get("tool_select") else None
    return Alias(name=name, model=_str(f"{where}.model", raw.get("model")),
                 reasoning_effort=_str(f"{where}.reasoning_effort", raw.get("reasoning_effort")),
                 web_search=ws, tool_texts=texts, tool_select=select)


def load_config(path: str | None = None, env: Mapping[str, str] | None = None) -> Config:
    """Read the config file (``path``, else OPENAI_SIWC_CONFIG, else none) and apply the environment."""
    env = os.environ if env is None else env
    path = path or env.get(ENV_CONFIG) or None
    raw: dict = {}
    if path:
        try:
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
        except OSError as e:
            raise ConfigError(f"{path}: {e.strerror or e.__class__.__name__}") from None
        except ValueError as e:
            raise ConfigError(f"{path}: not valid JSON ({e})") from None
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: expected a JSON object")
        _keys(path, raw, TOP_KEYS)
    base_dir = os.path.dirname(os.path.abspath(path)) if path else os.getcwd()
    allow_insecure = _bool("OPENAI_SIWC_ALLOW_INSECURE_URLS", env.get("OPENAI_SIWC_ALLOW_INSECURE_URLS", "0"))

    if env.get("OPENAI_SIWC_CREDENTIALS"):
        credentials = os.path.abspath(env["OPENAI_SIWC_CREDENTIALS"])
    elif raw.get("credentials"):
        credentials = os.path.join(base_dir, _str("credentials", raw["credentials"], optional=False))
    else:
        credentials = default_credentials_path(env)

    models = raw.get("models", {})
    if not isinstance(models, dict):
        raise ConfigError("models: expected an object of aliases")
    aliases = {str(k): _alias(str(k), v, base_dir) for k, v in models.items() if not str(k).startswith("_")}

    emb = raw.get("embedding")
    embedding = None
    if emb is not None:
        if not isinstance(emb, dict):
            raise ConfigError("embedding: expected an object")
        _keys("embedding", emb, {"url", "model", "timeout_s"})
        embedding = Embedding(url=_str("embedding.url", emb.get("url"), optional=False),
                              model=_str("embedding.model", emb.get("model"), optional=False),
                              api_key=env.get("OPENAI_SIWC_EMBEDDING_API_KEY") or None,
                              timeout_s=_number("embedding.timeout_s", emb.get("timeout_s", 10), 0.1))

    nt = raw.get("notify", {})
    if not isinstance(nt, dict):
        raise ConfigError("notify: expected an object")
    _keys("notify", nt, {"webhook_url", "every_s", "message", "title"})
    notify_cfg = Notify(
        webhook_url=env.get("OPENAI_SIWC_WEBHOOK_URL") or _str("notify.webhook_url", nt.get("webhook_url")),
        webhook_token=env.get("OPENAI_SIWC_WEBHOOK_TOKEN") or None,
        pushover_token=env.get("OPENAI_SIWC_PUSHOVER_TOKEN") or None,
        pushover_user=env.get("OPENAI_SIWC_PUSHOVER_USER") or None,
        every_s=_number("notify.every_s", nt.get("every_s", 6 * 3600), 0),
        message=_str("notify.message", nt.get("message")) or notify.DEFAULT_MESSAGE,
        title=_str("notify.title", nt.get("title")) or "litellm-openai-siwc")

    server = raw.get("server", {})
    if not isinstance(server, dict):
        raise ConfigError("server: expected an object")
    _keys("server", server, {"host", "port"})

    port = _number("server.port", env.get("OPENAI_SIWC_PORT", server.get("port", 4100)), 0, integer=True)
    if port > 65535:
        raise ConfigError("server.port: at most 65535")
    host_id = _str("host_id", raw.get("host_id"))
    if host_id and not oauth.valid_host_id(host_id):
        raise ConfigError("host_id: expected urn:uuid:<uuid4>, urn:ietf:params:oauth:jwk-thumbprint:... or did:key:...")

    return Config(
        path=os.path.abspath(path) if path else None,
        credentials=credentials,
        refresh=_bool("refresh", env.get("OPENAI_SIWC_REFRESH", raw.get("refresh", True))),
        api_base=_url("api_base", env.get("OPENAI_SIWC_API_BASE") or raw.get("api_base") or DEFAULT_API_BASE,
                      allow_insecure),
        auth_base=_url("auth_base", env.get("OPENAI_SIWC_AUTH_BASE") or raw.get("auth_base") or oauth.DEFAULT_ISSUER,
                       allow_insecure),
        timeout_s=_number("timeout_s", env.get("OPENAI_SIWC_TIMEOUT_S", raw.get("timeout_s", 300)), 1),
        host_id=host_id,
        client_id=_str("client_id", raw.get("client_id")),
        aliases=aliases,
        embedding=embedding,
        notify=notify_cfg,
        host=_str("server.host", env.get("OPENAI_SIWC_HOST") or server.get("host")) or "127.0.0.1",
        port=port,
        server_api_key=env.get("OPENAI_SIWC_SERVER_API_KEY") or None,
    )
