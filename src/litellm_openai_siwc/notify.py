"""Notices when the ChatGPT sign-in is lost and someone has to sign in again.

A notifier is any callable that takes the reason (a short text without secrets). ``Notifier`` sends to every
configured channel, at most once per ``every_s``, and never raises. Built-in channels:

- ``webhook``: POST of a JSON object to a URL (optionally with ``Authorization: Bearer <token>``);
- ``pushover``: a Pushover message, only when both keys are set in the environment.

No token, e-mail address or prompt is ever part of a notice.
"""

from __future__ import annotations

import datetime
import json
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable

from . import __version__
from ._log import log

PUSHOVER_URL = "https://api.pushover.net/1/messages.json"
DEFAULT_MESSAGE = ("The ChatGPT sign-in of litellm-openai-siwc is no longer valid ({reason}). Requests on the "
                   "ChatGPT plan fail until someone signs in again: python -m litellm_openai_siwc.login")
Channel = Callable[[dict], None]


def event(reason: str, message: str = DEFAULT_MESSAGE) -> dict:
    return {"event": "login_lost", "source": "litellm-openai-siwc", "version": __version__, "reason": reason,
            "message": message.replace("{reason}", reason),
            "time": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")}


def webhook(url: str, token: str | None = None, timeout: float = 10) -> Channel:
    def send(ev: dict) -> None:
        headers = {"Content-Type": "application/json", "User-Agent": f"litellm-openai-siwc/{__version__}"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, data=json.dumps(ev).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            r.read()
    send.__name__ = "webhook"
    return send


def pushover(app_token: str, user_key: str, title: str = "litellm-openai-siwc", url: str = PUSHOVER_URL,
             timeout: float = 10) -> Channel:
    def send(ev: dict) -> None:
        data = urllib.parse.urlencode({"token": app_token, "user": user_key, "title": title,
                                       "message": ev["message"]}).encode()
        with urllib.request.urlopen(urllib.request.Request(url, data=data, method="POST"), timeout=timeout) as r:
            r.read()
    send.__name__ = "pushover"
    return send


class Notifier:
    """Sends one notice per ``every_s`` (per process) to all channels; failures are logged, never raised."""

    def __init__(self, channels: list[Channel], every_s: float = 6 * 3600, message: str = DEFAULT_MESSAGE,
                 clock: Callable[[], float] = time.monotonic):
        self.channels, self.every_s, self.message, self.clock = list(channels), float(every_s), message, clock
        self._last: float | None = None
        self._lock = threading.Lock()

    def __call__(self, reason: str) -> None:
        with self._lock:
            now = self.clock()
            if self._last is not None and now - self._last < self.every_s:
                return
            self._last = now
        if not self.channels:
            log.warning("sign-in lost (%s); no notice channel configured", reason)
            return
        ev = event(reason, self.message)
        for send in self.channels:
            name = getattr(send, "__name__", "channel")
            try:
                send(ev)
                log.info("notice sent via %s (%s)", name, reason)
            except Exception as e:  # noqa: BLE001  a failing channel must not break a request or the refresher
                log.warning("notice via %s failed (%s)", name, e.__class__.__name__)
