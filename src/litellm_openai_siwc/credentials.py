"""The credential file: reading, refreshing, a background refresher and the "login lost" notice.

Access tokens live one hour, refresh tokens 30 days, and every refresh returns a replacement refresh token. Two
processes refreshing the same record race for the rotating token, and the loser's sign-in ends
(``refresh_token_reused``). So:

- run one refreshing process per credential file (``refresh: true``), the others read only (``refresh: false``);
- as a safety net every refresh holds an exclusive ``flock`` on ``.<file>.lock`` next to the file and re-reads the
  file first: when another process refreshed in the meantime, its token is used and no second refresh is sent
  (local file systems only; network file systems may not honour ``flock``);
- the background refresher renews the access token 5 minutes before it expires, also without requests, so the
  30-day refresh token never runs out on an idle gateway.

A refresh error that needs a new sign-in marks the record invalid (requests fail with ``NeedLogin`` until a new file
appears; it is picked up without a restart) and calls the notifier. Network errors are retried with backoff and
never invalidate the record. Tokens are never logged.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Callable

from . import oauth
from ._log import log

try:
    import fcntl
except ImportError:  # pragma: no cover  (Windows: in-process lock only)
    fcntl = None  # type: ignore[assignment]

REFRESH_BEFORE_S = 300      # the refresher renews this long before expiry
REQUEST_MIN_VALID_S = 120   # a refreshing process renews before a request when less is left
READER_MIN_VALID_S = 10     # a read-only process uses the token while this much is left


class NeedLogin(Exception):
    """No usable credential: missing, signed out, plan usage not granted or a terminal refresh error."""


@contextlib.contextmanager
def file_lock(path: str):
    """Exclusive advisory lock on ``path`` (created 0600), released on exit."""
    if fcntl is None:  # pragma: no cover
        yield
        return
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def lock_path(path: str) -> str:
    d, name = os.path.split(os.path.abspath(path))
    return os.path.join(d, f".{name}.lock")


def save_locked(path: str, rec: dict) -> None:
    """Write a record under the refresh lock (the login CLI uses this, so it never interleaves with a refresh)."""
    with file_lock(lock_path(path)):
        oauth.save(path, rec)


def _seconds(rec: dict, key: str) -> float:
    try:
        return float(rec.get(key) or 0)
    except (TypeError, ValueError):
        return 0.0


def _unusable(rec: dict) -> str | None:
    """Why a record cannot be used for requests, or None."""
    if not rec.get("access_token"):
        return "signed out" if rec.get("signed_out_at") else "no access token in the credential file"
    if not rec.get("client_id"):
        return "no client_id in the credential file"
    if not oauth.has_plan_scope(rec):
        return "ChatGPT plan usage not granted (scope chatgpt.tokens.use.direct missing)"
    return None


class Credentials:
    """One credential file. Thread-safe; at most one refresh at a time per process (and per host with ``flock``)."""

    def __init__(self, path: str, *, can_refresh: bool = True, notifier: Callable[[str], None] | None = None,
                 refresh_fn: Callable[[str, str], dict] | None = None, issuer: str = oauth.DEFAULT_ISSUER,
                 clock: Callable[[], float] = time.time):
        self.path = os.path.abspath(path)
        self.lock_path = lock_path(self.path)
        self.can_refresh, self.notifier, self.clock = can_refresh, notifier, clock
        self.refresh_fn = refresh_fn or (lambda client_id, rt: oauth.refresh(client_id, rt, issuer=issuer))
        self._state = threading.Lock()      # guards the fields below; never held while waiting on the network
        self._refreshing = threading.Lock()  # one refresh at a time in this process
        self._rec: dict | None = None
        self._sig: tuple | None = None      # (inode, mtime_ns, size) of the file the record came from
        self._invalid: str | None = None    # terminal refresh error; cleared when a new file appears
        # refresher timing, attributes so tests can shorten them
        self.min_wait_s, self.idle_wait_s, self.max_wait_s = 5.0, 60.0, 3600.0
        self.backoff_s, self.max_backoff_s = 60.0, 900.0

    # ----------------------------------------------------------------------------------------- reading

    def _stat(self) -> tuple | None:
        try:
            st = os.stat(self.path)
        except OSError:
            return None
        return st.st_ino, st.st_mtime_ns, st.st_size

    def _reload(self) -> None:
        """Re-read the file when it changed (caller holds ``_state``)."""
        sig = self._stat()
        if sig is None:
            self._rec, self._sig, self._invalid = None, None, None
            return
        if sig == self._sig:
            return
        self._sig = sig
        self._invalid = None
        try:
            self._rec = oauth.load(self.path)
        except (OSError, ValueError) as e:
            self._rec = None
            self._invalid = f"credential file unreadable ({e.__class__.__name__})"

    def _usable(self) -> dict:
        """The current record, or NeedLogin (caller holds ``_state``)."""
        if self._invalid:
            raise NeedLogin(self._invalid)
        if self._rec is None:
            raise NeedLogin("no credential file")
        reason = _unusable(self._rec)
        if reason:
            raise NeedLogin(reason)
        return self._rec

    def _left(self, rec: dict) -> float:
        return _seconds(rec, "expires_at") - self.clock()

    def status(self) -> dict:
        """Non-secret state for health checks."""
        with self._state:
            self._reload()
            out: dict = {"refresh": self.can_refresh}
            if self._rec is None and not self._invalid:
                return {**out, "credentials": "missing"}
            try:
                rec = self._usable()
            except NeedLogin as e:
                return {**out, "credentials": "invalid", "reason": str(e)}
            return {**out, "credentials": "ok", "access_token_valid_s": int(self._left(rec))}

    def token(self, min_valid_s: float = REQUEST_MIN_VALID_S) -> str:
        """A usable access token, refreshed first when this process may refresh and it expires soon."""
        with self._state:
            self._reload()
            rec = self._usable()
            left = self._left(rec)
            if left >= min_valid_s or (not self.can_refresh and left > READER_MIN_VALID_S):
                return rec["access_token"]
        if not self.can_refresh:
            raise NeedLogin("access token expired and refreshing is off in this process")
        return self._refresh("before request", min_valid_s=min_valid_s)

    def force_refresh(self, rejected: str) -> str:
        """After the route rejected ``rejected`` with 401: a newer token from the file, or one refresh."""
        if not self.can_refresh:
            with self._state:
                self._reload()
                rec = self._usable()
                if rec["access_token"] != rejected and self._left(rec) > READER_MIN_VALID_S:
                    return rec["access_token"]
            raise NeedLogin("the route rejected the access token and refreshing is off in this process")
        return self._refresh("after 401", rejected=rejected)

    # -------------------------------------------------------------------------------------- refreshing

    def _refresh(self, reason: str, min_valid_s: float = REQUEST_MIN_VALID_S, rejected: str | None = None) -> str:
        lost = None
        try:
            with self._refreshing, file_lock(self.lock_path):
                with self._state:
                    self._reload()              # another process may have refreshed meanwhile
                    rec = self._usable()
                    left = self._left(rec)
                    if rejected is None and left >= min_valid_s:
                        return rec["access_token"]
                    if rejected is not None and rec["access_token"] != rejected and left > READER_MIN_VALID_S:
                        return rec["access_token"]
                    if not rec.get("refresh_token"):
                        raise NeedLogin("no refresh token in the credential file")
                    sig = self._sig
                try:
                    tokens = self.refresh_fn(rec["client_id"], rec["refresh_token"])
                except oauth.OAuthError as e:
                    if not e.needs_login:
                        raise
                    lost = f"refresh failed: {e.code}"
                    with self._state:
                        if self._sig == sig:      # not if a new file appeared during the request
                            self._invalid = lost
                    log.error("refresh failed (%s): a new sign-in is needed", e.code)
                    raise NeedLogin(lost) from None
                new = oauth.record(tokens, rec["client_id"], rec.get("ext_agent_host_id"), old=rec,
                                   now=self.clock())
                try:
                    oauth.save(self.path, new)
                except OSError as e:
                    # the old refresh token is spent: keep the new one in memory rather than lose the sign-in
                    with self._state:
                        self._rec = new
                    log.error("refresh ok (%s) but the credential file could not be written (%s); the new tokens "
                              "are kept in memory only, fix the file permissions", reason, e.__class__.__name__)
                    return new["access_token"]
                with self._state:
                    self._rec, self._sig, self._invalid = new, self._stat(), None
                log.info("refresh ok (%s): %s", reason, oauth.summary(new, now=self.clock()))
                return new["access_token"]
        finally:
            if lost:
                self.notify(lost)

    def notify(self, reason: str) -> None:
        """Tell someone the sign-in is lost (never raises)."""
        if self.notifier is None:
            return
        try:
            self.notifier(reason)
        except Exception as e:  # noqa: BLE001
            log.warning("notifier failed (%s)", e.__class__.__name__)

    def next_refresh_in(self) -> float:
        """Seconds until the refresher should look again."""
        with self._state:
            self._reload()
            try:
                rec = self._usable()
            except NeedLogin:
                return self.idle_wait_s
            due = _seconds(rec, "expires_at") - REFRESH_BEFORE_S
            earliest = _seconds(rec, "earliest_refresh_at")
            return min(self.max_wait_s, max(self.min_wait_s, max(due, earliest) - self.clock()))

    def refresh_due(self) -> bool:
        with self._state:
            self._reload()
            try:
                return self._left(self._usable()) < REFRESH_BEFORE_S
            except NeedLogin:
                return False

    def run_refresher(self, stop: threading.Event) -> None:
        """Background refresh until ``stop`` is set."""
        backoff = self.backoff_s
        while not stop.is_set():
            if stop.wait(self.next_refresh_in()):
                return
            try:
                if self.refresh_due():
                    self._refresh("schedule", min_valid_s=REFRESH_BEFORE_S)
                backoff = self.backoff_s
            except NeedLogin:
                continue
            except Exception as e:  # noqa: BLE001  network and server errors: keep the record, retry later
                log.warning("refresh error (%s), retry in %d s", e.__class__.__name__, int(backoff))
                if stop.wait(backoff):
                    return
                backoff = min(backoff * 2, self.max_backoff_s)


# ------------------------------------------------------------------------------------------------ refreshers

_refreshers: dict[str, tuple[threading.Thread, threading.Event]] = {}
_refreshers_lock = threading.Lock()


def start_refresher(creds: Credentials) -> bool:
    """Start the background refresher for this file unless one runs in this process already."""
    if not creds.can_refresh:
        return False
    key = os.path.realpath(creds.path)
    with _refreshers_lock:
        running = _refreshers.get(key)
        if running and running[0].is_alive():
            return False
        stop = threading.Event()
        t = threading.Thread(target=creds.run_refresher, args=(stop,), name="openai-siwc-refresh", daemon=True)
        _refreshers[key] = (t, stop)
        t.start()
    log.info("refresher started for %s", creds.path)
    return True


def stop_refreshers(timeout: float = 5) -> None:
    """Stop every refresher of this process (tests, clean shutdown)."""
    with _refreshers_lock:
        items = list(_refreshers.values())
        _refreshers.clear()
    for _, stop in items:
        stop.set()
    for t, _ in items:
        t.join(timeout)
