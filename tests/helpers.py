"""Test helpers: a scriptable fake of the route and the OAuth server on 127.0.0.1, an RSA test key in pure Python,
fakes for credentials and the ranker. No network, no LiteLLM."""

from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import shutil
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from litellm_openai_siwc import oauth
from litellm_openai_siwc.credentials import NeedLogin
from litellm_openai_siwc.tools import tool_text

# ------------------------------------------------------------------------------------------------- RSA test key

_SMALL_PRIMES = [p for p in range(3, 2000, 2) if all(p % d for d in range(3, int(p ** 0.5) + 1, 2))]
_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


def _probable_prime(n: int, rounds: int = 32) -> bool:
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for _ in range(rounds):
        x = pow(secrets.randbelow(n - 3) + 2, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _prime(bits: int) -> int:
    while True:
        c = secrets.randbits(bits) | (1 << (bits - 1)) | (1 << (bits - 2)) | 1
        if _probable_prime(c):
            return c


class RSAKey:
    """An RSA key for signing test ID tokens (RS256). Test use only."""

    def __init__(self, bits: int = 2048, e: int = 65537):
        while True:
            p, q = _prime(bits // 2), _prime(bits // 2)
            n, phi = p * q, (p - 1) * (q - 1)
            if p != q and n.bit_length() == bits and math.gcd(e, phi) == 1:
                self.n, self.e, self._d = n, e, pow(e, -1, phi)
                return

    def sign(self, message: bytes) -> bytes:
        k = (self.n.bit_length() + 7) // 8
        t = _DIGEST_INFO + hashlib.sha256(message).digest()
        em = b"\x00\x01" + b"\xff" * (k - len(t) - 3) + b"\x00" + t
        return pow(int.from_bytes(em, "big"), self._d, self.n).to_bytes(k, "big")

    def jwk(self, kid: str = "k1") -> dict:
        n = self.n.to_bytes((self.n.bit_length() + 7) // 8, "big")
        return {"kty": "RSA", "kid": kid, "use": "sig", "alg": "RS256", "n": oauth.b64url(n),
                "e": oauth.b64url(self.e.to_bytes(3, "big"))}

    def jwt(self, claims: dict, kid: str | None = "k1", alg: str = "RS256") -> str:
        header = {"alg": alg, "typ": "JWT"}
        if kid is not None:
            header["kid"] = kid
        h = oauth.b64url(json.dumps(header).encode())
        p = oauth.b64url(json.dumps(claims).encode())
        return f"{h}.{p}.{oauth.b64url(self.sign(f'{h}.{p}'.encode()))}"


_KEY: RSAKey | None = None
_KEY_LOCK = threading.Lock()


def signing_key() -> RSAKey:
    """One key per test run (generating takes about a second)."""
    global _KEY
    with _KEY_LOCK:
        if _KEY is None:
            _KEY = RSAKey()
        return _KEY


# -------------------------------------------------------------------------------------------- fake upstream

class FakeUpstream:
    """A scriptable fake of api.openai.com and auth.openai.com on 127.0.0.1.

    - ``POST /v1/responses``: answers with ``status`` (an error body when not 200) or streams ``events``; a callable
      ``events(body)`` decides per request. ``delay`` waits before the answer, ``pause`` after the first event;
    - ``GET /v1/models``: ``models``;
    - ``POST /api/accounts/oauth/token``: ``token_handler(fields) -> (status, json)``;
    - ``GET /.well-known/openid-configuration`` and ``/jwks``, ``POST /revoke``.
    Every request is recorded in ``requests`` as (method, path, headers, body).
    """

    def __init__(self):
        test = self
        self.requests: list[tuple[str, str, dict, object]] = []
        self.events: list | object = [
            {"type": "response.created", "response": {"id": "resp_1"}},
            {"type": "response.output_text.delta", "delta": "Hello"},
            {"type": "response.completed", "response": {"id": "resp_1", "output": [],
                                                       "usage": {"input_tokens": 5, "output_tokens": 1}}}]
        self.status, self.error_body = 200, b""
        self.statuses: list[int] = []        # consumed one per /v1/responses request before ``status``
        self.delay = self.pause = 0.0
        self.models = {"data": [{"id": "gpt-x", "visibility": "list", "display_name": "GPT X"},
                                {"id": "hidden", "visibility": "hide"}]}
        self.token_handler = lambda fields: (200, {"access_token": "at-new", "refresh_token": "rt-new",
                                                   "expires_in": 3600, "scope": oauth.SCOPES})
        self.jwks: dict = {"keys": []}
        self.revoked: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(self, status, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _read(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.headers.get("Content-Type", "").startswith("application/x-www-form-urlencoded"):
                    import urllib.parse
                    return {k: v[0] for k, v in urllib.parse.parse_qs(raw.decode()).items()}
                return json.loads(raw or b"{}")

            def do_GET(self):
                test.requests.append(("GET", self.path, dict(self.headers), None))
                base = f"http://127.0.0.1:{test.port}"
                if self.path == "/v1/models":
                    return self._send(200, test.models)
                if self.path == "/.well-known/openid-configuration":
                    return self._send(200, {"issuer": base, "jwks_uri": base + "/jwks",
                                            "revocation_endpoint": base + "/revoke"})
                if self.path == "/jwks":
                    return self._send(200, test.jwks)
                self._send(404, {"error": {"code": "not_found"}})

            def do_POST(self):
                body = self._read()
                test.requests.append(("POST", self.path, dict(self.headers), body))
                if self.path == "/api/accounts/oauth/token":
                    status, js = test.token_handler(body)
                    return self._send(status, js)
                if self.path == "/revoke":
                    test.revoked.append(body)
                    return self._send(200, b"")
                if self.path != "/v1/responses":
                    return self._send(404, {"error": {"code": "not_found"}})
                time.sleep(test.delay)
                status = test.statuses.pop(0) if test.statuses else test.status
                if status != 200:
                    return self._send(status, test.error_body or {"error": {"code": "x"}})
                events = test.events(body) if callable(test.events) else test.events
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for i, ev in enumerate(events):
                        line = ev if isinstance(ev, bytes) else b"data: " + json.dumps(ev).encode() + b"\n\n"
                        self.wfile.write(line)
                        self.wfile.flush()
                        if i == 0 and test.pause:
                            time.sleep(test.pause)
                except OSError:
                    pass
                self.close_connection = True

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_port
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)
        self.thread.start()

    def responses_bodies(self) -> list[dict]:
        return [b for m, p, _, b in self.requests if m == "POST" and p == "/v1/responses"]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


# ------------------------------------------------------------------------------------------------------ fakes

class FakeCreds:
    """Stands in for Credentials: a fixed token, or NeedLogin."""

    can_refresh = False
    path = "/nonexistent/credentials.json"

    def __init__(self, fail: str | None = None, token: str = "fake-token"):
        self.fail, self._token, self.notices, self.forced = fail, token, [], []

    def token(self, min_valid_s=120):
        if self.fail:
            raise NeedLogin(self.fail)
        return self._token

    def force_refresh(self, rejected):
        self.forced.append(rejected)
        self._token = "fake-token-2"
        return self._token

    def notify(self, reason):
        self.notices.append(reason)

    def status(self):
        return {"credentials": "invalid" if self.fail else "ok", "refresh": False}


class WordRanker:
    """Ranks by shared words instead of embeddings."""

    def __init__(self):
        self.queries: list[str] = []

    def rank(self, query, tools, k):
        self.queries.append(query)
        words = set(query.lower().split())
        return sorted(tools, key=lambda t: -len(words & set(tool_text(t).lower().replace(":", " ").split())))[:k]


class TempDir:
    def __init__(self):
        self.path = tempfile.mkdtemp(prefix="siwc-test-")

    def join(self, *parts: str) -> str:
        return os.path.join(self.path, *parts)

    def write_json(self, name: str, obj) -> str:
        path = self.join(name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f)
        return path

    def cleanup(self) -> None:
        shutil.rmtree(self.path, ignore_errors=True)


def credential_record(expires_in: int = 3600, access: str = "at-old", refresh: str = "rt-old",
                      scope: str = "openid offline_access chatgpt.tokens.use.direct", **extra) -> dict:
    rec = oauth.record({"access_token": access, "refresh_token": refresh, "expires_in": expires_in, "scope": scope},
                       "oaiapp_test", "urn:uuid:5f0c6c1e-8a77-4c1e-9d55-3c2f0f2b7e11")
    rec.update(extra)
    return rec
