"""OAuth for ChatGPT plan usage through OpenAI's "Sign in with ChatGPT" flow for open-source and locally hosted apps.

Follows https://developers.openai.com/siwc/token-sharing-open-source and its pages "Registration and sign-in",
"Accounts and sessions", "Token reference" and "Errors and recovery":

- PKCE authorization at ``https://auth.openai.com/api/accounts/authorize`` with a loopback callback on 127.0.0.1;
  the first registration uses ``client_id=dynamic_agent_client`` and the callback returns the issued client ID;
- code exchange and refresh at ``/api/accounts/oauth/token`` (form-encoded, no client secret, ``resource`` set);
- ID-token validation: RS256 signature against the published JWKS, issuer, audience, expiry, nonce;
- a credential record written atomically with mode 0600. Access tokens live one hour, refresh tokens 30 days and
  rotate on every refresh, so refreshes must be serialized (see ``credentials.py``);
- sign-out revokes the refresh token at the ``revocation_endpoint`` of the OpenID configuration.

Standard library only. Never log a token or an authorization URL that carries an ``id_token_hint``; functions here
return or store tokens, callers log only what ``summary`` returns.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import hmac
import json
import os
import secrets
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from . import __version__

DEFAULT_ISSUER = "https://auth.openai.com"
AUTHORIZE_PATH = "/api/accounts/authorize"
TOKEN_PATH = "/api/accounts/oauth/token"  # noqa: S105  a URL path, not a secret
DISCOVERY_PATH = "/.well-known/openid-configuration"
RESOURCE = "https://api.openai.com/v1"
FIRST_CLIENT_ID = "dynamic_agent_client"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = "openid profile email offline_access resource.invoke " + PLAN_SCOPE
#: refresh errors that mean the refresh token is unusable ("Errors and recovery", "Refresh errors")
UNUSABLE_REFRESH = frozenset({"invalid_grant", "invalid_refresh_token", "token_expired", "refresh_token_expired",
                              "refresh_token_invalidated", "refresh_token_reused"})
USER_AGENT = f"litellm-openai-siwc/{__version__}"
MIN_RSA_BITS = 2048
CLOCK_LEEWAY_S = 60


class OAuthError(Exception):
    """An error answer of the authorization server (``status`` 0 when there was no HTTP answer)."""

    def __init__(self, status: int, code: str, message: str = ""):
        super().__init__(f"{status} {code} {message}".strip())
        self.status, self.code, self.message = status, code, message

    @property
    def needs_login(self) -> bool:
        """True when retrying cannot help: the refresh token is unusable or the client is misconfigured."""
        return self.code in UNUSABLE_REFRESH or self.code == "invalid_client"


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def b64url_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def pkce() -> tuple[str, str]:
    """A fresh (verifier, S256 challenge) pair."""
    verifier = b64url(secrets.token_bytes(48))
    return verifier, b64url(hashlib.sha256(verifier.encode()).digest())


def new_host_id() -> str:
    """A new opaque agent host ID (``urn:uuid:`` with a random UUIDv4, one of the documented formats)."""
    return f"urn:uuid:{uuid.uuid4()}"


def valid_host_id(value: str) -> bool:
    """One of the documented ``ext_agent_host_id`` formats."""
    if value.startswith("urn:uuid:"):
        try:
            return uuid.UUID(value[9:]).version == 4
        except ValueError:
            return False
    return value.startswith(("urn:ietf:params:oauth:jwk-thumbprint:", "did:key:")) and len(value) > 20


def authorize_url(client_id: str, host_id: str, redirect_uri: str, state: str, nonce: str, challenge: str,
                  agent_name: str | None = None, login_hint: str | None = None, id_token_hint: str | None = None,
                  issuer: str = DEFAULT_ISSUER) -> str:
    """URL for the system browser. ``agent_name`` is sent only on the first registration. A URL with an
    ``id_token_hint`` is sensitive: never log or print it."""
    q = {"client_id": client_id, "ext_agent_host_id": host_id, "response_type": "code",
         "redirect_uri": redirect_uri, "scope": SCOPES, "resource": RESOURCE, "state": state, "nonce": nonce,
         "code_challenge_method": "S256", "code_challenge": challenge}
    if client_id == FIRST_CLIENT_ID and agent_name:
        q["agent_name_hint"] = agent_name
    if login_hint:
        q["login_hint"] = login_hint
    if id_token_hint:
        q["id_token_hint"] = id_token_hint
    return issuer.rstrip("/") + AUTHORIZE_PATH + "?" + urllib.parse.urlencode(q, quote_via=urllib.parse.quote)


def _error_from(status: int, raw: bytes) -> OAuthError:
    try:
        body = json.loads(raw or b"{}")
    except ValueError:
        body = {}
    if not isinstance(body, dict):
        body = {}
    err = body.get("error")
    code = err.get("code") if isinstance(err, dict) else err
    desc = body.get("error_description") or (err.get("message") if isinstance(err, dict) else "") or ""
    return OAuthError(status, str(code or "http_error"), str(desc)[:200])


def _post_form(url: str, fields: dict, timeout: float = 30, expect_json: bool = True) -> dict:
    data = urllib.parse.urlencode(fields).encode()
    req = urllib.request.Request(url, data=data, method="POST", headers={
        "Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json", "User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        raise _error_from(e.code, e.read()) from None
    if not expect_json:
        return {}
    try:
        body = json.loads(raw)
    except ValueError:
        raise OAuthError(502, "invalid_response", "token endpoint answered without JSON") from None
    if not isinstance(body, dict):
        raise OAuthError(502, "invalid_response", "token endpoint answered without a JSON object")
    return body


def _check_tokens(tokens: dict) -> dict:
    if not isinstance(tokens.get("access_token"), str) or not tokens["access_token"]:
        raise OAuthError(502, "invalid_response", "token response without access_token")
    return tokens


def exchange_code(client_id: str, code: str, verifier: str, redirect_uri: str, issuer: str = DEFAULT_ISSUER,
                  timeout: float = 30) -> dict:
    """Authorization code -> token response (``access_token``, ``refresh_token``, ``id_token``, ...)."""
    return _check_tokens(_post_form(issuer.rstrip("/") + TOKEN_PATH, {
        "grant_type": "authorization_code", "client_id": client_id, "code": code, "code_verifier": verifier,
        "redirect_uri": redirect_uri, "resource": RESOURCE}, timeout))


def refresh(client_id: str, refresh_token: str, issuer: str = DEFAULT_ISSUER, timeout: float = 30) -> dict:
    """New access token and replacement refresh token; ``scope`` is omitted to keep the existing grant."""
    return _check_tokens(_post_form(issuer.rstrip("/") + TOKEN_PATH, {
        "grant_type": "refresh_token", "client_id": client_id, "refresh_token": refresh_token,
        "resource": RESOURCE}, timeout))


def get_json(url: str, timeout: float = 30) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.load(r)
    if not isinstance(body, dict):
        raise ValueError(f"{url}: not a JSON object")
    return body


def discovery(issuer: str = DEFAULT_ISSUER, timeout: float = 30) -> dict:
    """The OpenID configuration; its ``issuer`` must be the one asked for."""
    doc = get_json(issuer.rstrip("/") + DISCOVERY_PATH, timeout)
    if str(doc.get("issuer") or "").rstrip("/") != issuer.rstrip("/"):
        raise ValueError("OpenID configuration names another issuer")
    return doc


def revoke(client_id: str, refresh_token: str, issuer: str = DEFAULT_ISSUER, timeout: float = 30) -> None:
    """Revoke a refresh token at the revocation endpoint (an empty 200 is success, also for an invalid token)."""
    endpoint = discovery(issuer, timeout).get("revocation_endpoint")
    if not endpoint:
        raise OAuthError(0, "no_revocation_endpoint", "the OpenID configuration has no revocation_endpoint")
    _post_form(str(endpoint), {"token": refresh_token, "token_type_hint": "refresh_token", "client_id": client_id},
               timeout, expect_json=False)


# ---------------------------------------------------------------------------------------------------- ID token

_SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


def jwt_parts(token: str) -> tuple[dict, dict, bytes, bytes]:
    """(header, payload, signing input, signature) of a compact JWS, without verification. Raises ValueError."""
    try:
        h, p, s = token.split(".")
        header, payload = json.loads(b64url_decode(h)), json.loads(b64url_decode(p))
        signature = b64url_decode(s)
    except (ValueError, TypeError) as e:
        raise ValueError("malformed JWT") from e
    if not isinstance(header, dict) or not isinstance(payload, dict):
        raise ValueError("malformed JWT")
    return header, payload, f"{h}.{p}".encode(), signature


def rsa_pkcs1v15_sha256_verify(n: int, e: int, message: bytes, signature: bytes) -> bool:
    """RSASSA-PKCS1-v1_5 with SHA-256 (RFC 8017 8.2.2): rebuild the expected encoding and compare it."""
    k = (n.bit_length() + 7) // 8
    if len(signature) != k:
        return False
    s = int.from_bytes(signature, "big")
    if s >= n:
        return False
    encoded = pow(s, e, n).to_bytes(k, "big")
    t = _SHA256_DIGEST_INFO + hashlib.sha256(message).digest()
    if k < len(t) + 11:
        return False
    expected = b"\x00\x01" + b"\xff" * (k - len(t) - 3) + b"\x00" + t
    return hmac.compare_digest(encoded, expected)


def verify_signature(token: str, jwks: dict) -> None:
    """RS256 signature of a JWT against a JWKS. Raises ValueError."""
    header, _, signing_input, signature = jwt_parts(token)
    if header.get("alg") != "RS256":
        raise ValueError(f"unexpected ID-token algorithm {header.get('alg')!r}")
    keys = [k for k in jwks.get("keys") or [] if isinstance(k, dict) and k.get("kty") == "RSA"
            and k.get("use", "sig") == "sig" and k.get("alg", "RS256") == "RS256"]
    if header.get("kid") is not None:
        keys = [k for k in keys if k.get("kid") == header["kid"]]
    if not keys:
        raise ValueError("ID-token key not in the published JWKS")
    for key in keys:
        try:
            n = int.from_bytes(b64url_decode(key["n"]), "big")
            e = int.from_bytes(b64url_decode(key["e"]), "big")
        except (KeyError, ValueError, TypeError):
            continue
        if n.bit_length() < MIN_RSA_BITS or e < 3 or e % 2 == 0:
            continue
        if rsa_pkcs1v15_sha256_verify(n, e, signing_input, signature):
            return
    raise ValueError("ID-token signature not valid")


def validate_id_token(id_token: str, client_id: str, nonce: str, jwks: dict | None = None,
                      issuer: str = DEFAULT_ISSUER, now: float | None = None) -> dict:
    """Signature (JWKS from the discovery document unless given), issuer, audience = issued client ID (and ``azp``
    when several audiences), expiry, issue time, nonce and subject. Returns the claims; raises ValueError."""
    if jwks is None:
        uri = str(discovery(issuer).get("jwks_uri") or "")
        if not uri:
            raise ValueError("OpenID configuration without jwks_uri")
        jwks = get_json(uri)
    verify_signature(id_token, jwks)
    _, claims, _, _ = jwt_parts(id_token)
    now = time.time() if now is None else now
    if str(claims.get("iss") or "").rstrip("/") != issuer.rstrip("/"):
        raise ValueError("ID token from an unexpected issuer")
    aud = claims.get("aud")
    audiences = aud if isinstance(aud, list) else [aud]
    if client_id not in audiences:
        raise ValueError("ID token is not for this client")
    if len(audiences) > 1 and claims.get("azp") != client_id:
        raise ValueError("ID token authorized party is not this client")
    try:
        exp, iat = float(claims.get("exp", 0)), float(claims.get("iat", now))
    except (TypeError, ValueError):
        raise ValueError("ID token with invalid times") from None
    if exp < now - CLOCK_LEEWAY_S:
        raise ValueError("ID token expired")
    if iat > now + CLOCK_LEEWAY_S:
        raise ValueError("ID token issued in the future")
    if not hmac.compare_digest(str(claims.get("nonce") or ""), nonce):
        raise ValueError("nonce mismatch")
    if not claims.get("sub"):
        raise ValueError("ID token without subject")
    return claims


# ------------------------------------------------------------------------------------------------------ record

def _epoch(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def record(tokens: dict, client_id: str, host_id: str | None, claims: dict | None = None, old: dict | None = None,
           now: float | None = None) -> dict:
    """Credential record: the token response plus the issued client ID, the host ID, account facts from the ID token
    and ``expires_at`` / ``earliest_refresh_at`` as epoch seconds. After a refresh pass the previous record as
    ``old``: access token, expiry, scopes and the rotating refresh token are replaced together."""
    now = time.time() if now is None else now
    rec = dict(old or {})
    if claims:
        rec.update(email=claims.get("email"), issuer=claims.get("iss"), subject=claims.get("sub"))
    try:
        expires_in = int(tokens.get("expires_in") or 3600)
    except (TypeError, ValueError):
        expires_in = 3600
    rec.update(client_id=client_id, ext_agent_host_id=host_id, access_token=tokens["access_token"],
               token_type=tokens.get("token_type", "Bearer"), expires_in=expires_in, expires_at=now + expires_in,
               saved_at=datetime.datetime.fromtimestamp(now, datetime.UTC).isoformat(timespec="seconds"),
               earliest_refresh_at=_epoch(tokens.get("earliest_refresh_at")))
    if tokens.get("refresh_token"):
        rec["refresh_token"] = tokens["refresh_token"]
    if tokens.get("id_token"):
        rec["id_token"] = tokens["id_token"]
    if tokens.get("scope"):
        rec["scopes"] = sorted(str(tokens["scope"]).split())
    return rec


def signed_out(rec: dict) -> dict:
    """The record after a sign-out: tokens gone; client ID, host ID and account facts kept for the next sign-in."""
    keep = ("client_id", "ext_agent_host_id", "email", "issuer", "subject", "scopes")
    out = {k: rec[k] for k in keep if k in rec}
    out["signed_out_at"] = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    return out


def has_plan_scope(rec: dict) -> bool:
    """False only when the record lists its scopes and the plan scope is not among them."""
    scopes = rec.get("scopes")
    return scopes is None or PLAN_SCOPE in scopes


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        rec = json.load(f)
    if not isinstance(rec, dict):
        raise ValueError("credential file is not a JSON object")
    return rec


def save(path: str, rec: dict) -> None:
    """Atomic write (temporary file in the same directory, fsync, rename) with owner-only permissions."""
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix=".credentials-", dir=d)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(rec, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def summary(rec: dict, now: float | None = None) -> str:
    """One line without secrets, for logs and the CLI."""
    now = time.time() if now is None else now
    left = int((rec.get("expires_at") or 0) - now)
    if not rec.get("access_token"):
        access = "missing"
    else:
        access = f"valid {left} s" if left > 0 else "expired"
    return (f"client {rec.get('client_id')}, host {rec.get('ext_agent_host_id')}, access token {access}, "
            f"refresh token {'present' if rec.get('refresh_token') else 'missing'}, plan scope "
            f"{'yes' if PLAN_SCOPE in (rec.get('scopes') or []) else 'no'}")
