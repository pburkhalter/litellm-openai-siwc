"""Sign in with ChatGPT and write the credential file (or show it, or sign out).

    python -m litellm_openai_siwc.login [--out FILE] [--config FILE] [--host-id ID] [--port 1455] [--no-browser]
    python -m litellm_openai_siwc.login --status [--out FILE]
    python -m litellm_openai_siwc.login --logout [--out FILE]

Run it where a browser can reach ``http://127.0.0.1:<port>/auth/callback`` (your laptop). For a server, sign in
on the laptop with the server's host ID (``--host-id`` or ``host_id`` in the config) and copy the file to the
server over a secure channel (OpenAI's "Self-hosted VMs" page); the server refreshes it from then on.

1. host ID: ``--host-id``, else ``host_id`` of the config, else the one in the existing credential file, else a new
   ``urn:uuid:`` (printed: keep it in the config so later sign-ins keep the same host);
   client ID: ``--client-id``, else ``client_id`` of the config, else the existing file, else a new registration
   (``dynamic_agent_client``; the callback returns the issued ID, which is stored in the file);
2. the browser opens auth.openai.com (PKCE, state, nonce); the callback is checked (state first);
3. the code is exchanged, the ID token validated (signature, issuer, audience, nonce, expiry), the account compared
   with the existing file (``--replace-account`` to switch accounts), the plan scope checked;
4. the record is written atomically with mode 0600 under the refresh lock, and the account's models are listed.

Only non-secret facts are printed: account e-mail, client ID, host ID, scopes, model slugs.
"""

from __future__ import annotations

import argparse
import hmac
import html
import json
import os
import secrets
import sys
import threading
import urllib.parse
import urllib.request
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer

from . import oauth
from ._log import setup_logging
from .config import ConfigError, load_config
from .credentials import save_locked

DEFAULT_APP_NAME = "LiteLLM (litellm-openai-siwc)"
CALLBACK_PATH = "/auth/callback"
WAIT_S = 600


class _CallbackServer(HTTPServer):
    result: dict | None = None
    done: threading.Event


class _Callback(BaseHTTPRequestHandler):
    server: _CallbackServer

    def log_message(self, *a):  # the query string holds the authorization code
        pass

    def do_GET(self):
        u = urllib.parse.urlsplit(self.path)
        if u.path != CALLBACK_PATH or self.server.done.is_set():
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        result = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        ok = "code" in result
        text = ("Sign-in received. You can close this window." if ok else
                "Sign-in not completed: " + html.escape(result.get("error", "unknown")))
        body = ("<!doctype html><title>Sign in with ChatGPT</title>"
                f"<p style='font-family:sans-serif'>{text}</p>").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
        self.server.result = result
        self.server.done.set()


def list_models(api_base: str, token: str) -> list[tuple[str, str]]:
    req = urllib.request.Request(api_base.rstrip("/") + "/models", headers={
        "Authorization": f"Bearer {token}", "Accept": "application/json", "User-Agent": oauth.USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as r:
        js = json.load(r)
    items = js.get("models") if isinstance(js, dict) and "models" in js else (js.get("data") or [])
    return [(m.get("slug") or m.get("id"), m.get("display_name") or "") for m in items
            if isinstance(m, dict) and m.get("visibility", "list") == "list"]


def _existing(path: str) -> dict:
    try:
        return oauth.load(path)
    except (OSError, ValueError):
        return {}


def sign_in(out: str, *, host_id: str | None, client_id: str | None, issuer: str, api_base: str, port: int = 1455,
            app_name: str = DEFAULT_APP_NAME, replace_account: bool = False,
            open_browser: Callable[[str], object] | None = None, wait_s: float = WAIT_S,
            print_fn: Callable[[str], None] = print) -> int:
    """The whole sign-in; returns the exit code. ``open_browser(url)`` is ``webbrowser.open`` unless given."""
    def err(msg: str) -> None:
        print(msg, file=sys.stderr)

    old = _existing(out)
    if old and host_id and old.get("ext_agent_host_id") and old["ext_agent_host_id"] != host_id:
        err(f"Note: {out} was written for host {old['ext_agent_host_id']}; signing in for host {host_id}.")
    new_host = False
    if not host_id:
        host_id = old.get("ext_agent_host_id")
    if not host_id:
        host_id, new_host = oauth.new_host_id(), True
    if not oauth.valid_host_id(host_id):
        err(f"Invalid host ID {host_id!r}: expected urn:uuid:<uuid4>, urn:ietf:params:oauth:jwk-thumbprint:… or "
            "did:key:…")
        return 2
    client_id = client_id or old.get("client_id") or oauth.FIRST_CLIENT_ID
    first = client_id == oauth.FIRST_CLIENT_ID

    srv = _CallbackServer(("127.0.0.1", port), _Callback)
    srv.done = threading.Event()
    redirect = f"http://127.0.0.1:{srv.server_port}{CALLBACK_PATH}"
    state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
    verifier, challenge = oauth.pkce()
    # login_hint (the saved e-mail) only; an id_token_hint would make the printed URL a secret
    url = oauth.authorize_url(client_id, host_id, redirect, state, nonce, challenge,
                              agent_name=app_name if first else None, login_hint=old.get("email"), issuer=issuer)
    threading.Thread(target=srv.serve_forever, name="callback", daemon=True).start()
    try:
        if new_host:
            print_fn(f"New host ID {host_id} (not secret). Keep it as host_id in your config so later sign-ins and "
                     "the server keep the same host.")
        print_fn(f"First sign-in: a new registration named {app_name!r}." if first else
                 f"Signing in again with the registration {client_id}.")
        print_fn("In the browser: sign in with your ChatGPT account and allow ChatGPT plan usage.")
        print_fn(f"If no browser opens, open this address:\n  {url}\n")
        (open_browser or webbrowser.open)(url)
        if not srv.done.wait(wait_s):
            err(f"No answer from the browser within {int(wait_s)} s; cancelled.")
            return 1
    finally:
        srv.shutdown()
        srv.server_close()
    res = srv.result or {}
    if not hmac.compare_digest(str(res.get("state") or ""), state):
        err("The callback carried a wrong state; cancelled.")
        return 1
    if res.get("error"):
        err(f"Sign-in denied or cancelled ({res['error']}).")
        return 1
    issued = res.get("client_id") if first else client_id
    if not issued or issued == oauth.FIRST_CLIENT_ID:
        err("The callback did not return an issued client ID; the registration is incomplete. Try again.")
        return 1
    if not first and res.get("client_id") and res["client_id"] != client_id:
        err("The callback returned a different client ID than the saved registration; cancelled.")
        return 1
    try:
        tokens = oauth.exchange_code(issued, res["code"], verifier, redirect, issuer=issuer)
        if not tokens.get("id_token"):
            raise ValueError("token response without id_token")
        claims = oauth.validate_id_token(tokens["id_token"], issued, nonce, issuer=issuer)
    except oauth.OAuthError as e:
        err(f"Code exchange failed ({e.code}); start the sign-in again.")
        return 1
    except (ValueError, KeyError, OSError) as e:
        err(f"ID-token check failed: {e}")
        return 1
    if old.get("subject") and old["subject"] != claims.get("sub") and not replace_account:
        err(f"This is a different account than the one in {out}; nothing written. Use another --out file, or "
            "--replace-account to replace it.")
        return 1
    scopes = str(tokens.get("scope") or "").split()
    rec = oauth.record(tokens, issued, host_id, claims=claims)
    old_umask = os.umask(0o077)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        save_locked(out, rec)
    finally:
        os.umask(old_umask)
    print_fn(f"Signed in as {claims.get('email') or claims.get('sub')}.")
    print_fn(f"Client ID (not secret): {issued}")
    print_fn(f"Host ID (not secret): {host_id}")
    print_fn(f"Scopes: {' '.join(sorted(scopes))}")
    print_fn(f"Credentials written to {out} (mode 0600).")
    if oauth.PLAN_SCOPE not in scopes:
        err("Signed in, but ChatGPT plan usage was not granted (scope chatgpt.tokens.use.direct missing); requests "
            "will be refused. Sign in again and allow plan usage.")
        return 3
    try:
        models = list_models(api_base, rec["access_token"])
        print_fn("Models of the account (slug - name):")
        for slug, name in models:
            print_fn(f"  {slug} - {name}")
    except Exception as e:  # noqa: BLE001  the sign-in itself worked
        print_fn(f"Model list not available ({e.__class__.__name__}).")
    return 0


def status(out: str, print_fn: Callable[[str], None] = print) -> int:
    rec = _existing(out)
    if not rec:
        print(f"No readable credential file at {out}.", file=sys.stderr)
        return 1
    print_fn(f"{out}: account {rec.get('email') or rec.get('subject') or '?'}; {oauth.summary(rec)}")
    return 0 if rec.get("access_token") and oauth.PLAN_SCOPE in (rec.get("scopes") or []) else 1


def logout(out: str, issuer: str, print_fn: Callable[[str], None] = print) -> int:
    """Revoke the refresh token, then keep only client ID, host ID and account facts in the file."""
    rec = _existing(out)
    if not rec:
        print(f"No readable credential file at {out}.", file=sys.stderr)
        return 1
    code = 0
    if rec.get("refresh_token") and rec.get("client_id"):
        try:
            oauth.revoke(rec["client_id"], rec["refresh_token"], issuer=issuer)
            print_fn("Refresh token revoked.")
        except (oauth.OAuthError, OSError, ValueError) as e:
            print(f"Revocation not confirmed ({getattr(e, 'code', e.__class__.__name__)}); the local tokens are "
                  "removed anyway. Disconnect the app in ChatGPT settings to be sure.", file=sys.stderr)
            code = 1
    save_locked(out, oauth.signed_out(rec))
    print_fn(f"Signed out; {out} keeps the client ID and host ID for the next sign-in.")
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m litellm_openai_siwc.login",
                                 description="Sign in with ChatGPT for litellm-openai-siwc.")
    ap.add_argument("--config", help="config file (default: OPENAI_SIWC_CONFIG); gives credentials, host_id, "
                                     "client_id")
    ap.add_argument("--out", help="credential file (default: credentials of the config)")
    ap.add_argument("--host-id", help="agent host ID of the machine that will use the credentials")
    ap.add_argument("--client-id", help="issued client ID of an existing registration")
    ap.add_argument("--app-name", default=DEFAULT_APP_NAME, help="name shown at the first registration")
    ap.add_argument("--port", type=int, default=1455, help="loopback callback port (default 1455; 0 = any)")
    ap.add_argument("--no-browser", action="store_true", help="only print the URL")
    ap.add_argument("--replace-account", action="store_true", help="allow replacing a file of another account")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="show the credential file (no secrets) and exit")
    mode.add_argument("--logout", action="store_true", help="revoke the refresh token and remove the tokens")
    a = ap.parse_args(argv)
    setup_logging()
    try:
        cfg = load_config(a.config)
    except ConfigError as e:
        print(f"Configuration error: {e}", file=sys.stderr)
        return 2
    out = os.path.abspath(a.out) if a.out else cfg.credentials
    if a.status:
        return status(out)
    if a.logout:
        return logout(out, cfg.auth_base)
    try:
        return sign_in(out, host_id=a.host_id or cfg.host_id, client_id=a.client_id or cfg.client_id,
                       issuer=cfg.auth_base, api_base=cfg.api_base, port=a.port, app_name=a.app_name,
                       replace_account=a.replace_account,
                       open_browser=(lambda url: None) if a.no_browser else None)
    except OSError as e:
        print(f"Sign-in failed: {e.strerror or e.__class__.__name__} (is port {a.port} free?)", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
