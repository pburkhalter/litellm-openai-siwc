"""The login CLI end to end against a fake auth server: a fake browser follows the redirect to the callback."""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import threading
import time
import unittest
import urllib.parse
import urllib.request
from contextlib import redirect_stderr

from litellm_openai_siwc import login, oauth
from tests.helpers import FakeUpstream, TempDir, credential_record, signing_key


class LoginCase(unittest.TestCase):
    def setUp(self):
        self.up = FakeUpstream()
        self.addCleanup(self.up.close)
        self.d = TempDir()
        self.addCleanup(self.d.cleanup)
        self.out = self.d.join("sub", "credentials.json")
        self.key = signing_key()
        self.up.jwks = {"keys": [self.key.jwk("k1")]}
        self.urls: list[dict] = []
        self.callback: dict = {}            # overrides for the callback query
        self.claims: dict = {"sub": "user-1", "email": "user@example.org"}
        self.scope = oauth.SCOPES
        self.printed: list[str] = []
        self.up.token_handler = self.tokens

    def tokens(self, fields):
        if fields.get("grant_type") != "authorization_code":
            return 400, {"error": "unsupported_grant_type"}
        nonce = self.urls[-1]["nonce"]
        claims = {"iss": self.up.base, "aud": fields["client_id"], "exp": time.time() + 600, "iat": time.time(),
                  "nonce": nonce, **self.claims}
        return 200, {"access_token": "at-login", "refresh_token": "rt-login", "id_token": self.key.jwt(claims),
                     "expires_in": 3600, "scope": self.scope, "token_type": "Bearer"}

    def browser(self, url):
        q = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).items()}
        self.urls.append(q)
        answer = {"code": "code-1", "state": q["state"]}
        if q["client_id"] == oauth.FIRST_CLIENT_ID:
            answer["client_id"] = "oaiapp_issued"
        answer.update(self.callback)
        answer = {k: v for k, v in answer.items() if v is not None}

        def go():
            target = q["redirect_uri"] + "?" + urllib.parse.urlencode(answer)
            with urllib.request.urlopen(target, timeout=5) as r:
                r.read()
        threading.Thread(target=go, daemon=True).start()

    def sign_in(self, **kw):
        args = {"host_id": None, "client_id": None, "issuer": self.up.base, "api_base": self.up.base + "/v1",
                "port": 0, "open_browser": self.browser, "wait_s": 5, "print_fn": self.printed.append}
        args.update(kw)
        err = io.StringIO()
        with redirect_stderr(err):
            code = login.sign_in(self.out, **args)
        self.stderr = err.getvalue()
        return code


class FirstSignIn(LoginCase):
    def test_new_registration(self):
        self.assertEqual(self.sign_in(app_name="Test App"), 0, self.stderr)
        q = self.urls[0]
        self.assertEqual((q["client_id"], q["agent_name_hint"], q["scope"], q["resource"]),
                         (oauth.FIRST_CLIENT_ID, "Test App", oauth.SCOPES, oauth.RESOURCE))
        self.assertTrue(q["redirect_uri"].startswith("http://127.0.0.1:"))
        self.assertTrue(oauth.valid_host_id(q["ext_agent_host_id"]))
        self.assertNotIn("login_hint", q)
        rec = oauth.load(self.out)
        self.assertEqual((rec["client_id"], rec["ext_agent_host_id"], rec["email"], rec["subject"], rec["access_token"],
                          rec["refresh_token"]),
                         ("oaiapp_issued", q["ext_agent_host_id"], "user@example.org", "user-1", "at-login",
                          "rt-login"))
        self.assertEqual(stat.S_IMODE(os.stat(self.out).st_mode), 0o600)
        exchange = [b for m, p, _, b in self.up.requests if p == oauth.TOKEN_PATH][0]
        self.assertEqual(exchange["client_id"], "oaiapp_issued")
        self.assertEqual(oauth.b64url(hashlib.sha256(exchange["code_verifier"].encode()).digest()),
                         q["code_challenge"])
        printed = "\n".join(self.printed)
        self.assertIn("New host ID", printed)
        self.assertIn("oaiapp_issued", printed)
        self.assertIn("gpt-x - GPT X", printed)
        self.assertNotIn("hidden", printed)
        for secret in ("at-login", "rt-login", exchange["code_verifier"]):
            self.assertNotIn(secret, printed + self.stderr)

    def test_configured_host_id_is_used(self):
        host = oauth.new_host_id()
        self.assertEqual(self.sign_in(host_id=host), 0)
        self.assertEqual(oauth.load(self.out)["ext_agent_host_id"], host)
        self.assertNotIn("New host ID", "\n".join(self.printed))
        self.assertEqual(self.sign_in(host_id="laptop"), 2)

    def test_refusals(self):
        cases = [({"state": "forged"}, "wrong state"), ({"error": "access_denied", "code": None}, "denied"),
                 ({"client_id": None}, "issued client ID")]
        for callback, msg in cases:
            self.callback = callback
            with self.subTest(msg):
                self.assertEqual(self.sign_in(), 1)
                self.assertIn(msg, self.stderr)
                self.assertFalse(os.path.exists(self.out))

    def test_failed_exchange_or_id_token(self):
        self.up.token_handler = lambda fields: (400, {"error": "invalid_grant"})
        self.assertEqual(self.sign_in(), 1)
        self.assertIn("invalid_grant", self.stderr)
        self.up.token_handler = self.tokens
        self.claims = {"sub": "user-1", "nonce": "other"}
        self.assertEqual(self.sign_in(), 1)
        self.assertIn("nonce", self.stderr)
        self.assertFalse(os.path.exists(self.out))

    def test_plan_scope_missing_keeps_the_registration(self):
        self.scope = "openid profile email offline_access"
        self.assertEqual(self.sign_in(), 3)
        self.assertIn("plan usage was not granted", self.stderr)
        self.assertEqual(oauth.load(self.out)["client_id"], "oaiapp_issued")     # the next sign-in reuses it

    def test_no_callback_in_time(self):
        self.assertEqual(self.sign_in(open_browser=lambda url: None, wait_s=0.2), 1)
        self.assertIn("No answer", self.stderr)


class SignInAgain(LoginCase):
    def setUp(self):
        super().setUp()
        os.makedirs(os.path.dirname(self.out))
        self.old = credential_record(subject="user-1", email="user@example.org")
        oauth.save(self.out, self.old)

    def test_reuses_client_host_and_account(self):
        self.assertEqual(self.sign_in(), 0, self.stderr)
        q = self.urls[0]
        self.assertEqual((q["client_id"], q["ext_agent_host_id"], q["login_hint"]),
                         ("oaiapp_test", self.old["ext_agent_host_id"], "user@example.org"))
        self.assertNotIn("agent_name_hint", q)
        self.assertNotIn("id_token_hint", q)                 # it would make the printed URL a secret
        self.assertEqual(oauth.load(self.out)["access_token"], "at-login")

    def test_a_different_client_id_in_the_callback_is_refused(self):
        self.callback = {"client_id": "oaiapp_other"}
        self.assertEqual(self.sign_in(), 1)
        self.assertEqual(oauth.load(self.out)["access_token"], "at-old")

    def test_another_account_needs_replace_account(self):
        self.claims = {"sub": "user-2", "email": "other@example.org"}
        self.assertEqual(self.sign_in(), 1)
        self.assertIn("different account", self.stderr)
        self.assertEqual(oauth.load(self.out)["access_token"], "at-old")
        self.assertEqual(self.sign_in(replace_account=True), 0)
        self.assertEqual(oauth.load(self.out)["subject"], "user-2")


class StatusAndLogout(LoginCase):
    def test_status_and_logout(self):
        os.makedirs(os.path.dirname(self.out))
        oauth.save(self.out, credential_record(email="user@example.org"))
        self.assertEqual(login.status(self.out, self.printed.append), 0)
        self.assertIn("plan scope yes", self.printed[-1])
        self.assertNotIn("at-old", self.printed[-1])
        self.assertEqual(login.logout(self.out, self.up.base, self.printed.append), 0)
        self.assertEqual(self.up.revoked[0]["token"], "rt-old")
        rec = oauth.load(self.out)
        self.assertNotIn("access_token", rec)
        self.assertNotIn("refresh_token", rec)
        self.assertEqual(rec["client_id"], "oaiapp_test")
        with redirect_stderr(io.StringIO()):
            self.assertEqual(login.status(self.out, self.printed.append), 1)

    def test_logout_without_confirmed_revocation(self):
        os.makedirs(os.path.dirname(self.out))
        oauth.save(self.out, credential_record())
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(login.logout(self.out, self.up.base.replace("127.0.0.1", "localhost"),
                                          self.printed.append), 1)
        self.assertIn("not confirmed", err.getvalue())
        self.assertNotIn("refresh_token", oauth.load(self.out))

    def test_main(self):
        cfg = self.d.write_json("c.json", {"credentials": "nothing-here.json"})
        with redirect_stderr(io.StringIO()):
            self.assertEqual(login.main(["--config", cfg, "--status"]), 1)
            self.assertEqual(login.main(["--config", cfg, "--logout"]), 1)
            self.assertEqual(login.main(["--config", self.d.write_json("bad.json", {"x": 1})]), 2)


class Callback(unittest.TestCase):
    def test_other_paths_are_404(self):
        srv = login._CallbackServer(("127.0.0.1", 0), login._Callback)
        srv.done = threading.Event()
        threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        base = f"http://127.0.0.1:{srv.server_port}"
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/favicon.ico", timeout=5)
        self.assertEqual(e.exception.code, 404)
        with urllib.request.urlopen(base + login.CALLBACK_PATH + "?error=access_denied&state=s", timeout=5) as r:
            self.assertIn(b"not completed", r.read())
        self.assertEqual(srv.result, {"error": "access_denied", "state": "s"})
        with self.assertRaises(urllib.error.HTTPError):       # only the first callback counts
            urllib.request.urlopen(base + login.CALLBACK_PATH + "?code=x&state=s", timeout=5)
        self.assertEqual(json.dumps(srv.result), json.dumps({"error": "access_denied", "state": "s"}))


if __name__ == "__main__":
    unittest.main()
