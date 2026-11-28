"""OAuth helpers: PKCE and the authorize URL, token endpoint calls, ID-token validation, the credential record."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import time
import unittest
import urllib.parse

from litellm_openai_siwc import oauth
from tests.helpers import FakeUpstream, RSAKey, TempDir, signing_key

HOST = "urn:uuid:5f0c6c1e-8a77-4c1e-9d55-3c2f0f2b7e11"


class AuthorizeUrl(unittest.TestCase):
    def test_pkce_and_first_registration(self):
        v, ch = oauth.pkce()
        self.assertEqual(ch, oauth.b64url(hashlib.sha256(v.encode()).digest()))
        self.assertGreaterEqual(len(v), 43)
        u = oauth.authorize_url(oauth.FIRST_CLIENT_ID, HOST, "http://127.0.0.1:1455/auth/callback", "st", "no", ch,
                                agent_name="My App")
        parts = urllib.parse.urlsplit(u)
        q = urllib.parse.parse_qs(parts.query)
        self.assertEqual(f"{parts.scheme}://{parts.netloc}{parts.path}", oauth.DEFAULT_ISSUER + oauth.AUTHORIZE_PATH)
        self.assertEqual(q["scope"], [oauth.SCOPES])
        self.assertEqual((q["agent_name_hint"], q["resource"], q["code_challenge_method"], q["ext_agent_host_id"],
                          q["response_type"], q["client_id"]),
                         (["My App"], [oauth.RESOURCE], ["S256"], [HOST], ["code"], [oauth.FIRST_CLIENT_ID]))
        self.assertNotIn("+", parts.query)    # spaces as %20

    def test_returning_user(self):
        u = oauth.authorize_url("oaiapp_1", HOST, "http://127.0.0.1:1455/auth/callback", "st", "no", "ch",
                                agent_name="ignored", login_hint="a@example.org", id_token_hint="tok",
                                issuer="http://127.0.0.1:9/")
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(u).query)
        self.assertNotIn("agent_name_hint", q)
        self.assertEqual((q["login_hint"], q["id_token_hint"]), (["a@example.org"], ["tok"]))
        self.assertTrue(u.startswith("http://127.0.0.1:9" + oauth.AUTHORIZE_PATH + "?"))

    def test_host_ids(self):
        self.assertTrue(oauth.valid_host_id(oauth.new_host_id()))
        self.assertTrue(oauth.valid_host_id("urn:ietf:params:oauth:jwk-thumbprint:sha-256:abcdefgh"))
        self.assertTrue(oauth.valid_host_id("did:key:z6Mk" + "x" * 44))
        for bad in ("urn:uuid:not-a-uuid", "urn:uuid:00000000-0000-1000-8000-000000000000", "me@example.org", ""):
            self.assertFalse(oauth.valid_host_id(bad), bad)


class Record(unittest.TestCase):
    def test_record_and_refresh_record(self):
        r = oauth.record({"access_token": "a", "refresh_token": "r", "id_token": "i", "expires_in": 3600,
                          "scope": "b a", "earliest_refresh_at": 100}, "c", "h",
                         claims={"sub": "s", "email": "e", "iss": oauth.DEFAULT_ISSUER}, now=1000)
        self.assertEqual((r["expires_at"], r["scopes"], r["subject"], r["earliest_refresh_at"], r["token_type"]),
                         (4600, ["a", "b"], "s", 100.0, "Bearer"))
        r2 = oauth.record({"access_token": "a2", "refresh_token": "r2", "expires_in": "bad",
                           "earliest_refresh_at": "2026-01-01T00:00:00Z"}, "c", "h", old=r, now=2000)
        self.assertEqual((r2["access_token"], r2["refresh_token"], r2["id_token"], r2["scopes"], r2["subject"]),
                         ("a2", "r2", "i", ["a", "b"], "s"))            # kept from the old record
        self.assertEqual(r2["expires_at"], 5600)
        self.assertEqual(r2["earliest_refresh_at"], 1767225600.0)
        r3 = oauth.record({"access_token": "a3", "earliest_refresh_at": "never"}, "c", "h", old=r2, now=3000)
        self.assertEqual((r3["refresh_token"], r3["earliest_refresh_at"]), ("r2", None))

    def test_summary_has_no_secrets(self):
        r = oauth.record({"access_token": "SECRET-A", "refresh_token": "SECRET-R", "id_token": "SECRET-I",
                          "scope": "openid " + oauth.PLAN_SCOPE}, "oaiapp_1", HOST, now=time.time())
        s = oauth.summary(r)
        self.assertNotIn("SECRET", s)
        self.assertIn("plan scope yes", s)
        self.assertIn("refresh token present", s)
        self.assertIn("access token missing", oauth.summary({}))
        self.assertIn("expired", oauth.summary({**r, "expires_at": 1}))

    def test_signed_out_and_plan_scope(self):
        r = oauth.record({"access_token": "a", "refresh_token": "r", "id_token": "i", "scope": "openid"}, "c", "h",
                         claims={"sub": "s", "email": "e"})
        out = oauth.signed_out(r)
        self.assertEqual(sorted(k for k in out if k != "signed_out_at"),
                         ["client_id", "email", "ext_agent_host_id", "issuer", "scopes", "subject"])
        self.assertFalse(oauth.has_plan_scope(r))
        self.assertTrue(oauth.has_plan_scope({"access_token": "a"}))   # scopes unknown: not refused

    def test_save_is_atomic_and_owner_only(self):
        d = TempDir()
        self.addCleanup(d.cleanup)
        path = d.join("c.json")
        oauth.save(path, {"a": 1})
        oauth.save(path, {"a": 2})
        self.assertEqual(oauth.load(path), {"a": 2})
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        self.assertEqual(sorted(os.listdir(d.path)), ["c.json"])        # no temporary file left
        with self.assertRaises(TypeError):
            oauth.save(path, {"a": object()})
        self.assertEqual(sorted(os.listdir(d.path)), ["c.json"])
        self.assertEqual(oauth.load(path), {"a": 2})
        with open(path, "w") as f:
            f.write("[1]")
        with self.assertRaises(ValueError):
            oauth.load(path)


class Signature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = signing_key()
        cls.claims = {"iss": oauth.DEFAULT_ISSUER, "aud": "oaiapp_1", "exp": time.time() + 600, "iat": time.time(),
                      "nonce": "n1", "sub": "s1"}

    def test_valid_and_invalid_signatures(self):
        jwks = {"keys": [self.key.jwk("k1")]}
        oauth.verify_signature(self.key.jwt(self.claims), jwks)
        oauth.verify_signature(self.key.jwt(self.claims, kid=None), jwks)    # no kid: try the RSA keys
        token = self.key.jwt(self.claims)
        h, p, s = token.split(".")
        too_big = oauth.b64url(b"\xff" * 256)
        tampered = f"{h}.{oauth.b64url(json.dumps({**self.claims, 'sub': 'x'}).encode())}.{s}"
        cases = {
            "tampered payload": (tampered, jwks),
            "unknown kid": (self.key.jwt(self.claims, kid="other"), jwks),
            "alg none": (self.key.jwt(self.claims, alg="none"), jwks),
            "alg HS256": (self.key.jwt(self.claims, alg="HS256"), jwks),
            "empty JWKS": (token, {"keys": []}),
            "enc key": (token, {"keys": [{**self.key.jwk("k1"), "use": "enc"}]}),
            "short signature": (f"{h}.{p}.{oauth.b64url(b'x' * 10)}", jwks),
            "signature >= n": (f"{h}.{p}.{too_big}", jwks),
            "malformed": ("a.b", jwks),
            "not base64 json": ("a.b.c", jwks),
        }
        for name, (tok, keys) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                oauth.verify_signature(tok, keys)

    def test_weak_keys_are_refused(self):
        weak = RSAKey(bits=1024)
        with self.assertRaises(ValueError):
            oauth.verify_signature(weak.jwt(self.claims), {"keys": [weak.jwk("k1")]})

    def test_claims(self):
        jwks = {"keys": [self.key.jwk("k1")]}
        self.assertEqual(oauth.validate_id_token(self.key.jwt(self.claims), "oaiapp_1", "n1", jwks)["sub"], "s1")
        ok_multi = {**self.claims, "aud": ["oaiapp_1", "other"], "azp": "oaiapp_1"}
        self.assertEqual(oauth.validate_id_token(self.key.jwt(ok_multi), "oaiapp_1", "n1", jwks)["sub"], "s1")
        slash = {**self.claims, "iss": oauth.DEFAULT_ISSUER + "/"}
        oauth.validate_id_token(self.key.jwt(slash), "oaiapp_1", "n1", jwks)
        bad = {"nonce": {**self.claims, "nonce": "x"}, "aud": {**self.claims, "aud": "other"},
               "exp": {**self.claims, "exp": time.time() - 999}, "iss": {**self.claims, "iss": "https://evil"},
               "azp": {**self.claims, "aud": ["oaiapp_1", "other"]}, "iat": {**self.claims, "iat": time.time() + 999},
               "sub": {**self.claims, "sub": ""}, "exp type": {**self.claims, "exp": "soon"},
               "no nonce": {k: v for k, v in self.claims.items() if k != "nonce"}}
        for name, claims in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                oauth.validate_id_token(self.key.jwt(claims), "oaiapp_1", "n1", jwks)

    @unittest.skipUnless(shutil.which("openssl"), "openssl missing")
    def test_interoperates_with_openssl(self):
        d = TempDir()
        self.addCleanup(d.cleanup)
        key = d.join("k.pem")
        subprocess.run(["openssl", "genrsa", "-out", key, "2048"], check=True, capture_output=True)
        mod = subprocess.run(["openssl", "rsa", "-in", key, "-noout", "-modulus"], check=True, capture_output=True,
                             text=True).stdout.strip().split("=", 1)[1]
        jwk = {"kty": "RSA", "kid": "k1", "n": oauth.b64url(bytes.fromhex(mod)),
               "e": oauth.b64url((65537).to_bytes(3, "big"))}
        h = oauth.b64url(json.dumps({"alg": "RS256", "kid": "k1"}).encode())
        p = oauth.b64url(json.dumps(self.claims).encode())
        msg = d.join("m")
        with open(msg, "wb") as f:
            f.write(f"{h}.{p}".encode())
        sig = subprocess.run(["openssl", "dgst", "-sha256", "-sign", key, msg], check=True, capture_output=True).stdout
        self.assertEqual(oauth.validate_id_token(f"{h}.{p}.{oauth.b64url(sig)}", "oaiapp_1", "n1",
                                                 {"keys": [jwk]})["sub"], "s1")


class TokenEndpoint(unittest.TestCase):
    def setUp(self):
        self.up = FakeUpstream()
        self.addCleanup(self.up.close)

    def last(self):
        return self.up.requests[-1]

    def test_exchange_and_refresh_send_the_documented_fields(self):
        t = oauth.exchange_code("oaiapp_1", "code1", "verif", "http://127.0.0.1:1455/auth/callback",
                                issuer=self.up.base)
        self.assertEqual(t["access_token"], "at-new")
        method, path, headers, body = self.last()
        self.assertEqual((method, path), ("POST", oauth.TOKEN_PATH))
        self.assertEqual(body, {"grant_type": "authorization_code", "client_id": "oaiapp_1", "code": "code1",
                                "code_verifier": "verif", "redirect_uri": "http://127.0.0.1:1455/auth/callback",
                                "resource": oauth.RESOURCE})
        self.assertTrue(headers["User-Agent"].startswith("litellm-openai-siwc/"))
        oauth.refresh("oaiapp_1", "rt-1", issuer=self.up.base)
        self.assertEqual(self.last()[3], {"grant_type": "refresh_token", "client_id": "oaiapp_1",
                                          "refresh_token": "rt-1", "resource": oauth.RESOURCE})   # no scope

    def test_errors(self):
        cases = [((400, {"error": "invalid_grant", "error_description": "used"}), "invalid_grant", True),
                 ((400, {"error": {"code": "refresh_token_reused", "message": "m"}}), "refresh_token_reused", True),
                 ((401, {"error": "invalid_client"}), "invalid_client", True),
                 ((500, b"<html>"), "http_error", False),
                 ((503, [1]), "http_error", False),
                 ((200, b"not json"), "invalid_response", False),
                 ((200, [1]), "invalid_response", False),
                 ((200, {"token_type": "Bearer"}), "invalid_response", False)]
        for answer, code, needs_login in cases:
            self.up.token_handler = lambda fields, a=answer: a
            with self.subTest(code=code, answer=answer), self.assertRaises(oauth.OAuthError) as e:
                oauth.refresh("c", "r", issuer=self.up.base)
            self.assertEqual((e.exception.code, e.exception.needs_login), (code, needs_login))

    def test_discovery_jwks_and_revocation(self):
        key = signing_key()
        self.up.jwks = {"keys": [key.jwk("k1")]}
        claims = {"iss": self.up.base, "aud": "oaiapp_1", "exp": time.time() + 600, "nonce": "n", "sub": "s"}
        self.assertEqual(oauth.validate_id_token(key.jwt(claims), "oaiapp_1", "n", issuer=self.up.base)["sub"], "s")
        oauth.revoke("oaiapp_1", "rt-9", issuer=self.up.base)
        self.assertEqual(self.up.revoked, [{"token": "rt-9", "token_type_hint": "refresh_token",
                                            "client_id": "oaiapp_1"}])
        with self.assertRaises(ValueError):          # the discovery document must name the issuer asked for
            oauth.discovery(self.up.base.replace("127.0.0.1", "localhost"))


if __name__ == "__main__":
    unittest.main()
