"""Configuration file and environment overrides."""

from __future__ import annotations

import os
import unittest

from litellm_openai_siwc import config as cf
from litellm_openai_siwc.tools import ToolSelect
from tests.helpers import TempDir

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Load(unittest.TestCase):
    def setUp(self):
        self.d = TempDir()
        self.addCleanup(self.d.cleanup)
        self.d.write_json("texts.json", {"f": {"description": "short"}})

    def load(self, raw=None, env=None):
        path = self.d.write_json("c.json", raw) if raw is not None else None
        return cf.load_config(path, env or {})

    def test_defaults_without_a_file(self):
        c = cf.load_config(None, {"HOME": "/home/u"})
        self.assertEqual((c.path, c.refresh, c.api_base, c.auth_base, c.timeout_s, c.host, c.port),
                         (None, True, "https://api.openai.com/v1", "https://auth.openai.com", 300.0, "127.0.0.1", 4100))
        self.assertEqual(c.credentials, "/home/u/.config/litellm-openai-siwc/credentials.json")
        self.assertEqual(cf.load_config(None, {"XDG_CONFIG_HOME": "/x"}).credentials,
                         "/x/litellm-openai-siwc/credentials.json")
        self.assertEqual(c.alias("gpt-x").model, "gpt-x")         # not an alias: the slug itself
        self.assertIsNone(c.embedding)

    def test_aliases(self):
        c = self.load({"_comment": "x", "credentials": "creds/c.json", "models": {
            "plain": "gpt-a",
            "unset": None,
            "full": {"model": "gpt-b", "reasoning_effort": "low", "web_search": {
                "user_location": {"type": "approximate", "country": "CH"}}, "tool_texts": "texts.json",
                "tool_select": {"mode": "semantic", "top_k": 3, "defer_web_search": True,
                                "exclude_with_web_search": ["f"]}, "_note": "comment"},
            "web": {"model": "gpt-c", "web_search": True},
            "_off": "ignored"}})
        self.assertEqual(c.credentials, self.d.join("creds", "c.json"))   # relative to the config file
        self.assertEqual(sorted(c.aliases), ["full", "plain", "unset", "web"])
        self.assertEqual((c.aliases["plain"].model, c.aliases["unset"].model), ("gpt-a", None))
        full = c.aliases["full"]
        self.assertEqual((full.model, full.reasoning_effort), ("gpt-b", "low"))
        self.assertEqual(full.hosted_tools, [{"user_location": {"type": "approximate", "country": "CH"},
                                              "type": "web_search"}])
        full.hosted_tools[0]["type"] = "changed"
        self.assertEqual(full.hosted_tools[0]["type"], "web_search")      # a copy per request
        self.assertEqual(full.tool_texts, {"f": {"description": "short", "params": {}, "omit": []}})
        self.assertEqual(full.tool_select, ToolSelect("semantic", 3, True, ("f",)))
        self.assertEqual(c.aliases["web"].hosted_tools, [{"type": "web_search"}])
        self.assertEqual(c.aliases["plain"].hosted_tools, [])

    def test_environment_overrides(self):
        env = {"OPENAI_SIWC_CREDENTIALS": "/data/c.json", "OPENAI_SIWC_REFRESH": "0",
               "OPENAI_SIWC_API_BASE": "http://127.0.0.1:9/v1/", "OPENAI_SIWC_AUTH_BASE": "http://localhost:9",
               "OPENAI_SIWC_TIMEOUT_S": "30", "OPENAI_SIWC_HOST": "0.0.0.0", "OPENAI_SIWC_PORT": "4200",
               "OPENAI_SIWC_SERVER_API_KEY": "srv-key", "OPENAI_SIWC_WEBHOOK_URL": "https://hook.example.org",
               "OPENAI_SIWC_WEBHOOK_TOKEN": "wt", "OPENAI_SIWC_PUSHOVER_TOKEN": "pt", "OPENAI_SIWC_PUSHOVER_USER": "pu",
               "OPENAI_SIWC_EMBEDDING_API_KEY": "ek"}
        c = self.load({"credentials": "other.json", "refresh": True, "embedding": {"url": "http://e:8080/v1/embeddings",
                                                                                   "model": "m"},
                       "notify": {"webhook_url": "https://file.example.org", "every_s": 60}}, env)
        self.assertEqual((c.credentials, c.refresh, c.api_base, c.auth_base, c.timeout_s, c.host, c.port),
                         ("/data/c.json", False, "http://127.0.0.1:9/v1", "http://localhost:9", 30.0, "0.0.0.0", 4200))
        self.assertEqual((c.server_api_key, c.embedding.api_key), ("srv-key", "ek"))
        self.assertEqual((c.notify.webhook_url, c.notify.webhook_token, c.notify.pushover_token,
                          c.notify.pushover_user, c.notify.every_s),
                         ("https://hook.example.org", "wt", "pt", "pu", 60.0))
        for secret in ("srv-key", "ek", "wt", "pt", "pu"):
            self.assertNotIn(f"'{secret}'", repr(c))
        self.assertTrue(cf.load_config(None, {"OPENAI_SIWC_REFRESH": "yes"}).refresh)

    def test_config_path_from_the_environment(self):
        path = self.d.write_json("env.json", {"models": {"a": "gpt-a"}})
        c = cf.load_config(None, {"OPENAI_SIWC_CONFIG": path})
        self.assertEqual((c.path, c.aliases["a"].model), (path, "gpt-a"))

    def test_insecure_urls_are_refused(self):
        with self.assertRaisesRegex(cf.ConfigError, "must use https"):
            self.load({"api_base": "http://api.example.org/v1"})
        with self.assertRaisesRegex(cf.ConfigError, "not an http"):
            self.load({"auth_base": "ftp://x"})
        c = self.load({"api_base": "http://proxy:8080/v1"}, {"OPENAI_SIWC_ALLOW_INSECURE_URLS": "1"})
        self.assertEqual(c.api_base, "http://proxy:8080/v1")

    def test_errors(self):
        bad = [({"modles": {}}, "unknown keys modles"),
               ({"models": []}, "models: expected an object"),
               ({"models": {"a": 1}}, "expected a model slug or an object"),
               ({"models": {"a": {"model": "x", "effort": "low"}}}, "unknown keys effort"),
               ({"models": {"a": {"model": "x", "web_search": "yes"}}}, "web_search"),
               ({"models": {"a": {"model": "x", "web_search": {"type": "file_search"}}}}, "only the hosted tool"),
               ({"models": {"a": {"model": "x", "tool_texts": "missing.json"}}}, "tool_texts"),
               ({"models": {"a": {"model": "x", "tool_select": {"mode": "magic"}}}}, "mode"),
               ({"models": {"a": {"model": "x", "tool_select": {"top_k": 0}}}}, "top_k"),
               ({"models": {"a": {"model": "x", "tool_select": {"exclude_with_web_search": "x"}}}}, "exclude"),
               ({"models": {"a": {"model": "x", "tool_select": {"defer_web_search": "maybe"}}}}, "boolean"),
               ({"models": {"a": {"model": ""}}}, "non-empty string"),
               ({"timeout_s": "soon"}, "expected a number"),
               ({"timeout_s": True}, "expected a number"),
               ({"timeout_s": 0}, "at least"),
               ({"host_id": "my-laptop"}, "host_id"),
               ({"embedding": {"url": "http://e"}}, "embedding.model"),
               ({"embedding": "x"}, "embedding: expected an object"),
               ({"notify": {"webhook_token": "x"}}, "unknown keys webhook_token"),   # secrets only via env
               ({"server": {"port": "x"}}, "server.port"),
               ({"server": {"port": 70000}}, "at most 65535"),
               ([1], "expected a JSON object")]
        for raw, msg in bad:
            with self.subTest(msg), self.assertRaisesRegex(cf.ConfigError, msg):
                self.load(raw)
        with self.assertRaisesRegex(cf.ConfigError, "No such file"):
            cf.load_config(self.d.join("nope.json"), {})
        with open(self.d.join("broken.json"), "w") as f:
            f.write("{")
        with self.assertRaisesRegex(cf.ConfigError, "not valid JSON"):
            cf.load_config(self.d.join("broken.json"), {})
        with self.assertRaisesRegex(cf.ConfigError, "boolean"):
            cf.load_config(None, {"OPENAI_SIWC_REFRESH": "sometimes"})

    def test_example_config_loads(self):
        c = cf.load_config(os.path.join(ROOT, "examples", "openai-siwc.json"), {})
        self.assertEqual(sorted(c.aliases), ["assistant", "fast", "strong"])
        self.assertIsNotNone(c.aliases["assistant"].tool_texts)
        self.assertTrue(c.aliases["assistant"].tool_select.defer_web_search)


if __name__ == "__main__":
    unittest.main()
