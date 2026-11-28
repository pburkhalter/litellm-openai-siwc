"""The shared service: aliases, preparing requests, upstream errors."""

from __future__ import annotations

import unittest

from litellm_openai_siwc import oauth
from litellm_openai_siwc.config import Alias, Config
from litellm_openai_siwc.service import Service
from litellm_openai_siwc.tools import ToolSelect
from litellm_openai_siwc.translate import UpstreamError
from tests.helpers import FakeCreds, FakeUpstream

TOOLS = [{"type": "function", "function": {"name": f"t{i}", "description": f"tool {i}"}} for i in range(3)]


class BrokenRanker:
    def rank(self, query, tools, k):
        raise OSError("embeddings down")


class RefreshFails(FakeCreds):
    def __init__(self, exc):
        super().__init__()
        self.exc = exc

    def token(self, min_valid_s=120):
        raise self.exc


class Prepare(unittest.TestCase):
    def cfg(self, **kw):
        return Config(credentials="/x", aliases={"sel": Alias("sel", "gpt-x", tool_select=ToolSelect("semantic", 1))},
                      **kw)

    def test_failing_selection_sends_every_tool(self):
        svc = Service(self.cfg(), creds=FakeCreds(), ranker=BrokenRanker())
        with self.assertLogs("litellm_openai_siwc", "WARNING"):
            prep = svc.from_chat("sel", {"messages": [{"role": "user", "content": "x"}], "tools": TOOLS})
        self.assertEqual(len(prep.request["tools"][0]["tools"]), 3)
        self.assertIn("select_failed=OSError", prep.note)
        self.assertIsNone(prep.rounds)

    def test_selection_needs_an_embedding_endpoint(self):
        svc = Service(self.cfg(), creds=FakeCreds())          # no embedding configured: no ranker, no selection
        prep = svc.from_chat("sel", {"messages": [], "tools": TOOLS})
        self.assertEqual((len(prep.request["tools"][0]["tools"]), prep.note), (3, ""))

    def test_aliases(self):
        svc = Service(Config(credentials="/x", aliases={"none": Alias("none", None)}), creds=FakeCreds())
        self.assertEqual(svc.from_responses("gpt-direct", {"input": "x"}).request["model"], "gpt-direct")
        with self.assertRaises(UpstreamError) as e:
            svc.from_chat("none", {"messages": []})
        self.assertEqual((e.exception.status, e.exception.code), (503, "no_model_configured"))
        self.assertIn("aliases none=None", svc.describe())


class Upstream(unittest.TestCase):
    def setUp(self):
        self.up = FakeUpstream()
        self.addCleanup(self.up.close)

    def svc(self, creds=None, **kw):
        return Service(Config(credentials="/x", api_base=self.up.base + "/v1", **kw), creds=creds or FakeCreds())

    def test_refresh_errors_are_503(self):
        for exc, code in ((oauth.OAuthError(500, "http_error"), "refresh_failed"), (OSError("down"), "refresh_failed")):
            with self.subTest(code), self.assertRaises(UpstreamError) as e:
                self.svc(RefreshFails(exc)).run({"model": "m", "input": []})
            self.assertEqual((e.exception.status, e.exception.code), (503, code))
            self.assertNotIn("Bearer", str(e.exception))

    def test_timeout_is_504(self):
        self.up.delay = 0.5
        with self.assertRaises(UpstreamError) as e:
            self.svc(timeout_s=0.1).run({"model": "m", "input": []})
        self.assertEqual((e.exception.status, e.exception.code), (504, "upstream_timeout"))

    def test_models_formats(self):
        self.up.models = {"models": [{"slug": "a", "display_name": "A"}, {"slug": "b", "visibility": "hide"}, "junk"]}
        self.assertEqual(self.svc().models(), [{"id": "a", "object": "model", "owned_by": "chatgpt-plan",
                                                "display_name": "A"}])


if __name__ == "__main__":
    unittest.main()
