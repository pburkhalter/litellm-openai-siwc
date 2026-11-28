"""Notices when the sign-in is lost: rate limit, webhook and Pushover channels, failure containment."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

from litellm_openai_siwc import notify
from litellm_openai_siwc.config import Notify
from tests import helpers  # noqa: F401


class Sink:
    def __init__(self, status=200):
        test = self
        self.got: list[tuple[dict, bytes]] = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                test.got.append((dict(self.headers), self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(status)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, args=(0.05,), daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}/hook"

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class Channels(unittest.TestCase):
    def test_webhook_posts_json_without_secrets(self):
        sink = Sink()
        self.addCleanup(sink.close)
        notify.Notifier([notify.webhook(sink.url, "hook-token")])("refresh failed: invalid_grant")
        headers, body = sink.got[0]
        ev = json.loads(body)
        self.assertEqual((ev["event"], ev["reason"], ev["source"]),
                         ("login_lost", "refresh failed: invalid_grant", "litellm-openai-siwc"))
        self.assertIn("refresh failed: invalid_grant", ev["message"])
        self.assertIn("litellm_openai_siwc.login", ev["message"])
        self.assertEqual(headers["Authorization"], "Bearer hook-token")
        self.assertEqual(headers["Content-Type"], "application/json")

    def test_pushover_form(self):
        sink = Sink()
        self.addCleanup(sink.close)
        send = notify.pushover("app-token", "user-key", title="gw", url=sink.url)
        notify.Notifier([send], message="lost: {reason}")("x")
        form = {k: v[0] for k, v in parse_qs(sink.got[0][1].decode()).items()}
        self.assertEqual(form, {"token": "app-token", "user": "user-key", "title": "gw", "message": "lost: x"})

    def test_rate_limit_and_failures(self):
        sent, now = [], [1000.0]

        def bad(ev):
            raise OSError("down")
        n = notify.Notifier([bad, sent.append], every_s=60, clock=lambda: now[0])
        with self.assertLogs("litellm_openai_siwc", "WARNING") as logs:
            n("a")
        self.assertIn("failed (OSError)", logs.output[0])
        n("b")                       # within the minute: dropped
        now[0] += 61
        n("c")
        self.assertEqual([e["reason"] for e in sent], ["a", "c"])
        sink = Sink(status=500)
        self.addCleanup(sink.close)
        with self.assertLogs("litellm_openai_siwc", "WARNING"):
            notify.Notifier([notify.webhook(sink.url)])("x")     # HTTP 500 is logged, never raised

    def test_without_channels_it_logs(self):
        with self.assertLogs("litellm_openai_siwc", "WARNING") as logs:
            notify.Notifier([])("gone")
        self.assertIn("no notice channel", logs.output[0])

    def test_from_config(self):
        self.assertEqual(Notify().notifier().channels, [])
        n = Notify(webhook_url="https://h.example.org", pushover_token="t", pushover_user="u").notifier()
        self.assertEqual([c.__name__ for c in n.channels], ["webhook", "pushover"])
        self.assertEqual(len(Notify(pushover_token="t").notifier().channels), 0)   # both keys needed
        self.assertNotIn("secret-x", repr(Notify(webhook_token="secret-x", pushover_token="secret-x")))


if __name__ == "__main__":
    unittest.main()
