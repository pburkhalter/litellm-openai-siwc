"""The credential file: refresh, rotation, races between threads and processes, lost sign-ins, the refresher."""

from __future__ import annotations

import os
import stat
import threading
import time
import unittest
from unittest import mock

from litellm_openai_siwc import credentials as cr
from litellm_openai_siwc import oauth
from tests.helpers import TempDir, credential_record


def terminal(*a):
    raise oauth.OAuthError(400, "invalid_grant")


class Base(unittest.TestCase):
    def setUp(self):
        self.d = TempDir()
        self.addCleanup(self.d.cleanup)
        self.path = self.d.join("credentials.json")
        self.notices: list[str] = []
        self.calls: list[tuple[str, str]] = []

    def write(self, expires_in=3600, **kw):
        rec = credential_record(expires_in, **kw)
        oauth.save(self.path, rec)
        return rec

    def fake_refresh(self, delay=0.0):
        lock = threading.Lock()

        def refresh(client_id, rt):
            with lock:
                self.calls.append((client_id, rt))
                k = len(self.calls)
            time.sleep(delay)
            return {"access_token": f"at-{k}", "refresh_token": f"rt-{k}", "expires_in": 3600}
        return refresh

    def creds(self, **kw):
        kw.setdefault("refresh_fn", self.fake_refresh())
        kw.setdefault("notifier", self.notices.append)
        return cr.Credentials(self.path, **kw)


class Reading(Base):
    def test_valid_token_without_refresh(self):
        self.write(3600)
        c = self.creds(refresh_fn=lambda *a: self.fail("no refresh expected"))
        self.assertEqual(c.token(), "at-old")
        st = c.status()
        self.assertEqual((st["credentials"], st["refresh"]), ("ok", True))
        self.assertGreater(st["access_token_valid_s"], 3500)
        self.assertNotIn("at-old", repr(st))

    def test_missing_corrupt_and_unusable_files(self):
        c = self.creds()
        self.assertEqual(c.status(), {"refresh": True, "credentials": "missing"})
        with self.assertRaisesRegex(cr.NeedLogin, "no credential file"):
            c.token()
        with open(self.path, "w") as f:
            f.write("{not json")
        self.assertEqual(c.status()["credentials"], "invalid")
        self.assertIn("unreadable", c.status()["reason"])
        for extra, reason in (({"scope": "openid"}, "plan usage not granted"),
                              ({"access": ""}, "no access token"),
                              ({"client_id": ""}, "no client_id")):
            time.sleep(0.01)
            self.write(**extra)
            with self.subTest(reason), self.assertRaisesRegex(cr.NeedLogin, reason):
                c.token()
        oauth.save(self.path, oauth.signed_out(credential_record()))
        with self.assertRaisesRegex(cr.NeedLogin, "signed out"):
            c.token()
        os.unlink(self.path)
        self.assertEqual(c.status()["credentials"], "missing")

    def test_a_new_file_is_picked_up_without_restart(self):
        self.write(3600)
        c = self.creds()
        self.assertEqual(c.token(), "at-old")
        self.write(3600, access="at-other")
        self.assertEqual(c.token(), "at-other")


class Refreshing(Base):
    def test_refresh_rotates_and_keeps_owner_only(self):
        self.write(30)
        c = self.creds()
        self.assertEqual(c.token(), "at-1")
        self.assertEqual(self.calls, [("oaiapp_test", "rt-old")])
        rec = oauth.load(self.path)
        self.assertEqual((rec["refresh_token"], rec["client_id"]), ("rt-1", "oaiapp_test"))
        self.assertEqual(rec["ext_agent_host_id"], credential_record()["ext_agent_host_id"])
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)
        self.assertIn(oauth.PLAN_SCOPE, rec["scopes"])     # kept from the old record
        self.assertEqual(c.token(), "at-1")                # no second refresh
        self.assertEqual(len(self.calls), 1)

    def test_terminal_refresh_error_needs_login_and_notifies_once(self):
        self.write(30)

        def fail(*a):
            self.calls.append(a)
            raise oauth.OAuthError(400, "invalid_grant")
        c = self.creds(refresh_fn=fail)
        for _ in range(3):
            with self.assertRaisesRegex(cr.NeedLogin, "invalid_grant"):
                c.token()
        self.assertEqual(len(self.calls), 1)               # no hammering after the terminal error
        self.assertEqual(self.notices, ["refresh failed: invalid_grant"])
        self.assertEqual(c.status()["credentials"], "invalid")
        self.assertFalse(c.refresh_due())
        self.write(3600, access="at-signed-in-again")      # a new sign-in installs a new file
        self.assertEqual(c.token(), "at-signed-in-again")

    def test_temporary_refresh_error_keeps_the_record(self):
        self.write(30)
        answers = [oauth.OAuthError(503, "http_error"), OSError("network down")]

        def flaky(*a):
            if answers:
                raise answers.pop(0)
            return {"access_token": "at-ok", "refresh_token": "rt-ok", "expires_in": 3600}
        c = self.creds(refresh_fn=flaky)
        with self.assertRaises(oauth.OAuthError):
            c.token()
        with self.assertRaises(OSError):
            c.token()
        self.assertEqual(self.notices, [])
        self.assertEqual(c.token(), "at-ok")

    def test_no_refresh_when_a_new_file_appears_during_the_failed_refresh(self):
        self.write(30)

        def login_meanwhile(*a):
            time.sleep(0.01)
            oauth.save(self.path, credential_record(3600, access="at-fresh-login"))
            raise oauth.OAuthError(400, "refresh_token_reused")
        c = self.creds(refresh_fn=login_meanwhile)
        with self.assertRaises(cr.NeedLogin):
            c.token()
        self.assertEqual(c.token(), "at-fresh-login")

    def test_threads_share_one_refresh(self):
        self.write(30)
        c = self.creds(refresh_fn=self.fake_refresh(delay=0.2))
        got: list[str] = []
        threads = [threading.Thread(target=lambda: got.append(c.token())) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
        self.assertEqual((len(self.calls), got), (1, ["at-1"] * 8))

    def test_two_processes_share_one_refresh(self):
        """Two Credentials on one file stand in for two processes: the flock serializes them and the second
        re-reads the file instead of spending the rotated refresh token again."""
        self.write(30)
        refresh = self.fake_refresh(delay=0.2)
        a, b = self.creds(refresh_fn=refresh), self.creds(refresh_fn=refresh)
        got: dict[str, str] = {}
        ts = [threading.Thread(target=lambda: got.__setitem__("a", a.token())),
              threading.Thread(target=lambda: got.__setitem__("b", b.token()))]
        for t in ts:
            t.start()
        for t in ts:
            t.join(5)
        self.assertEqual((len(self.calls), got), (1, {"a": "at-1", "b": "at-1"}))
        self.assertTrue(os.path.exists(cr.lock_path(self.path)))

    def test_force_refresh_after_401(self):
        self.write(3600)
        c = self.creds()
        self.assertEqual(c.force_refresh("at-old"), "at-1")       # the rejected token: refresh once
        self.assertEqual(c.force_refresh("at-stale"), "at-1")     # someone else refreshed already: use theirs
        self.assertEqual(len(self.calls), 1)

    def test_reader_process(self):
        self.write(60)
        r = self.creds(can_refresh=False, refresh_fn=lambda *a: self.fail("readers never refresh"))
        self.assertEqual(r.token(), "at-old")                      # 60 s left: good enough for a reader
        with self.assertRaisesRegex(cr.NeedLogin, "rejected"):
            r.force_refresh("at-old")
        self.write(3600, access="at-from-refresher")
        self.assertEqual(r.force_refresh("at-old"), "at-from-refresher")
        self.write(5)
        with self.assertRaisesRegex(cr.NeedLogin, "refreshing is off"):
            r.token()
        self.assertFalse(cr.start_refresher(r))

    def test_failed_write_keeps_the_new_tokens_in_memory(self):
        self.write(30)
        c = self.creds()
        with mock.patch.object(cr.oauth, "save", side_effect=PermissionError("read-only")), \
                self.assertLogs("litellm_openai_siwc", "ERROR") as logs:
            self.assertEqual(c.token(), "at-1")
        self.assertIn("kept in memory", logs.output[0])
        self.assertEqual(c.token(), "at-1")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(oauth.load(self.path)["refresh_token"], "rt-old")

    def test_a_failing_notifier_is_contained(self):
        self.write(30)

        def boom(reason):
            raise RuntimeError("notifier down")
        c = self.creds(notifier=boom, refresh_fn=terminal)
        with self.assertLogs("litellm_openai_siwc", "WARNING"), self.assertRaises(cr.NeedLogin):
            c.token()

    def test_logs_never_contain_tokens(self):
        self.write(30)
        c = self.creds()
        with self.assertLogs("litellm_openai_siwc", "INFO") as logs:
            c.token()
        joined = "\n".join(logs.output)
        self.assertIn("refresh ok (before request)", joined)
        for secret in ("at-old", "rt-old", "at-1", "rt-1"):
            self.assertNotIn(secret, joined)


class Refresher(Base):
    def fast(self, c):
        c.min_wait_s, c.idle_wait_s, c.backoff_s, c.max_backoff_s = 0.01, 0.05, 0.02, 0.05
        return c

    def run_until(self, c, cond, timeout=5):
        stop = threading.Event()
        t = threading.Thread(target=c.run_refresher, args=(stop,), daemon=True)
        t.start()
        deadline = time.time() + timeout
        while time.time() < deadline and not cond():
            time.sleep(0.01)
        stop.set()
        t.join(2)
        self.assertFalse(t.is_alive())

    def test_schedule(self):
        self.write(3600)
        c = self.creds()
        self.assertAlmostEqual(c.next_refresh_in(), 3600 - cr.REFRESH_BEFORE_S, delta=5)
        self.write(3600, earliest_refresh_at=time.time() + 3500)
        self.assertAlmostEqual(c.next_refresh_in(), 3500, delta=5)
        os.unlink(self.path)
        self.assertEqual(c.next_refresh_in(), c.idle_wait_s)
        self.write(36000)
        self.assertEqual(c.next_refresh_in(), c.max_wait_s)

    def test_refreshes_before_expiry_without_requests(self):
        self.write(100)                  # within REFRESH_BEFORE_S
        c = self.fast(self.creds())
        self.run_until(c, lambda: self.calls)
        self.assertEqual(oauth.load(self.path)["access_token"], "at-1")

    def test_retries_network_errors_with_backoff(self):
        self.write(100)
        attempts = []

        def flaky(*a):
            attempts.append(time.time())
            if len(attempts) < 3:
                raise OSError("down")
            return {"access_token": "at-ok", "refresh_token": "rt-ok", "expires_in": 3600}
        c = self.fast(self.creds(refresh_fn=flaky))
        with self.assertLogs("litellm_openai_siwc", "WARNING"):
            self.run_until(c, lambda: len(attempts) >= 3 and oauth.load(self.path)["access_token"] == "at-ok")
        self.assertEqual(oauth.load(self.path)["access_token"], "at-ok")

    def test_waits_quietly_after_a_lost_sign_in(self):
        self.write(100)
        c = self.fast(self.creds(refresh_fn=terminal))
        self.run_until(c, lambda: self.notices)
        self.assertEqual(self.notices, ["refresh failed: invalid_grant"])

    def test_one_refresher_per_file_and_process(self):
        self.write(3600)
        a, b = self.creds(), self.creds()
        self.addCleanup(cr.stop_refreshers)
        self.assertTrue(cr.start_refresher(a))
        self.assertFalse(cr.start_refresher(b))
        cr.stop_refreshers()
        self.assertTrue(cr.start_refresher(b))


class SaveLocked(Base):
    def test_save_locked(self):
        cr.save_locked(self.path, {"a": 1})
        self.assertEqual(oauth.load(self.path), {"a": 1})
        self.assertEqual(stat.S_IMODE(os.stat(cr.lock_path(self.path)).st_mode), 0o600)


if __name__ == "__main__":
    unittest.main()
