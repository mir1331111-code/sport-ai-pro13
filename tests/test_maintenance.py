from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep
import unittest

from storage.maintenance import Job


class MaintenanceTests(unittest.TestCase):
    def completed(self, job):
        deadline = monotonic() + 3
        while job.status().get("state") == "running":
            if monotonic() > deadline:
                self.fail("worker did not publish its result")
            sleep(.005)
        return job.status()

    def test_tabs_share_one_nonblocking_job_and_cooldown(self):
        job = Job()
        release = Event()
        calls = []

        def work():
            calls.append(1)
            return {"ok": release.wait(4)}

        try:
            with ThreadPoolExecutor(8) as pool:
                started = list(pool.map(lambda _: job.start(work, 300), range(20)))
            self.assertEqual(sum(started), 1)
            self.assertEqual(job.status(), {"state": "running"})
            self.assertFalse(job.start(work, 300, force=True))
        finally:
            release.set()
        self.assertTrue(self.completed(job)["ok"])
        self.assertFalse(job.start(work, 300))
        self.assertEqual(calls, [1])
        self.assertTrue(job.start(work, 300, force=True))
        self.assertTrue(self.completed(job)["ok"])

    def test_exception_is_sanitized_and_manual_retry_allowed(self):
        job = Job()

        def fail():
            raise RuntimeError("private-value")

        job.start(fail, 300)
        status = self.completed(job)
        self.assertEqual(status["error"], "RuntimeError")
        self.assertNotIn("private-value", str(status))
        self.assertTrue(job.start(lambda: {"ok": True}, 300, force=True))
        self.assertTrue(self.completed(job)["ok"])

    def test_post_commit_backup_follows_slow_check_without_queuing_periodic_work(self):
        job = Job()
        release = Event()
        calls = []

        def initial():
            calls.append("initial")
            release.wait(5)
            return {"ok": False}

        def latest():
            calls.append("latest")
            return {"ok": True}

        try:
            self.assertTrue(job.start(initial, 300))
            for _ in range(10):
                self.assertFalse(job.start(latest, 300, force=True, after_current=True))
            self.assertFalse(job.start(initial, 300))
        finally:
            release.set()
        self.assertTrue(self.completed(job)["ok"])
        self.assertEqual(calls, ["initial", "latest"])
