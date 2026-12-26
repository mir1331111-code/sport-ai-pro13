"""One non-blocking maintenance job per operation per Streamlit process."""
from datetime import datetime, timezone
from threading import Lock, Thread
from time import monotonic


class Job:
    def __init__(self):
        self._lock = Lock()
        self._running = False
        self._result = {}
        self._pending = None
        self._next = 0.0

    def status(self):
        with self._lock:
            if self._running:
                return {"state": "running"}
            return dict(self._result)

    def start(self, work, interval, *, force=False, after_current=False):
        """Coalesce explicit post-commit requests, skip duplicate periodic checks."""
        with self._lock:
            if self._running:
                if after_current:
                    self._pending = (work, interval)
                return False
            if not force and monotonic() < self._next:
                return False
            self._running = True
            try:
                Thread(target=self._run, args=(work, interval), daemon=True).start()
            except Exception:
                self._running = False
                raise
            return True

    def _run(self, work, interval):
        while True:
            try:
                result = dict(work())
            except Exception as exc:
                # Do not put exception messages containing provider URLs in the UI.
                result = {"state": "error", "error": type(exc).__name__, "ok": False}
            result["checked_at"] = datetime.now(timezone.utc).isoformat()
            with self._lock:
                self._result = result
                if self._pending is None:
                    self._next = monotonic() + interval
                    self._running = False
                    return
                work, interval = self._pending
                self._pending = None


scan_lock = Lock()

backup = Job()
restore = Job()
forecasts = Job()
portfolio = Job()
