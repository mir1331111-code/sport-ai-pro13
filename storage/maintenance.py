"""One non-blocking maintenance job per operation per Streamlit process."""
from datetime import datetime, timezone
from threading import Lock, Thread
from time import monotonic


class Job:
    def __init__(self):
        self._lock = Lock()
        self._running = False
        self._result = {}
        self._next = 0.0

    def status(self):
        with self._lock:
            if self._running:
                return {"state": "running"}
            return dict(self._result)

    def start(self, work, interval, *, force=False):
        """Never queue competing sessions. Cooldown starts after completion."""
        with self._lock:
            if self._running or (not force and monotonic() < self._next):
                return False
            self._running = True
            try:
                Thread(target=self._run, args=(work, interval), daemon=True).start()
            except Exception:
                self._running = False
                raise
            return True

    def _run(self, work, interval):
        try:
            result = dict(work())
        except Exception as exc:
            # Do not put exception messages containing provider URLs in the UI.
            result = {"state": "error", "error": type(exc).__name__, "ok": False}
        result["checked_at"] = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._result = result
            self._next = monotonic() + interval
            self._running = False


backup = Job()
restore = Job()
forecasts = Job()
portfolio = Job()
