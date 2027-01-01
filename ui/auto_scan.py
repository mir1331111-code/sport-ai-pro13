"""Six-hour server-side refresh. Sessions only start the singleton and observe it."""
from datetime import datetime, timedelta, timezone
import logging
import os
import threading

import streamlit as st

from config import DATA_VERSION, DB_FILE, DEFAULT_SCAN_HORIZON_DAYS
from data.fixture_time import app_timezone
from storage.sqlite_session import sqlite_session
from storage import maintenance, sqlite_store, usage, user_datasets
from ui import scan_runtime

INTERVAL = timedelta(hours=6)
RETRY = timedelta(minutes=30)
_guard = threading.Lock()
_worker = None


def _deadline(path, now):
    with sqlite_session(path, timeout=15) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='scan_runs'").fetchone():
            return now
        last = conn.execute("""
            SELECT started_at FROM scan_runs WHERE status='completed'
            ORDER BY julianday(started_at) DESC LIMIT 1
        """).fetchone()
    if last:
        start = datetime.fromisoformat(last[0])
        if start.tzinfo and start <= now:
            return start.astimezone(timezone.utc) + INTERVAL
    return now


def _execute(settings):
    from ui.tabs.scanner import _run_scan

    snapshot = sqlite_store.load_app_state()
    data = snapshot["data"] if snapshot else usage.get_local_data() or {}
    data.setdefault("bank", 10000.0)
    data.setdefault("bets", [])
    data.setdefault("meta", {})
    data.setdefault("version", DATA_VERSION)
    history = user_datasets.load_user_dataset("custom_historical_match_rows")
    with scan_runtime.background(data, settings):
        return _run_scan(data, DEFAULT_SCAN_HORIZON_DAYS, .40, .25, 12, .03, False, None, history)


class Scheduler:
    def __init__(self, settings):
        self.settings = settings
        self.wake = threading.Event()
        self.retry = None
        self.status = ("waiting", None, None)
        self.thread = threading.Thread(target=self.run, daemon=True, name="sportai-six-hour-scan")

    def tick(self, now, execute=_execute):
        if not self.settings or not sqlite_store.SQLITE_BOOT_OK:
            return
        if self.retry and now < self.retry:
            return
        if not maintenance.scan_lock.acquire(blocking=False):
            return
        _, _, revision = self.status
        try:
            due = _deadline(DB_FILE, now)
            if due > now:
                self.status = ("waiting", due, revision)
                return
            self.status = ("running", None, revision)
            if execute(self.settings):
                self.retry = None
                self.status = ("waiting", now + INTERVAL, now)
                return
        except Exception as exc:
            logging.warning("Scheduled scan: %s", type(exc).__name__)
        finally:
            maintenance.scan_lock.release()
        self.retry = max(now, datetime.now(timezone.utc)) + RETRY
        self.status = ("error", self.retry, revision)

    def run(self):
        while True:
            self.wake.clear()
            self.tick(datetime.now(timezone.utc))
            self.wake.wait(60)


def _published(meta, now):
    if meta.get("status") != "completed" or meta.get("partial_run"):
        return None
    try:
        stamp = datetime.fromisoformat(meta["scan_completed_at"])
    except (ValueError, KeyError, TypeError):
        return None
    if stamp.tzinfo is None or stamp > now:
        return None
    return stamp.astimezone(now.tzinfo)


def mount(key, secret, data):
    global _worker
    now = datetime.now(app_timezone())
    published = _published(data.get("scan_meta") or {}, now)
    if published:
        message = f"Последний успешный скан · {published:%d.%m %H:%M %Z}"
        if now.timestamp() - published.timestamp() > (INTERVAL + RETRY).total_seconds():
            st.sidebar.warning(message + " · расписание устарело")
        else:
            st.sidebar.caption(message)
    settings = {
        "sstats_api_key_input": key("sstats_api_key", "SSTATS_API_KEY", "sstats_api_key"),
        "fdorg_token_input": key("fdorg_token", "FDORG_TOKEN", "fdorg_token"),
        "footballapi_key_input": key("footballapi_key", "FOOTBALLAPI_KEY", "footballapi_key"),
    }
    for name in ("SSTATS_DETAIL_MAX_PER_SCAN", "SSTATS_TIMED_ODDS_MAX_PER_SCAN"):
        settings[name.lower()] = os.getenv(name) or secret(name)
    enabled = str(os.getenv("SPORTAI_AUTO_SCAN") or secret("SPORTAI_AUTO_SCAN") or "auto").lower()
    if enabled in ("0", "off", "false") or (
        enabled == "auto" and not settings["sstats_api_key_input"] and not data.get("scan_meta")
    ):
        if _worker:
            _worker.settings = None
        st.sidebar.caption("Автоскан выключен")
        return
    with _guard:
        if not _worker or not _worker.thread.is_alive():
            _worker = Scheduler(settings)
            _worker.thread.start()
        else:
            _worker.settings = settings
    with st.sidebar:
        _show_status()


@st.fragment(run_every="60s")
def _show_status():
    status, due, revision = _worker.status
    if revision and st.session_state.get("_auto_revision") != revision:
        if not st.session_state.get("_scan_in_progress"):
            st.session_state["_auto_revision"] = revision
            st.session_state.data = usage.get_local_data()
            st.rerun()
    label = "Автоскан · каждые 6 ч"
    if status == "running":
        label += " · обновляем матчи"
    elif due:
        action = "повтор" if status == "error" else "следующий"
        label += f" · {action} {due.astimezone(app_timezone()):%d.%m %H:%M %Z}"
    if status == "error":
        st.warning("Скан не завершён. " + label)
    else:
        st.caption(label)

def scheduled_check():
    # A guest may wake the normal scheduler, never override its deadline or retry lock.
    if _worker and _worker.settings:
        state, due, _ = _worker.status
        if state != "running" and due and due <= datetime.now(timezone.utc):
            _worker.wake.set()
    _check_result()


@st.fragment(run_every="5s")
def _check_result():
    from model.trial_prices import cycle_health

    now = datetime.now(timezone.utc)
    result = scheduler_health(_worker, now)
    prices = cycle_health(DB_FILE, now)
    st.text(f"SPORTAI_JOB scan={result} prices={prices}")


def scheduler_health(worker, now):
    if not worker or not worker.settings or not worker.thread.is_alive() or not sqlite_store.SQLITE_BOOT_OK:
        return "disabled"
    state, due, _ = worker.status
    if state == "error" and due and due > now:
        return "failed"
    if state == "waiting" and due and now < due <= now + INTERVAL:
        return "ready"
    return "pending"
