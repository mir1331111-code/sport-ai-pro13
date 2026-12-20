"""storage/sqlite_store.py — SQLite с кэшем и batch-операциями (v2).

Что изменено:
  * insert_bets_batch — одна транзакция (раньше при сбое посередине вставлялась часть строк);
  * update_bet / insert_bets_batch сами сбрасывают кэши;
  * clv_breakdown группирует по COALESCE-значению (раньше NULL и '' давали две строки «—»);
  * ошибки log_bank пишутся в лог.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Iterable, Optional

try:
    import streamlit as st
    _cache = st.cache_data
except Exception:
    def _cache(**_kw):
        def deco(fn):
            fn.clear = lambda: None
            return fn
        return deco

from config import DB_FILE
from storage.sqlite_json import MAX_APP_STATE_BYTES, decode_sqlite_json

PORTFOLIO_FIELDS = ("bets", "bank", "stats")

log = logging.getLogger("sqlite_store")
_LOCK = threading.RLock()
SQLITE_BOOT_OK = False
SQLITE_BOOT_ERROR = ""
_WAL_INITIALIZED_PATH = ""


@contextmanager
def _db():
    with _LOCK:
        conn = sqlite3.connect(DB_FILE, timeout=15, isolation_level=None)
        try:
            # journal_mode=WAL is persistent for the database file; set it during
            # initialization rather than taking a schema-level lock on every read.
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn
        finally:
            conn.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS bets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match TEXT NOT NULL, match_ru TEXT, div TEXT, league TEXT, market TEXT,
    pick TEXT NOT NULL, odds REAL NOT NULL, closing_odds REAL,
    stake REAL NOT NULL, prob REAL, status TEXT DEFAULT 'pending',
    score TEXT, strat TEXT, odds_source TEXT, mode TEXT,
    fixture_id TEXT, scan_run_id TEXT, forecast_key TEXT, market_forecast_key TEXT,
    date TEXT, date_iso TEXT, date_time TEXT,
    ev REAL, clv REAL, settled_at TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_bets_status ON bets(status);
CREATE INDEX IF NOT EXISTS idx_bets_date ON bets(date_iso);
CREATE INDEX IF NOT EXISTS idx_bets_fixture ON bets(fixture_id);
CREATE INDEX IF NOT EXISTS idx_bets_mode ON bets(mode);
CREATE TABLE IF NOT EXISTS decision_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_key TEXT UNIQUE,
    fixture_id TEXT, match TEXT, match_ru TEXT, league TEXT, market TEXT, pick TEXT,
    decision TEXT, decision_reason TEXT,
    model_prob REAL, fair_odd REAL, market_odd REAL,
    edge REAL, ev REAL, kelly_pct REAL, confidence REAL, value_score REAL,
    odds_source TEXT, date_iso TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_decisions_decision ON decision_snapshots(decision);
CREATE INDEX IF NOT EXISTS idx_decisions_date ON decision_snapshots(date_iso);

CREATE TABLE IF NOT EXISTS bank_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT DEFAULT CURRENT_TIMESTAMP,
    bank REAL NOT NULL, event TEXT, bet_id INTEGER, pnl REAL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS user_datasets (
    dataset_key TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    row_count INTEGER NOT NULL CHECK(row_count >= 0),
    sha256 TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS completed_results_archive (
    date_iso TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def db_init() -> bool:
    global SQLITE_BOOT_OK, SQLITE_BOOT_ERROR, _WAL_INITIALIZED_PATH
    try:
        with _db() as c:
            database_path = os.path.abspath(DB_FILE)
            if _WAL_INITIALIZED_PATH != database_path:
                c.execute("PRAGMA journal_mode=WAL")
                _WAL_INITIALIZED_PATH = database_path
            c.executescript(SCHEMA)
            # Lightweight migration for decision snapshots created by older builds.
            existing = {
                str(row[1]) for row in c.execute(
                    "PRAGMA table_info(decision_snapshots)"
                ).fetchall()
            }
            migrations = {
                "result_status": "TEXT",
                "result_score": "TEXT",
                "virtual_pnl": "REAL",
                "evaluated_at": "TEXT",
            }
            bet_columns = {
                str(row[1]) for row in c.execute("PRAGMA table_info(bets)").fetchall()
            }
            for column in ("scan_run_id", "forecast_key", "market_forecast_key"):
                if column not in bet_columns:
                    c.execute(f"ALTER TABLE bets ADD COLUMN {column} TEXT")
            for column, kind in migrations.items():
                if column not in existing:
                    c.execute(
                        f"ALTER TABLE decision_snapshots ADD COLUMN {column} {kind}"
                    )
            c.execute(
                "CREATE INDEX IF NOT EXISTS idx_decisions_result "
                "ON decision_snapshots(result_status)"
            )
        SQLITE_BOOT_OK = True
        SQLITE_BOOT_ERROR = ""
        return True
    except Exception as e:
        SQLITE_BOOT_OK = False
        SQLITE_BOOT_ERROR = f"{type(e).__name__}: {e}"
        return False


def invalidate_caches() -> None:
    for fn in ("fetch_bets", "fetch_decision_snapshots", "clv_summary", "clv_breakdown", "bank_history"):
        try:
            globals()[fn].clear()
        except Exception:
            pass


_INSERT_BET = """
    INSERT INTO bets (match, match_ru, div, league, market, pick, odds, closing_odds,
                      stake, prob, status, score, strat, odds_source, mode, fixture_id,
                      scan_run_id, forecast_key, market_forecast_key, date, date_iso,
                      date_time, ev, clv, settled_at)
    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
"""


def _bet_row(b):
    return (
        b.get("match"), b.get("match_ru"), b.get("div"), b.get("league"),
        b.get("market"), b.get("pick"), float(b.get("odds") or 0),
        b.get("closing_odds"), float(b.get("stake") or 0),
        b.get("prob"), b.get("status", "pending"), b.get("score"),
        b.get("strat"), b.get("odds_source"), b.get("mode"),
        str(b.get("fixture_id")) if b.get("fixture_id") else None,
        str(b.get("scan_run_id")) if b.get("scan_run_id") else None,
        str(b.get("forecast_key")) if b.get("forecast_key") else None,
        str(b.get("market_forecast_key")) if b.get("market_forecast_key") else None,
        b.get("date"), b.get("date_iso"), b.get("date_time"),
        b.get("ev"), b.get("clv"), b.get("settled_at"),
    )


@contextmanager
def _write_transaction():
    with _db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise


def insert_bets_batch(bets: Iterable) -> int:
    rows = [_bet_row(bet) for bet in bets if isinstance(bet, dict)]
    if not rows:
        return 0
    with _write_transaction() as conn:
        conn.executemany(_INSERT_BET, rows)
    invalidate_caches()
    return len(rows)


def insert_decision_snapshots(snapshots: Iterable) -> int:
    rows = []
    for x in snapshots:
        if not isinstance(x, dict):
            continue
        rows.append((
            x.get("snapshot_key"),
            str(x.get("fixture_id")) if x.get("fixture_id") else None,
            x.get("match"), x.get("match_ru"), x.get("league"),
            x.get("market"), x.get("pick"), x.get("decision"),
            x.get("decision_reason"), x.get("model_prob"), x.get("fair_odd"),
            x.get("market_odd"), x.get("edge"), x.get("ev"), x.get("kelly_pct"),
            x.get("confidence"), x.get("value_score"), x.get("odds_source"),
            x.get("date_iso"),
        ))
    if not rows:
        return 0
    with _db() as c:
        c.executemany("""
            INSERT OR IGNORE INTO decision_snapshots (
                snapshot_key, fixture_id, match, match_ru, league, market, pick,
                decision, decision_reason, model_prob, fair_odd, market_odd,
                edge, ev, kelly_pct, confidence, value_score, odds_source, date_iso
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, rows)
    return len(rows)

@_cache(ttl=30, show_spinner=False)
def fetch_decision_snapshots(decision: Optional[str] = None, limit: int = 100000) -> list:
    q = "SELECT * FROM decision_snapshots"
    params = []
    if decision:
        q += " WHERE decision=?"
        params.append(str(decision).upper())
    q += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))
    with _db() as c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in c.execute(q, params).fetchall()]


def update_decision_snapshot(snapshot_id: int, **fields) -> None:
    allowed = {"result_status", "result_score", "virtual_pnl", "evaluated_at"}
    safe = {k: v for k, v in fields.items() if k in allowed}
    if not safe:
        return
    set_sql = ", ".join(f"{k}=?" for k in safe)
    with _db() as c:
        c.execute(
            f"UPDATE decision_snapshots SET {set_sql} WHERE id=?",
            (*safe.values(), int(snapshot_id)),
        )
    invalidate_caches()


def update_bet(bet_id: int, **fields) -> None:
    allowed = {"odds", "closing_odds", "stake", "prob", "status", "score",
               "ev", "clv", "settled_at", "fixture_id", "market"}
    safe = {k: v for k, v in fields.items() if k in allowed}
    if not safe:
        return
    set_sql = ", ".join(f"{k}=?" for k in safe)
    with _db() as c:
        c.execute(f"UPDATE bets SET {set_sql} WHERE id=?",
                  (*safe.values(), bet_id))
    invalidate_caches()


def update_bet_by_identity(match, market, pick, date_iso, **fields) -> None:
    """Update the latest pending bet when legacy local records lack SQLite id."""
    allowed = {"odds", "closing_odds", "stake", "prob", "status", "score",
               "ev", "clv", "settled_at", "fixture_id", "market"}
    safe = {k: v for k, v in fields.items() if k in allowed}
    if not safe:
        return
    set_sql = ", ".join(f"{k}=?" for k in safe)
    values = list(safe.values())
    with _db() as c:
        row = c.execute(
            """SELECT id FROM bets
               WHERE match=? AND market=? AND pick=? AND date_iso=?
                 AND status='pending'
               ORDER BY id DESC LIMIT 1""",
            (match, market, pick, date_iso),
        ).fetchone()
        if not row:
            return
        c.execute(
            f"UPDATE bets SET {set_sql} WHERE id=?",
            (*values, int(row[0])),
        )
    invalidate_caches()


def fetch_bets(status: Optional[str] = None, limit: int = 100000) -> list:
    q = "SELECT * FROM bets"
    params = []
    if status:
        q += " WHERE status=?"
        params.append(status)
    q += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))
    with _db() as c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in c.execute(q, params).fetchall()]


@_cache(ttl=30, show_spinner=False)
def clv_summary() -> dict:
    """CLV-сводка. Безопасна для пустой таблицы."""
    empty = {"n": 0, "avg_clv": 0.0, "positive_share": 0.0}
    try:
        with _db() as c:
            n, avg_v, pos = c.execute(
                "SELECT COUNT(*), AVG(clv), "
                "SUM(CASE WHEN clv > 0 THEN 1 ELSE 0 END) "
                "FROM bets WHERE clv IS NOT NULL").fetchone()
        n = int(n or 0)
        if n <= 0:
            return empty
        return {"n": n, "avg_clv": float(avg_v or 0.0),
                "positive_share": int(pos or 0) / n}
    except Exception as e:
        log.warning("clv_summary: %s", e)
        return empty


@_cache(ttl=30, show_spinner=False)
def clv_breakdown(group_by: str = "market") -> list:
    """CLV-разбивка по рынку или лиге."""
    column = "league" if group_by == "league" else "market"
    try:
        with _db() as c:
            rows = c.execute(
                f"""
                SELECT COALESCE(NULLIF({column}, ''), '—') AS grp,
                       COUNT(*) AS n,
                       AVG(clv) AS avg_clv,
                       SUM(CASE WHEN clv > 0 THEN 1 ELSE 0 END) AS positive_n
                FROM bets
                WHERE clv IS NOT NULL
                GROUP BY grp
                ORDER BY avg_clv DESC
                """
            ).fetchall()
        return [{"group": str(r[0] or "—"), "n": int(r[1] or 0),
                 "avg_clv": float(r[2] or 0.0),
                 "positive_share": float(r[3] or 0) / int(r[1]) if r[1] else 0.0}
                for r in rows]
    except Exception as e:
        log.warning("clv_breakdown: %s", e)
        return []


@_cache(ttl=30, show_spinner=False)
def bank_history(limit: int = 5000) -> list:
    with _db() as c:
        c.row_factory = sqlite3.Row
        rows = c.execute(
            "SELECT ts, bank, event, pnl FROM bank_history ORDER BY id DESC LIMIT ?",
            (int(limit),)).fetchall()
    return [dict(r) for r in reversed(rows)]


def log_bank(bank: float, event: str = "",
             bet_id: Optional[int] = None,
             pnl: Optional[float] = None) -> None:
    try:
        with _db() as c:
            c.execute(
                "INSERT INTO bank_history(bank,event,bet_id,pnl) VALUES(?,?,?,?)",
                (float(bank), event, bet_id, pnl))
    except Exception as e:
        log.warning("log_bank: %s", e)


def set_meta(key: str, value: str) -> None:
    with _db() as c:
        c.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)",
                  (str(key), str(value)))


def get_meta(key: str, default: Optional[str] = None) -> Optional[str]:
    with _db() as c:
        r = c.execute("SELECT value FROM meta WHERE key=?",
                      (str(key),)).fetchone()
        return r[0] if r else default

def _write_app_state(conn, data, stamp):
    if not isinstance(data, dict) or int(stamp) <= 0:
        raise ValueError("app state requires an object and positive timestamp")
    payload = json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), default=str, allow_nan=False,
    )
    conn.executemany(
        "INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)",
        [("app_state_json", payload), ("app_state_updated_at_ns", str(stamp))],
    )
    return {"data": data, "updated_at_ns": int(stamp)}


def _load_app_state(conn):
    rows = conn.execute(
        "SELECT key,value FROM meta WHERE key IN "
        "('app_state_json','app_state_updated_at_ns')"
    ).fetchall()
    values = dict(rows)
    raw = values.get("app_state_json")
    if not raw:
        return None
    try:
        data = json.loads(decode_sqlite_json(raw, max_bytes=MAX_APP_STATE_BYTES))
        stamp = int(values.get("app_state_updated_at_ns") or 0)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("stored SQLite app state is malformed") from exc
    if not isinstance(data, dict) or stamp <= 0:
        raise ValueError("stored SQLite app state metadata is invalid")
    return {"data": data, "updated_at_ns": stamp}


def load_app_state() -> dict | None:
    """Read the durable non-secret app state."""
    with _db() as conn:
        return _load_app_state(conn)


def save_app_state(data: dict, updated_at_ns: int, *, preserve_portfolio=False) -> dict:
    """Persist non-secret app state and preserve concurrent portfolio changes."""
    with _write_transaction() as conn:
        return save_state_in_transaction(conn, data, updated_at_ns, preserve_portfolio=preserve_portfolio)


def save_state_in_transaction(conn, data, updated_at_ns, *, preserve_portfolio):
    """Update the app snapshot under the caller's SQLite write lock."""
    if not conn.in_transaction:
        raise RuntimeError("an open write transaction is required")
    current = _load_app_state(conn)
    if preserve_portfolio and current:
        data = dict(data)
        for key in PORTFOLIO_FIELDS:
            if key in current["data"]:
                data[key] = current["data"][key]
        current_meta = current["data"].get("meta") or {}
        if "initial_bank" in current_meta:
            data["meta"] = {**(data.get("meta") or {}), "initial_bank": current_meta["initial_bank"]}
        updated_at_ns = max(updated_at_ns, current["updated_at_ns"] + 1)
    elif current and updated_at_ns <= current["updated_at_ns"]:
        return current
    return _write_app_state(conn, data, updated_at_ns)


class PortfolioConflict(RuntimeError):
    """A settlement was based on a portfolio that changed meanwhile."""


def add_portfolio_bets(fallback, candidates, *, event):
    """Check kickoff, duplicates, balance and risk against the locked current state."""
    from datetime import datetime

    from betting.risk import _same_fixture, size_bet
    from betting.market_consensus import fresh_quote
    from data.fixture_time import app_timezone, fixture_kickoff_local

    with _write_transaction() as conn:
        snapshot = _load_app_state(conn)
        state = dict(snapshot["data"] if snapshot else fallback)
        bets = list(state.get("bets") or [])
        bank = float(state.get("bank") or 0)
        placed = []
        snapshots = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='forecast_market_snapshots'"
        ).fetchone()
        for candidate in candidates:
            now = datetime.now(app_timezone())
            kickoff = fixture_kickoff_local(candidate)
            if kickoff is None or kickoff <= now or not fresh_quote(
                candidate.get("odds_received_at"), now, candidate.get("odds_provider_updated_at"),
            ):
                continue
            if snapshots and candidate.get("market") == "1X2" and candidate.get("forecast_key"):
                # A line can change in another session between display and click.
                latest = conn.execute(
                    "SELECT MAX(odds_received_at) FROM forecast_market_snapshots WHERE forecast_key=?",
                    (candidate["forecast_key"],),
                ).fetchone()[0]
                if latest and datetime.fromisoformat(latest) > datetime.fromisoformat(str(candidate["odds_received_at"])):
                    continue
            if any(
                bet.get("status") == "pending"
                and bet.get("market") == candidate.get("market")
                and bet.get("pick") == candidate.get("pick")
                and _same_fixture(bet, candidate)
                for bet in bets if isinstance(bet, dict)
            ):
                continue
            stake, details = size_bet(
                probability=candidate.get("prob"), odds=candidate.get("odds"),
                bank=bank, bets=bets, fixture_id=candidate.get("fixture_id"),
                match=candidate.get("match"), date_iso=candidate.get("date_iso"),
                market=candidate.get("market"), pick=candidate.get("pick"),
                division=candidate.get("div"), now=now,
            )
            if stake <= 0:
                continue
            bet = {
                **candidate, "stake": stake, "status": "pending",
                "date_time": now.isoformat(),
                "risk_policy": {
                    **(candidate.get("risk_policy") or {}),
                    "stake_reason": details["reason"],
                },
            }
            bet["id"] = conn.execute(_INSERT_BET, _bet_row(bet)).lastrowid
            bets.append(bet)
            placed.append(bet)
            bank = max(0.0, bank - stake)
            conn.execute(
                "INSERT INTO bank_history(bank,event,bet_id,pnl) VALUES(?,?,?,?)",
                (bank, event, bet["id"], -stake),
            )
        if placed:
            state.update(bank=bank, bets=bets)
            stamp = max(time.time_ns(), (snapshot or {}).get("updated_at_ns", 0) + 1)
            snapshot = _write_app_state(conn, state, stamp)
    if placed:
        invalidate_caches()
    return snapshot, placed


def save_portfolio_change(previous, updated, *, event, replace_state=False):
    """Commit results or an explicit restore/reset from a current portfolio snapshot."""
    with _write_transaction() as conn:
        snapshot = _load_app_state(conn)
        current = snapshot["data"] if snapshot else previous
        if any(
            current.get(key, previous.get(key)) != previous.get(key)
            for key in PORTFOLIO_FIELDS
        ):
            raise PortfolioConflict()
        state = dict(updated if replace_state else current)
        state.update({key: updated[key] for key in PORTFOLIO_FIELDS if key in updated})
        earlier = previous.get("bets") or []
        for index, bet in enumerate(state.get("bets") or []):
            if not isinstance(bet, dict) or (index < len(earlier) and earlier[index] == bet):
                continue
            identity = (bet.get("match"), bet.get("market"), bet.get("pick"), bet.get("date_iso"))
            row = conn.execute(
                """SELECT id FROM bets WHERE match IS ? AND market IS ? AND pick IS ?
                   AND date_iso IS ? AND (id=? OR status='pending')
                   ORDER BY (id=?) DESC, id DESC LIMIT 1""",
                (*identity, bet.get("id"), bet.get("id")),
            ).fetchone()
            if row:
                conn.execute(
                    "UPDATE bets SET status=?, score=?, settled_at=? WHERE id=?",
                    (bet.get("status", "pending"), bet.get("score"), bet.get("settled_at"), row[0]),
                )
        if event:
            conn.execute(
                "INSERT INTO bank_history(bank,event) VALUES(?,?)", (float(state["bank"]), event),
            )
        stamp = max(time.time_ns(), (snapshot or {}).get("updated_at_ns", 0) + 1)
        result = _write_app_state(conn, state, stamp)
    invalidate_caches()
    return result


def save_completed_results(payload: dict) -> str:
    """Persist one deduplicated daily results archive in SQLite."""
    from datetime import datetime, timezone

    if not isinstance(payload, dict):
        raise ValueError("completed results payload must be an object")
    day = str(payload.get("date") or "").strip()
    try:
        parsed = datetime.strptime(day, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("completed results date must be YYYY-MM-DD") from exc
    if parsed.strftime("%Y-%m-%d") != day:
        raise ValueError("completed results date must be YYYY-MM-DD")
    safe_payload = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"),
        default=str, allow_nan=False,
    )
    stamp = datetime.now(timezone.utc).isoformat()
    with _db() as conn:
        conn.execute(
            """INSERT INTO completed_results_archive(date_iso,payload_json,updated_at)
            VALUES(?,?,?)
            ON CONFLICT(date_iso) DO UPDATE SET
                payload_json=excluded.payload_json,
                updated_at=excluded.updated_at""",
            (day, safe_payload, stamp),
        )
    return stamp


def fetch_completed_results(date_iso: str) -> dict | None:
    """Load the persisted results archive for one local calendar day."""
    from datetime import datetime

    day = str(date_iso or "").strip()
    try:
        parsed = datetime.strptime(day, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("completed results date must be YYYY-MM-DD") from exc
    if parsed.strftime("%Y-%m-%d") != day:
        raise ValueError("completed results date must be YYYY-MM-DD")
    with _db() as conn:
        row = conn.execute(
            "SELECT payload_json,updated_at FROM completed_results_archive WHERE date_iso=?",
            (day,),
        ).fetchone()
    if row is None:
        return None
    try:
        payload = json.loads(row[0])
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("stored completed results archive is malformed") from exc
    if not isinstance(payload, dict) or str(payload.get("date") or "") != day:
        raise ValueError("stored completed results archive has invalid metadata")
    payload["archive_updated_at"] = str(row[1] or "")
    return payload


def completed_results_archive_days(limit: int = 365) -> list[dict]:
    """List stored result archive days, newest first."""
    cap = max(1, min(5000, int(limit)))
    with _db() as conn:
        rows = conn.execute(
            "SELECT date_iso,updated_at,payload_json "
            "FROM completed_results_archive ORDER BY date_iso DESC LIMIT ?",
            (cap,),
        ).fetchall()
    result = []
    for row in rows:
        try:
            payload = json.loads(row[2])
        except (TypeError, ValueError, json.JSONDecodeError):
            payload = {}
        result.append({
            "date": str(row[0]),
            "updated_at": str(row[1] or ""),
            "total": int(payload.get("total") or len(payload.get("matches") or []))
            if isinstance(payload, dict) else 0,
        })
    return result

