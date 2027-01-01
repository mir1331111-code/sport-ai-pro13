"""Independent price checks for frozen selections. No writes to betting or model inputs."""
from datetime import datetime, timedelta, timezone
import json
import logging
import re
import threading

from betting.market_consensus import bookmaker_lines, fresh_quote
from data.fixture_time import fixture_kickoff_local
from data.sstats import sstats_timed_1x2
from model.consensus_selection import VERSION
from model.forecast_ledger import ForecastLedger
from model.independent_forecasts import _fixture_identity, _observed_time
from model.prematch_refresh import PROVIDER_BLOCKS
from storage.sqlite_store import _load_app_state

TARGETS = (60, 30, 15, 5)
MINUTE = timedelta(minutes=1)


def utcnow():
    return datetime.now(timezone.utc)


def slot(kickoff, stamp):
    left = kickoff - stamp
    return next((m for m in TARGETS if (m - 5) * MINUTE < left <= m * MINUTE), None)


def _same_book(lines, book, pick):
    return next((line["odds"][pick] for line in bookmaker_lines(lines)
                 if line["bookmaker"].casefold() == book.casefold()), None)


def _events(cards):
    events = {}
    for card in cards:
        if not isinstance(card, dict):
            continue
        identity = _fixture_identity(card)
        event = str(card.get("sstats_event_id") or (card.get("api_context") or {}).get("sstats_event_id") or "")
        if identity and re.fullmatch(r"[a-zA-Z0-9]{8}", event):
            key = identity[0], fixture_kickoff_local(card)
            events.setdefault(key, {})[event] = card
    return events


def collect(ledger, api_key, attempts, *, clock=utcnow, fetch=sstats_timed_1x2, cards=None):
    now = clock().astimezone(timezone.utc)
    if not api_key:
        return "no_key"
    with ledger._connect() as conn:
        rows = conn.execute("""
            SELECT t.*, p.minutes FROM consensus_trials t
            JOIN forecasts f ON f.forecast_key=t.forecast_key AND f.kickoff_at=t.kickoff_at
            LEFT JOIN trial_prices p ON p.version=t.version AND p.fixture_id=t.fixture_id
            WHERE t.version=? AND t.stage='decision' AND f.result IS NULL
              AND t.kickoff_at>? AND t.kickoff_at<=? ORDER BY t.kickoff_at
        """, (VERSION, now.isoformat(), (now + 60 * MINUTE).isoformat())).fetchall()
        pending = {}
        done = set()
        for row in rows:
            kickoff = _observed_time(row["kickoff_at"])
            minutes = slot(kickoff, now)
            key = row["fixture_id"], minutes
            if minutes == row["minutes"]:
                done.add(key)
            if minutes and key not in pending:
                decision = json.loads(row["payload"])
                if decision["reason"] == "selected":
                    pending[key] = row, kickoff, decision
        # A failed request must not consume the entire five-minute window.
        tasks = []
        for key, (_, kickoff, _) in pending.items():
            previous, count, retry_at = attempts.get(key, (kickoff, 0, now))
            if previous != kickoff:
                attempts.pop(key)
                count, retry_at = 0, now
            if key not in done and count < 3 and retry_at <= now:
                tasks.append(key)
        tasks.sort(key=lambda k: k in attempts)
        if not tasks:
            return "idle"
        if cards is None:
            cards = (_load_app_state(conn) or {}).get("data", {}).get("cards", [])
    events = _events(cards)
    status = "no_fixture"
    checked = 0
    checks = []

    def note(reason, requested=True):
        checks.append((VERSION, fixture, minutes, now.isoformat(), reason, int(requested)))

    for key in tasks:
        fixture, minutes = key
        row, kickoff, d = pending[key]
        mapping = events.get((fixture, kickoff), {})
        if len(mapping) != 1:
            note("ambiguous" if mapping else "no_fixture", False)
            continue
        if slot(kickoff, clock()) != minutes:
            note("expired", False)
            continue
        event, card = next(iter(mapping.items()))
        if checked >= 5:
            note("queue", False)
            continue
        checked += 1
        count = attempts[key][1] if key in attempts else 0
        attempts[key] = kickoff, count + 1, now + timedelta(seconds=45 * (count + 1))
        # A failed first check can cache a stale/empty response for the entire slot.
        since = now if count else kickoff - minutes * MINUTE
        try:
            quote, status = fetch(event, api_key, received_since=since, reference_lines=(
                card.get("one_x_two_diagnostics") or {}).get("complete_lines") or ())
        except Exception as exc:
            logging.warning("Timed price request: %s", type(exc).__name__)
            quote, status = None, "provider_error"
        if status in PROVIDER_BLOCKS:
            note(status)
            for other in tasks[tasks.index(key) + 1:]:
                checks.append((VERSION, *other, now.isoformat(), "blocked", 0))
            break
        if not quote:
            note(status)
            continue
        received = _observed_time(quote.get("odds_received_at"))
        updated = _observed_time(quote.get("odds_provider_updated_at"))
        lines = [{"bookmaker": line["bookmaker"], "odds": dict(zip(("H", "D", "A"),
                  (line["quotes"].get(p) for p in ("П1", "X", "П2"))))}
                 for line in quote["one_x_two_diagnostics"]["complete_lines"]]
        price = _same_book(lines, d["bookmaker"], d["pick"])
        if received and received < kickoff - minutes * MINUTE:
            # A shared five-minute SStats cache can still contain a prior window.
            status = "cached"
            note(status)
            continue
        if not price or not updated or not received or slot(kickoff, received) != minutes:
            note("no_timestamp" if not updated or not received else "wrong_book" if not price else "expired")
            status = "no_comparable_price"
            continue
        with ledger._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            stamp = clock().astimezone(timezone.utc)
            if not (_observed_time(row["recorded_at"]) < updated and stamp < kickoff
                    and fresh_quote(received, stamp, updated) and kickoff - updated <= (minutes + 5) * MINUTE):
                note("expired" if stamp >= kickoff else "stale")
                status = "stale"
                continue
            cursor = conn.execute("""
                INSERT INTO trial_prices(version,fixture_id,kickoff_at,minutes,bookmaker,pick,price,
                                         updated_at,received_at,saved_at)
                SELECT t.version,t.fixture_id,t.kickoff_at,?,?,?,?,?,?,? FROM consensus_trials t
                JOIN forecasts f ON f.forecast_key=t.forecast_key AND f.kickoff_at=t.kickoff_at
                WHERE t.version=? AND t.fixture_id=? AND t.stage='decision' AND t.payload=?
                  AND t.kickoff_at=? AND f.result IS NULL
                ON CONFLICT DO NOTHING
            """, (minutes, d["bookmaker"], d["pick"], price, updated.isoformat(), received.isoformat(),
                  stamp.isoformat(), VERSION, fixture, row["payload"], kickoff.isoformat()))
            status = "saved" if cursor.rowcount else "changed"
            note(status)
    if checks:
        with ledger._connect() as conn:
            conn.executemany("""
                INSERT INTO trial_price_checks(version,fixture_id,minutes,checked_at,reason,requests)
                VALUES (?,?,?,?,?,?)
                ON CONFLICT(version,fixture_id,minutes) DO UPDATE SET
                    checked_at=excluded.checked_at, reason=excluded.reason,
                    requests=trial_price_checks.requests+excluded.requests
                WHERE excluded.requests>0 OR trial_price_checks.requests=0
            """, checks)
    return status


def enrich(ledger, entries, now):
    """Use only dated, same-book pre-match observations. Never claim a live price is final."""
    selected = {r["fixture_id"]: r for r in entries if r["reason"] == "selected"}
    if not selected:
        return
    with ledger._connect() as conn:
        rows = conn.execute("SELECT * FROM trial_prices WHERE version=?", (VERSION,)).fetchall()
        for check in conn.execute("SELECT * FROM trial_price_checks WHERE version=?", (VERSION,)):
            entry = selected.get(check["fixture_id"])
            if entry and _observed_time(check["checked_at"]) <= now:
                entry.setdefault("price_checks", {})[check["minutes"]] = (check["reason"], check["requests"])
        # Ordinary scans can have a newer price than the scheduled request.
        snapshots = conn.execute("""
            SELECT t.fixture_id,s.kickoff_at,s.odds_received_at,s.recorded_at,s.market_context_json
            FROM consensus_trials t JOIN forecast_market_snapshots s ON s.forecast_key=t.forecast_key
            WHERE t.version=? AND t.stage='decision' AND t.kickoff_at=s.kickoff_at
              AND s.odds_received_at>t.recorded_at AND s.recorded_at<s.kickoff_at
              AND s.market_context_json IS NOT NULL AND t.kickoff_at<=?
              AND unixepoch(s.odds_received_at)>=unixepoch(t.kickoff_at)-300
        """, (VERSION, now.astimezone(timezone.utc).isoformat())).fetchall()
    for snap in snapshots:
        r = selected.get(snap["fixture_id"])
        if not r:
            continue
        try:
            context = json.loads(snap["market_context_json"])
            price = _same_book(context["lines"], r["bookmaker"], r["pick"])
            if price:
                rows.append(dict(snap, minutes=5, bookmaker=r["bookmaker"], pick=r["pick"], price=price,
                                 updated_at=context["provider_updated_at"], received_at=snap["odds_received_at"],
                                 saved_at=snap["recorded_at"]))
        except (TypeError, ValueError, KeyError):
            continue
    latest = {}
    for line in rows:
        r = selected.get(line["fixture_id"])
        if not r or line["bookmaker"] != r["bookmaker"] or line["pick"] != r["pick"]:
            continue
        kickoff = r["kickoff"]
        updated, received, saved = (_observed_time(line[k]) for k in ("updated_at", "received_at", "saved_at"))
        if not (kickoff == _observed_time(line["kickoff_at"]) and updated and received and saved
                and r["recorded"] < updated <= received <= saved < kickoff and saved <= now
                and slot(kickoff, received) == line["minutes"] and fresh_quote(received, saved, updated)):
            continue
        key = (r["fixture_id"], line["minutes"])
        if kickoff - updated > (line["minutes"] + 5) * MINUTE:
            continue
        if key in latest and latest[key] >= (updated, received):
            continue
        latest[key] = updated, received
        r.setdefault("checkpoints", {})[line["minutes"]] = line["price"]
        if line["minutes"] == 5 and kickoff <= now and kickoff - updated <= 10 * MINUTE:
            r["close"] = line["price"]
            r["clv"] = r["odds"][r["pick"]] / line["price"] - 1


class Collector:
    def __init__(self, path, api_key):
        self.ledger = ForecastLedger(path)
        self.key = api_key
        self.status = "idle"
        self.last = None
        self.thread = threading.Thread(target=self.run, name="trial-prices", daemon=True)
        self.thread.start()

    def run(self):
        attempts = {}
        timer = threading.Event()
        while True:
            now = utcnow()
            attempts = {k: v for k, v in attempts.items() if v[0] > now}
            try:
                self.status = collect(self.ledger, self.key, attempts)
            except Exception as exc:
                logging.warning("Trial prices: %s", type(exc).__name__)
                self.status = "error"
            self.last = utcnow()
            timer.wait(1800 if self.status in PROVIDER_BLOCKS else 45)


_guard = threading.Lock()
_collectors = {}


def start(path, api_key):
    with _guard:
        worker = _collectors.get(str(path))
        if api_key and (worker is None or not worker.thread.is_alive()):
            worker = _collectors[str(path)] = Collector(path, api_key)
        if worker:
            worker.key = api_key


def health(path):
    worker = _collectors.get(str(path))
    if not worker or not worker.key:
        return "Сбор цен отключён. Требуется серверный ключ SStats."
    if not worker.thread.is_alive() or worker.status == "error":
        return "Ошибка фоновой проверки цен."
    if worker.status in PROVIDER_BLOCKS:
        return f"SStats · {worker.status} · пауза до 30 минут."
    if not worker.last:
        return "Запуск фоновой проверки цен…"
    return f"Фоновая проверка цен · последний цикл {worker.last:%H:%M:%S} UTC"


def cycle_health(path, now):
    """Report a recent worker cycle, never imply that a quote was available."""
    worker = _collectors.get(str(path))
    if not worker or not worker.key or not worker.thread.is_alive():
        return "disabled"
    if worker.status in PROVIDER_BLOCKS or worker.status == "error":
        return "failed"
    if not worker.last or not timedelta(0) <= now - worker.last <= timedelta(seconds=120):
        return "pending"
    return "ready"
