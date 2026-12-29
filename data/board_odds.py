"""Read-only, per-account refresh of pre-match SStats display prices."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
import re
from threading import Lock, Thread

from betting.market_consensus import fresh_quote
from betting.market_math import proportional_devig
from data.fixture_time import fixture_kickoff_local
from data import sstats


PICKS = ("П1", "X", "П2")
SECONDARY = {
    "total_market_odds": "total_odds_source",
    "btts_market_odds": "btts_odds_source",
    "asian_handicap_market_odds": "asian_handicap_odds_source",
    "stat_market_odds": "extra_market_source",
}
BLOCKS = ("HTTP 401", "HTTP 403", "HTTP 429")


def identity(card, kickoff):
    game = str(card.get("sstats_game_id") or "").strip()
    if kickoff and game.isascii() and game.isdecimal() and game.strip("0"):
        event = str(card.get("sstats_event_id") or "").strip()
        return game, kickoff, event if re.fullmatch(r"[a-zA-Z0-9]{8}", event) else None
    return None


def schedule(cards, now):
    """Skip conflicting IDs rather than copying a price to a different match."""
    by_game, conflicts = {}, set()
    upcoming = 0
    for card in cards:
        kickoff = fixture_kickoff_local(card, timezone_name=getattr(now.tzinfo, "key", None))
        if not kickoff or kickoff <= now:
            continue
        upcoming += 1
        key = identity(card, kickoff)
        if not key:
            continue
        teams = (card.get("home_team"), card.get("away_team"))
        if key[0] in by_game and by_game[key[0]][:2] != (key, teams):
            conflicts.add(key[0])
        priority = 0 if card.get("market_odds") else 1 if card.get("model_support_status") == "team_supported" else 2
        by_game[key[0]] = (key, teams, priority)
    ordered = sorted(by_game.values(), key=lambda row: (row[0][1].date(), row[2], row[0][1]))
    return [key for key, _, _ in ordered if key[0] not in conflicts], upcoming


def _utcnow():
    return datetime.now(timezone.utc)


class PriceBoard:
    """One bounded worker across browser sessions. No Streamlit calls from the worker."""

    def __init__(self):
        self.lock = Lock()
        self.running = False
        self.blocked_until = None
        self.block = None
        self.retry_at = {}
        self.snapshots = {}
        self.errors = {}
        self.revision = 0

    def start(self, keys, api_key, now, limit, *, clock=_utcnow):
        if not api_key or not keys or not limit:
            return
        with self.lock:
            if self.running or (self.blocked_until and now < self.blocked_until):
                return
            self.block = None
            for key in list(self.retry_at):
                if key[1] <= now:
                    self.retry_at.pop(key)
                    self.snapshots.pop(key, None)
                    self.errors.pop(key, None)
            due = [key for key in keys if key[1] > now and self.retry_at.get(key, now) <= now][:limit]
            if not due:
                return
            self.running = True
        event_counts = Counter(k[2] for k in keys if k[2])
        events = {k: k[2] for k in due if k[2] and event_counts[k[2]] == 1}
        if len(keys) == 1:
            self._fetch(due, api_key, clock, events)
        else:
            Thread(target=self._fetch, args=(due, api_key, clock, events), daemon=True, name="market-prices").start()

    def _fetch(self, due, api_key, clock, events=None):
        failures = 0
        try:
            for key in due:
                if key[1] <= clock():
                    continue
                logs = []
                snapshot = sstats.sstats_odds_fixture(key[0], api_key, logs, timeout=(3, 5))
                now = clock()
                block = next((code for code in BLOCKS if any(code in line for line in logs)), None)
                # Use the dated endpoint only for a missing detailed line.
                # Never stamp a secondary market with a different response time.
                event = (events or {}).get(key)
                if (event and not block and now < key[1]
                        and not (snapshot or {}).get("bookmaker_by_pick")
                        and (snapshot is not None or any(
                            token in line for line in logs for token in ("InvalidPayload", "EmptyResponse")
                        ))):
                    timed, status = sstats.sstats_timed_1x2(event, api_key)
                    now = clock()
                    if status in BLOCKS:
                        block = status
                    elif (timed and status == "confirmed" and timed.get("odds_provider_updated_at")
                          and fresh_quote(timed.get("odds_received_at"), now, timed["odds_provider_updated_at"])):
                        snapshot = {**timed, "_dated_fallback": True}
                with self.lock:
                    self.revision += 1
                    if block:
                        self.block = block
                        self.blocked_until = now + timedelta(minutes=30)
                        break
                    if key[1] <= now:
                        continue
                    if isinstance(snapshot, dict) and fresh_quote(snapshot.get("odds_received_at"), now):
                        failures = 0
                        self.errors.pop(key, None)
                        self.snapshots[key] = snapshot
                        receipt = datetime.fromisoformat(str(snapshot["odds_received_at"]).replace("Z", "+00:00"))
                        updated = snapshot.get("odds_provider_updated_at")
                        if updated:
                            receipt = datetime.fromisoformat(str(updated).replace("Z", "+00:00"))
                        self.retry_at[key] = max(now + timedelta(minutes=5), receipt + timedelta(minutes=22))
                    else:
                        # Only network failures justify stopping unrelated games.
                        # A run of unsupported fixtures is common in small leagues.
                        message = logs[-1] if logs else ""
                        code = re.search(r"HTTP [0-9]{3}\b|Timeout|ConnectionError|InvalidPayload|EmptyResponse|ValueError", message)
                        reason = code[0] if code else "нет ответа"
                        self.errors[key] = reason
                        self.retry_at[key] = now + timedelta(minutes=10)
                        failures = failures + 1 if reason in {"Timeout", "ConnectionError"} else 0
                        if failures >= 5:
                            self.block = "ошибки загрузки"
                            self.blocked_until = now + timedelta(minutes=5)
                            break
        finally:
            with self.lock:
                self.running = False
                self.revision += 1

    def read(self, keys, now):
        with self.lock:
            current = {key: self.snapshots[key] for key in keys
                       if key[1] > now and key in self.snapshots and fresh_quote(
                           self.snapshots[key]["odds_received_at"], now, self.snapshots[key].get("odds_provider_updated_at")
                       )}
            errors = Counter(self.errors[key] for key in keys if key in self.errors)
            return current, self.revision, self.running, self.block, errors


def display_card(card, snapshot, now, kickoff):
    """Project exact named quotes onto a copy only. Never write into a scan or its Value decisions."""
    if not snapshot or not kickoff or kickoff <= now:
        return card
    stamp = snapshot.get("odds_received_at")
    if not fresh_quote(stamp, now):
        return card
    books = snapshot.get("bookmaker_by_pick") or {}
    receipt = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    view = dict(card)
    times = view["odds_received_at_by_pick"] = dict(card.get("odds_received_at_by_pick") or {})
    labels = view["bookmaker_by_pick"] = dict(card.get("bookmaker_by_pick") or {})
    sources = view["market_odds_source_by_pick"] = dict(card.get("market_odds_source_by_pick") or {})
    for field, source_field in {"market_odds": "odds_source", **SECONDARY}.items():
        if field == "market_odds":
            prices = {p: snapshot.get(p) for p in PICKS}
            provider = snapshot.get("odds_provider_updated_at")
            if ((snapshot.get("one_x_two_diagnostics") or {}).get("status") != "confirmed"
                    or not fresh_quote(stamp, now, provider)
                    or proportional_devig(prices, PICKS, bookmaker_by_pick=books) is None
                    or not .85 <= sum(1 / float(v) for v in prices.values()) <= 1.35):
                continue
        else:
            prices = {p: v for p, v in (snapshot.get(field) or {}).items()
                      if str(books.get(p) or "").strip() and isinstance(v, (int, float)) and 1.01 < v <= 100}
        old = card.get(field) or {}
        # Never combine opposing sides from different receipts or regress a fresher line.
        if not prices or any(fresh_quote(times.get(p), now) and
                             datetime.fromisoformat(str(times[p]).replace("Z", "+00:00")) >= receipt for p in old):
            continue
        for p in old:
            for metadata in (times, labels, sources):
                metadata.pop(p, None)
        view[field] = prices
        view[source_field] = "sstats"
        for p in prices:
            times[p], labels[p], sources[p] = stamp, books[p], "sstats"
        if field == "market_odds":
            view["one_x_two_diagnostics"] = snapshot["one_x_two_diagnostics"]
            view["odds_provider_updated_at"] = provider
            view["_display_1x2"] = True
        if field == "total_market_odds":
            for name in ("total_market_book_count", "total_market_confirmed"):
                view[name] = snapshot.get(name) or {}
    return view
