"""Prospective non-betting audit of independently modelled football events.

Freeze the first kickoff and observation per fixture, family and audit version. The
recommendation ledger and virtual portfolio are deliberately not involved.
"""
from __future__ import annotations

import math
import re
import random
import sqlite3
from storage.sqlite_session import sqlite_session
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from betting.market_consensus import fresh_card_price
from betting.market_ranking import market_forecast_summary
from config import APP_VERSION
from data.fixture_merge import is_sstats_market_source
from data.fixture_time import fixture_kickoff_local

VERSION = f"market-observation-v1-main-{APP_VERSION}"
PRICE_FLOOR = 1.50
MIN_CONFIDENCE = .65
FAMILIES = ("goals", "btts", "handicap", "corners", "cards")
LABELS = {"goals": "Тотал голов 2.5", "btts": "Обе забьют",
          "handicap": "Фора −1.5 / +1.5", "corners": "Угловые 8.5",
          "cards": "Карточки 3.5"}
PRICE_FIELDS = {"goals": ("total_market_odds", "total_odds_source"),
                "btts": ("btts_market_odds", "btts_odds_source"),
                "handicap": ("asian_handicap_market_odds", "asian_handicap_odds_source"),
                "corners": ("stat_market_odds", "extra_market_source"),
                "cards": ("stat_market_odds", "extra_market_source")}
SCHEMA = """
CREATE TABLE IF NOT EXISTS market_observations (
    fixture_id TEXT NOT NULL, kickoff_at TEXT NOT NULL, version TEXT NOT NULL,
    family TEXT NOT NULL, model_at TEXT NOT NULL, recorded_at TEXT NOT NULL,
    pick TEXT NOT NULL, probability REAL NOT NULL, odds REAL, quote_at TEXT,
    bookmaker TEXT, market_probability REAL, game_id TEXT, actual INTEGER, settled_at TEXT, checked_at TEXT,
    PRIMARY KEY (fixture_id,version,family)
);
CREATE INDEX IF NOT EXISTS idx_market_observation_pending
ON market_observations(family,settled_at,kickoff_at);
"""


def _stamp(value):
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc) if dt.utcoffset() is not None else None
    except (TypeError, ValueError, OverflowError):
        return None


def _number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _handicap(card):
    """Fixed complementary half-lines, never compare arbitrary extreme lines."""
    by_side = {}
    for item in card.get("handicap_reference_forecasts") or card.get("asian_handicap_forecasts") or ():
        if not isinstance(item, dict):
            continue
        pick = str(item.get("pick") or "")
        match = re.fullmatch(r"Ф([12])\s+([+-]?\d+(?:[.,]\d+)?)", pick)
        if not match:
            continue
        side, line = int(match[1]), float(match[2].replace(",", "."))
        if (side, line) not in ((1, -1.5), (2, 1.5)):
            continue
        ps = item.get("probabilities") or {}
        win, loss = _number(ps.get("win")), _number(ps.get("loss"))
        other = [_number(ps.get(k, 0)) for k in ("half_win", "half_loss", "push")]
        if (win is None or loss is None or not 0 < win < 1 or not 0 < loss < 1
                or abs(win + loss - 1) > 1e-6 or any(v is None or abs(v) > 1e-8 for v in other)):
            continue
        if side in by_side:
            return None
        by_side[side] = (pick, win)
    if set(by_side) != {1, 2} or abs(sum(x[1] for x in by_side.values()) - 1) > 1e-6:
        return None
    pick, probability = max(by_side.values(), key=lambda x: x[1])
    selected = 1 if pick.startswith("Ф1 ") else 2
    aliases = []
    for quote_pick in (card.get("asian_handicap_market_odds") or {}):
        match = re.fullmatch(r"Ф([12])\s+([+-]?\d+(?:[.,]\d+)?)", str(quote_pick))
        if match and int(match[1]) == selected and float(match[2].replace(",", ".")) == (-1.5 if selected==1 else 1.5):
            aliases.append(quote_pick)
    if len(aliases) == 1:
        pick = aliases[0]
    # Keep the model observation, but never choose a quote from ambiguous aliases.
    return pick, probability, len(aliases) <= 1


def _opposite_pick(family, pick, quotes):
    if family == "handicap":
        side = 2 if pick.startswith("Ф1 ") else 1
        line = 1.5 if side == 2 else -1.5
        matches = []
        for candidate in quotes:
            m = re.fullmatch(r"Ф([12])\s+([+-]?\d+(?:[.,]\d+)?)", str(candidate))
            if m and int(m[1]) == side and float(m[2].replace(",", ".")) == line:
                matches.append(candidate)
        return matches[0] if len(matches) == 1 else None
    if family == "btts":
        return "BTTS Нет" if pick == "BTTS Да" else "BTTS Да"
    return pick.replace("ТБ", "ТМ") if "ТБ" in pick else pick.replace("ТМ", "ТБ")


def _verified_quote(card, family, pick, now):
    if not pick:
        return None, None, None
    prices, source_field = PRICE_FIELDS[family]
    quotes = card.get(prices) or {}
    price = _number(quotes.get(pick))
    source = (card.get("market_odds_source_by_pick") or {}).get(pick) or card.get(source_field)
    quote_at = _stamp((card.get("odds_received_at_by_pick") or {}).get(pick))
    bookmaker = str((card.get("bookmaker_by_pick") or {}).get(pick) or "").strip()
    if not (price is not None and 1 < price <= 100 and quote_at and bookmaker
            and is_sstats_market_source(source) and fresh_card_price(card, pick, now)):
        return None, None, None
    return price, quote_at, bookmaker


def observations(card, *, recorded_at, timezone_name=None):
    """Build research observations; never infer a price from probabilities."""
    if not isinstance(card, dict) or card.get("model_support_status") != "team_supported":
        return []
    if card.get("model_history_stale"):
        return []
    fixture = str(card.get("forecast_fixture_id") or "")
    kickoff = fixture_kickoff_local(card, timezone_name=timezone_name)
    model_at = _stamp(card.get("model_forecast_at"))
    observed = _stamp(recorded_at)
    if not (fixture.startswith("ind:") and kickoff and model_at and observed
            and model_at <= observed < kickoff):
        return []
    kickoff = kickoff.astimezone(timezone.utc)
    result = []
    # The historic count model uses market-specific history as well as team history.
    for family in FAMILIES:
        quote_unambiguous = True
        if family == "handicap":
            winner = market_forecast_summary(card, "winner")
            pair = _handicap(card) if winner and winner.get("history_sufficient") else None
            if not pair:
                continue
            pick, p, quote_unambiguous = pair
        else:
            summary = market_forecast_summary(card, family)
            if not summary or not summary.get("history_sufficient"):
                continue
            pick, p = summary["pick"], summary["probability"]
        p = _number(p)
        if p is None or not .5 <= p < 1:
            continue
        price, quote_at, bookmaker = _verified_quote(card, family, pick, observed) if quote_unambiguous else (None,None,None)
        market_probability = None
        if price is not None:
            quotes = card.get(PRICE_FIELDS[family][0]) or {}
            opposite = _opposite_pick(family,pick,quotes)
            other_price, other_at, other_book = _verified_quote(card,family,opposite,observed)
            if (other_price and quote_at == other_at and bookmaker.casefold() == other_book.casefold()
                    and .85 <= 1/price + 1/other_price <= 1.35):
                market_probability = (1/price) / (1/price + 1/other_price)
        game = str(card.get("sstats_game_id") or "").strip()
        result.append((fixture, kickoff.isoformat(), VERSION, family, model_at.isoformat(),
                       observed.isoformat(), pick, p, price,
                       quote_at.isoformat() if quote_at else None, bookmaker, market_probability,
                       game if game.isdigit() else None))
    return result


def record(cards, db_path, *, now=None, timezone_name=None):
    """Independent, append-only observation, after a verified pre-match scan."""
    clock = now or datetime.now(timezone.utc)
    rows = [r for c in cards for r in observations(c, recorded_at=clock, timezone_name=timezone_name)]
    if not rows:
        return 0
    with sqlite_session(db_path, timeout=15) as conn:
        conn.executescript(SCHEMA)
        conn.execute("BEGIN IMMEDIATE")
        if now is None:
            clock = datetime.now(timezone.utc)
            rows = [r for c in cards for r in observations(c, recorded_at=clock, timezone_name=timezone_name)]
        before = conn.total_changes
        conn.executemany("""INSERT OR IGNORE INTO market_observations
          (fixture_id,kickoff_at,version,family,model_at,recorded_at,pick,probability,odds,
           quote_at,bookmaker,market_probability,game_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""", rows)
        return conn.total_changes - before


def _rows(db_path):
    with sqlite_session(db_path, timeout=15) as conn:
        conn.row_factory = sqlite3.Row
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_observations'").fetchone():
            return []
        return [dict(r) for r in conn.execute(
            "SELECT * FROM market_observations WHERE version=? ORDER BY recorded_at", (VERSION,))]


def settle_stat_observations(db_path, api_key, *, now=None, limit=4, fetch=None):
    """Bound SStats requests; only normal FT and exact scanned game ID count."""
    if not api_key or not api_key.strip() or limit <= 0:
        return 0
    from data.sstats import sstats_match_statistics
    fetch = fetch or sstats_match_statistics
    clock = now or datetime.now(timezone.utc)
    if clock.utcoffset() is None:
        raise ValueError("now must be timezone aware")
    due = defaultdict(list)
    identities = defaultdict(set)
    for row in _rows(db_path):
        if row["game_id"]:
            identities[row["game_id"]].add((row["fixture_id"], row["kickoff_at"]))
        checked, kickoff = _stamp(row["checked_at"]), _stamp(row["kickoff_at"])
        if (row["family"] in ("corners", "cards") and row["actual"] is None
                and row["game_id"] and kickoff and clock - timedelta(days=14) <= kickoff <= clock - timedelta(hours=2,minutes=15)
                and (not checked or checked <= clock - timedelta(hours=6))):
            due[row["game_id"]].append(row)
    result = 0
    eligible = [(game_id,rows) for game_id,rows in due.items()
                if len(identities[game_id]) == 1]
    # Never let repeatedly missing data consume the entire request budget.
    eligible.sort(key=lambda pair: min(
        (_stamp(r["checked_at"]) or datetime.min.replace(tzinfo=timezone.utc))
        for r in pair[1]
    ))
    for game_id, rows in eligible[:min(int(limit), 4)]:
        try:
            stats = fetch(game_id, api_key)
        except Exception:
            stats = None
        valid = (isinstance(stats, dict) and stats.get("finished") is True
                 and stats.get("status") == 8 and str(stats.get("game_id")) == game_id
                 and str(stats.get("source")) == "sstats")
        with sqlite_session(db_path, timeout=15) as conn:
            for row in rows:
                value = stats.get(row["family"]) if valid else None
                key = (row["fixture_id"], row["kickoff_at"], row["version"], row["family"])
                conn.execute("""UPDATE market_observations SET checked_at=?
                    WHERE fixture_id=? AND kickoff_at=? AND version=? AND family=? AND actual IS NULL""",
                    (clock.isoformat(), *key))
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    cur = conn.execute("""UPDATE market_observations SET actual=?, settled_at=?
                    WHERE fixture_id=? AND kickoff_at=? AND version=? AND family=? AND actual IS NULL""",
                    (value, clock.isoformat(), *key))
                    result += cur.rowcount
    return result


def _hit(row, result):
    family, pick = row["family"], row["pick"]
    if family in ("corners", "cards"):
        n = row["actual"]
        if n is None:
            return None
        return (n > (8.5 if family == "corners" else 3.5)) == ("ТБ" in pick)
    if result is None:
        return None
    hg, ag = result["home_score"], result["away_score"]
    if family == "goals":
        return (hg + ag > 2.5) == (pick == "ТБ 2.5")
    if family == "btts":
        return (hg > 0 and ag > 0) == (pick == "BTTS Да")
    if family == "handicap":
        return (hg - ag > 1.5) == pick.startswith("Ф1 ")
    return None


def report(db_path, forecast_rows, *, now=None):
    """Separate all model observations from frozen strict, exactly priced cohort."""
    from model.forecast_quality import verified_forecast
    clock = now or datetime.now(timezone.utc)
    results, conflicts = {}, set()
    for r in forecast_rows:
        check = verified_forecast(r)
        if check and check[3] <= clock and r.get("home_score") is not None and r.get("away_score") is not None:
            identity = (r["fixture_id"], check[1].astimezone(timezone.utc).isoformat())
            prior = results.get(identity)
            if prior and (prior["home_score"],prior["away_score"]) != (r["home_score"],r["away_score"]):
                conflicts.add(identity)
            results.setdefault(identity, r)
    for identity in conflicts:
        results.pop(identity, None)
    groups = {f: {"observed":0,"settled":0,"hits":0,"strict":0,"strict_settled":0,"strict_hits":0,
                  "strict_days":defaultdict(list),"brier":[],"paired":0,
                  "paired_model_brier":[],"paired_market_brier":[]} for f in FAMILIES}
    for r in _rows(db_path):
        recorded, kickoff = _stamp(r["recorded_at"]), _stamp(r["kickoff_at"])
        ready = _stamp(r["model_at"])
        if not (ready and recorded and kickoff and ready <= recorded < kickoff and recorded <= clock
                and r["family"] in groups and .5 <= r["probability"] < 1):
            continue
        g = groups[r["family"]]
        g["observed"] += 1
        strict = bool(r["odds"] is not None and r["odds"] >= PRICE_FLOOR
                      and r["probability"] >= MIN_CONFIDENCE)
        g["strict"] += strict
        res = results.get((r["fixture_id"],r["kickoff_at"]))
        stat_time = _stamp(r["settled_at"])
        if r["family"] in ("corners", "cards") and not (stat_time and kickoff < stat_time <= clock):
            hit = None
        else:
            hit = _hit(r,res)
        if hit is None:
            continue
        g["settled"] += 1
        g["hits"] += bool(hit)
        g["brier"].append((r["probability"] - int(hit)) ** 2)
        if r["market_probability"] is not None:
            g["paired"] += 1
            g["paired_model_brier"].append((r["probability"] - int(hit))**2)
            g["paired_market_brier"].append((r["market_probability"] - int(hit))**2)
        if strict:
            g["strict_settled"] += 1
            g["strict_hits"] += bool(hit)
            g["strict_days"][r["fixture_id"].split(":")[1]].append(int(hit))
    out = []
    for family, g in groups.items():
        brier = g.pop("brier")
        mb = g.pop("paired_model_brier")
        pb = g.pop("paired_market_brier")
        by_day = g.pop("strict_days")
        days = len(by_day)
        interval = None
        if g["strict_settled"] >= 200 and days >= 20:
            clusters = [(sum(v), len(v)) for _, v in sorted(by_day.items())]
            rng = random.Random(4808)
            rates = []
            for _ in range(1000):
                chosen = rng.choices(clusters, k=days)
                rates.append(sum(x[0] for x in chosen) / sum(x[1] for x in chosen))
            rates.sort()
            interval = (rates[25], rates[974])
        out.append({"family":family,**g,"strict_days":days,"strict_interval":interval,
                    "brier":sum(brier)/len(brier) if brier else None,
                    "paired_model_brier":sum(mb)/len(mb) if mb else None,
                    "paired_market_brier":sum(pb)/len(pb) if pb else None})
    return out
