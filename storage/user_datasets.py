"""Durable storage for user-imported historical CSV datasets.

The raw parsed rows are stored in the same SQLite database as the forecast
ledgers so encrypted database backups also protect the training/context inputs.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from contextlib import contextmanager
import sqlite3
from storage.sqlite_session import sqlite_session
from datetime import datetime, timezone
from typing import Any, Iterator

from config import DB_FILE
from storage.sqlite_json import decode_sqlite_json, pack_sqlite_json

log = logging.getLogger("user_datasets")

ALLOWED_DATASETS = {
    "custom_historical_match_rows",
    "historical_context_rows",
}
MAX_DATASET_ROWS = 250_000
MAX_DATASET_BYTES = 75 * 1024 * 1024


def pack_backup_user_datasets(connection: sqlite3.Connection) -> bool:
    """Pack imported archives in a backup copy. Their hashes remain over the original JSON."""
    if connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='user_datasets'"
    ).fetchone() is None:
        return False
    names = connection.execute(
        "SELECT dataset_key FROM user_datasets WHERE typeof(payload_json)='text'"
    ).fetchall()
    changed = False
    with connection:
        for (name,) in names:
            payload = connection.execute(
                "SELECT payload_json FROM user_datasets WHERE dataset_key=?", (name,)
            ).fetchone()[0]
            packed = pack_sqlite_json(payload, max_bytes=MAX_DATASET_BYTES)
            if isinstance(packed, bytes):
                connection.execute("UPDATE user_datasets SET payload_json=? WHERE dataset_key=?", (packed, name))
                changed = True
    return changed


@contextmanager
def _connect(db_path: str = DB_FILE):
    with sqlite_session(db_path, timeout=20, rows=True) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS user_datasets (
                dataset_key TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                row_count INTEGER NOT NULL CHECK(row_count >= 0),
                sha256 TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        yield connection


def _utf8_digest(payload: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    for start in range(0, len(payload), 1024 * 1024):
        chunk = payload[start:start + 1024 * 1024].encode("utf-8")
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


def user_dataset_metadata(dataset_key: str, *, db_path: str = DB_FILE) -> dict:
    name = str(dataset_key or "").strip()
    if name not in ALLOWED_DATASETS:
        raise ValueError(f"Unsupported user dataset: {name!r}")
    with _connect(db_path) as connection:
        row = connection.execute(
            "SELECT row_count, sha256, updated_at FROM user_datasets WHERE dataset_key=?", (name,)
        ).fetchone()
    return dict(row) if row is not None else {"row_count": 0, "sha256": "", "updated_at": ""}


def save_user_dataset(
    dataset_key: str,
    rows: object,
    *,
    db_path: str = DB_FILE,
) -> dict[str, Any]:
    """Validate and atomically replace one approved imported dataset."""
    name = str(dataset_key or "").strip()
    if name not in ALLOWED_DATASETS:
        raise ValueError(f"Unsupported user dataset: {name!r}")
    if not isinstance(rows, list):
        raise ValueError("User dataset must be a list of row objects")
    if len(rows) > MAX_DATASET_ROWS:
        raise ValueError("User dataset exceeds the maximum row count")
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("Every user dataset row must be an object")

    try:
        payload = json.dumps(
            rows, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("User dataset contains unsupported or non-finite values") from exc
    digest, size = _utf8_digest(payload)
    if size > MAX_DATASET_BYTES:
        raise ValueError("User dataset exceeds the 75 MB storage limit")
    updated_at = datetime.now(timezone.utc).isoformat()

    with _connect(db_path) as connection:
        connection.execute(
            """
            INSERT INTO user_datasets(dataset_key, payload_json, row_count, sha256, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(dataset_key) DO UPDATE SET
                payload_json=excluded.payload_json,
                row_count=excluded.row_count,
                sha256=excluded.sha256,
                updated_at=excluded.updated_at
            """,
            (name, payload, len(rows), digest, updated_at),
        )
    return {
        "dataset_key": name,
        "row_count": len(rows),
        "bytes": size,
        "sha256": digest,
        "updated_at": updated_at,
    }


def _verified_payload(
    dataset_key: str, *, db_path: str, expected_digest: str | None = None,
) -> tuple[str, int]:
    name = str(dataset_key or "").strip()
    if name not in ALLOWED_DATASETS:
        raise ValueError(f"Unsupported user dataset: {name!r}")
    with _connect(db_path) as connection:
        row = connection.execute(
            "SELECT payload_json, row_count, sha256 FROM user_datasets WHERE dataset_key=?",
            (name,),
        ).fetchone()
    if row is None:
        if expected_digest is not None:
            raise ValueError(f"Stored user dataset {name!r} changed since metadata was read")
        return "[]", 0
    payload = decode_sqlite_json(row["payload_json"], max_bytes=MAX_DATASET_BYTES)
    digest, size = _utf8_digest(payload)
    expected_count = int(row["row_count"])
    if size > MAX_DATASET_BYTES or digest != str(row["sha256"]):
        raise ValueError(f"Stored user dataset {name!r} failed its SHA-256 integrity check")
    if expected_digest is not None and digest != expected_digest:
        raise ValueError(f"Stored user dataset {name!r} changed since metadata was read")
    return payload, expected_count


def load_user_dataset(
    dataset_key: str,
    *,
    db_path: str = DB_FILE,
) -> list[dict]:
    """Load a saved dataset and verify its content hash."""
    payload, expected_count = _verified_payload(dataset_key, db_path=db_path)
    data = json.loads(payload)
    del payload
    if not isinstance(data, list) or len(data) != expected_count:
        raise ValueError(f"Stored user dataset {dataset_key!r} has inconsistent row metadata")
    if any(not isinstance(item, dict) for item in data):
        raise ValueError(f"Stored user dataset {dataset_key!r} contains invalid rows")
    return data


_JSON_SPACE = re.compile(r"[ \t\n\r]*")


def iter_user_dataset(
    dataset_key: str, *, db_path: str = DB_FILE, expected_digest: str | None = None,
) -> Iterator[dict]:
    """Parse a verified JSON array one row at a time.

    Consumers must finish iteration before caching or publishing their computation:
    malformed rows, trailing data and inconsistent row counts fail the iteration.
    The digest is checked before yielding anything so metadata-payload races
    cannot cache a new archive under an old archive's digest.
    """
    payload, count = _verified_payload(
        dataset_key, db_path=db_path, expected_digest=expected_digest,
    )
    skip = lambda i: _JSON_SPACE.match(payload, i).end()
    decoder = json.JSONDecoder()
    pos = skip(0)
    if payload[pos:pos + 1] != "[":
        raise ValueError("Stored dataset is not a JSON array")
    pos = skip(pos + 1)
    rows = 0
    if payload[pos:pos + 1] != "]":
        while True:
            item, pos = decoder.raw_decode(payload, pos)
            rows += 1
            if not isinstance(item, dict):
                raise ValueError("Stored dataset contains invalid rows")
            if rows > count:
                raise ValueError("Stored dataset has inconsistent row metadata")
            yield item
            pos = skip(pos)
            token = payload[pos:pos + 1]
            if token == "]":
                break
            if token != ",":
                raise ValueError("Stored dataset has invalid array syntax")
            pos = skip(pos + 1)
    if rows != count or skip(pos + 1) != len(payload):
        raise ValueError("Stored dataset has inconsistent row metadata or trailing data")


def _dataset_row_identity(dataset_key: str, row: dict) -> tuple[str, ...] | None:
    """Stable append-only identity for imported historical/context observations."""
    if dataset_key == "custom_historical_match_rows":
        stamp = str(row.get("Date") or row.get("date") or row.get("date_iso") or "").strip()[:10]
        division = str(row.get("Div") or row.get("division") or "").strip().casefold()
        home = str(row.get("HomeTeam") or row.get("home_team") or "").strip()
        away = str(row.get("AwayTeam") or row.get("away_team") or "").strip()
        if not (stamp and division and home and away):
            return None
        try:
            from data.team_names import normalize_team
            home_key = normalize_team(home) or home.casefold()
            away_key = normalize_team(away) or away.casefold()
        except Exception:
            home_key, away_key = home.casefold(), away.casefold()
        return ("match", division, stamp, str(home_key).casefold(), str(away_key).casefold())
    if dataset_key == "historical_context_rows":
        fixture = str(row.get("fixture_id") or "").strip()
        observed = str(row.get("observed_at") or "").strip()
        if not fixture or not observed:
            return None
        try:
            parsed = datetime.fromisoformat(observed.replace("Z", "+00:00"))
            if parsed.tzinfo is not None:
                observed = parsed.astimezone(timezone.utc).isoformat()
        except ValueError:
            pass
        return ("context", fixture.casefold(), observed)
    return None


def _meaningful(value: Any) -> bool:
    return value is not None and not (isinstance(value, str) and not value.strip())


def _same_dataset_value(left: Any, right: Any) -> bool:
    if not _meaningful(left) or not _meaningful(right):
        return True
    try:
        left_number, right_number = float(left), float(right)
        if left_number == left_number and right_number == right_number:
            return left_number == right_number
    except (TypeError, ValueError, OverflowError):
        pass
    return str(left).strip().casefold() == str(right).strip().casefold()


def merge_user_dataset(
    dataset_key: str,
    rows: object,
    *,
    db_path: str = DB_FILE,
) -> dict[str, Any]:
    """Append imported rows without deleting prior history or overwriting conflicts.

    Duplicate match/context identities only fill previously blank fields. Conflicting
    final scores or already-populated observations remain unchanged and are counted.
    """
    name = str(dataset_key or "").strip()
    if name not in ALLOWED_DATASETS:
        raise ValueError(f"Unsupported user dataset: {name!r}")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Merged dataset rows must be a list of row objects")
    if len(rows) > MAX_DATASET_ROWS:
        raise ValueError("Incoming dataset exceeds the maximum row count")

    incoming = [dict(row) for row in rows]
    with _connect(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        stored = connection.execute(
            "SELECT payload_json,row_count,sha256 FROM user_datasets WHERE dataset_key=?",
            (name,),
        ).fetchone()
        existing_rows: list[dict] = []
        if stored is not None:
            stored_payload = decode_sqlite_json(stored["payload_json"], max_bytes=MAX_DATASET_BYTES)
            digest_old, size_old = _utf8_digest(stored_payload)
            if size_old > MAX_DATASET_BYTES or digest_old != str(stored["sha256"]):
                connection.rollback()
                raise ValueError(f"Stored user dataset {name!r} failed its SHA-256 integrity check")
            expected_count = int(stored["row_count"])
            del stored
            old_payload = json.loads(stored_payload)
            del stored_payload
            if not isinstance(old_payload, list) or len(old_payload) != expected_count:
                connection.rollback()
                raise ValueError(f"Stored user dataset {name!r} has inconsistent row metadata")
            if any(not isinstance(row, dict) for row in old_payload):
                connection.rollback()
                raise ValueError(f"Stored user dataset {name!r} contains invalid rows")
            existing_rows = old_payload

        merged = list(existing_rows)
        by_identity: dict[tuple[str, ...], dict] = {}
        for row in merged:
            identity = _dataset_row_identity(name, row)
            if identity is not None:
                by_identity.setdefault(identity, row)

        added = enriched = duplicates = conflicts = invalid_identity = 0
        protected_fields = (
            {"FTHG", "FTAG", "home_goals", "away_goals"}
            if name == "custom_historical_match_rows" else
            {"kickoff_at", "result", "settled_at"}
        )
        for row in incoming:
            identity = _dataset_row_identity(name, row)
            if identity is None:
                invalid_identity += 1
                continue
            previous = by_identity.get(identity)
            if previous is None:
                by_identity[identity] = row
                merged.append(row)
                added += 1
                continue
            duplicates += 1
            result_conflict = any(
                _meaningful(previous.get(field))
                and _meaningful(row.get(field))
                and not _same_dataset_value(previous.get(field), row.get(field))
                for field in protected_fields
            )
            if result_conflict:
                conflicts += 1
                continue
            changed = False
            row_conflict = False
            for field, value in row.items():
                if not _meaningful(previous.get(field)) and _meaningful(value):
                    previous[field] = value
                    changed = True
                elif (
                    _meaningful(previous.get(field)) and _meaningful(value)
                    and not _same_dataset_value(previous.get(field), value)
                ):
                    row_conflict = True
            if changed:
                enriched += 1
            if row_conflict:
                conflicts += 1

        if name == "custom_historical_match_rows":
            merged.sort(key=lambda row: (
                str(row.get("Date") or row.get("date") or ""),
                str(row.get("Div") or row.get("division") or ""),
                str(row.get("HomeTeam") or row.get("home_team") or "").casefold(),
                str(row.get("AwayTeam") or row.get("away_team") or "").casefold(),
            ))
        else:
            merged.sort(key=lambda row: (
                str(row.get("kickoff_at") or ""),
                str(row.get("observed_at") or ""),
                str(row.get("fixture_id") or ""),
            ))

        if len(merged) > MAX_DATASET_ROWS:
            connection.rollback()
            raise ValueError("Merged dataset exceeds the maximum row count")
        payload = json.dumps(
            merged, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        )
        digest, size = _utf8_digest(payload)
        if size > MAX_DATASET_BYTES:
            connection.rollback()
            raise ValueError("Merged dataset exceeds the 75 MB storage limit")
        updated_at = datetime.now(timezone.utc).isoformat()
        connection.execute(
            """
            INSERT INTO user_datasets(dataset_key,payload_json,row_count,sha256,updated_at)
            VALUES (?,?,?,?,?)
            ON CONFLICT(dataset_key) DO UPDATE SET
                payload_json=excluded.payload_json,
                row_count=excluded.row_count,
                sha256=excluded.sha256,
                updated_at=excluded.updated_at
            """,
            (name, payload, len(merged), digest, updated_at),
        )
        connection.commit()

    return {
        "dataset_key": name,
        "row_count": len(merged),
        "added_rows": added,
        "enriched_rows": enriched,
        "duplicate_rows": duplicates,
        "conflicts": conflicts,
        "invalid_identity_rows": invalid_identity,
        "bytes": size,
        "sha256": digest,
        "updated_at": updated_at,
    }


def export_user_datasets(*, db_path: str = DB_FILE) -> list[dict]:
    """Return verified datasets for the downloadable forecast audit archive."""
    with _connect(db_path) as connection:
        keys = [
            str(row[0]) for row in connection.execute(
                "SELECT dataset_key FROM user_datasets ORDER BY dataset_key"
            ).fetchall()
        ]
    exported = []
    for key in keys:
        rows = load_user_dataset(key, db_path=db_path)
        exported.append({
            "dataset_key": key,
            "rows": rows,
        })
    return exported
