"""Encrypted, chunked SQLite backup for Streamlit Community Cloud.

The source SQLite database remains local for fast transactional writes. A snapshot
is encrypted before it is written to an unlisted GitHub Gist. Restore is automatic
only when the local database is missing or contains no user rows.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import logging
import os
import shutil
import sqlite3
from storage.sqlite_session import sqlite_session
import tempfile
import zlib
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests
from cryptography.fernet import Fernet, InvalidToken

from config import DB_FILE
from model.scan_ledger import (
    COMPLETED_SCAN_DETAILS_LIMIT, EXPIRED_SCAN_RUN_IDS, SCAN_DETAIL_KEYS,
    pack_backup_card_batch, pack_backup_scan_details, prune_completed_scan_details,
)
from storage.sqlite_json import MAX_APP_STATE_BYTES, decode_sqlite_json, pack_sqlite_json
from storage.user_datasets import pack_backup_user_datasets

log = logging.getLogger("remote_backup")

GITHUB_API = "https://api.github.com"
MANIFEST_NAME = "neuro_db_manifest.json"
PART_PREFIX = "neuro_db_part_"
PART_BYTES = 800_000  # Fernet token is already ASCII, below the 1 MB Gist inline file limit.
# The Gist REST API lists up to 300 files. This bounds the encrypted upload to
# under 100 MiB, within the same private Gist and the existing SQLite limit.
MAX_PARTS = 128
MAX_SQLITE_BYTES = 200 * 1024 * 1024
MAX_ENCRYPTED_BYTES = PART_BYTES * MAX_PARTS
REQUEST_TIMEOUT = (5, 20)
BACKUP_UPLOAD_TIMEOUT = (5, 60)
MANAGED_GIST_DESCRIPTION = "Sport-AI-Pro13 encrypted history backup"
MANAGED_GIST_MARKER = "sport_ai_pro13_backup_marker.txt"
MANAGED_GIST_MARKER_CONTENT = (
    "Managed automatically by Sport-AI-Pro13. Keep this Secret Gist non-public."
)
BACKUP_KEY_CONTEXT = b"Sport-AI-Pro13/remote-backup/v1:"
_BACKUP_WRITE_LOCK = Lock()
_RESTORE_LOCK = Lock()


def _secret(name: str) -> str:
    value = str(os.environ.get(name, "") or "").strip()
    if value:
        return value
    try:
        import streamlit as st
        return str(st.secrets.get(name, "") or "").strip()
    except Exception:
        return ""


def generate_backup_key() -> str:
    """Generate a Fernet key for Streamlit Secrets; never persist it in the repo."""
    return Fernet.generate_key().decode("ascii")


def _credentials() -> tuple[str, str, str]:
    """Read legacy settings or derive a stable encryption key from the sole token."""
    gist_id = _secret("GIST_ID")
    token = _secret("GITHUB_TOKEN")
    key = _secret("NEURO_BACKUP_KEY")
    if not key and token:
        # In one-secret mode, the fine-grained Gist token is also the key material.
        # Keep the token stable: rotating it changes the derived key and old backups
        # cannot be decrypted. Legacy explicit NEURO_BACKUP_KEY remains supported.
        digest = hashlib.sha256(BACKUP_KEY_CONTEXT + token.encode("utf-8")).digest()
        key = base64.urlsafe_b64encode(digest).decode("ascii")
    return gist_id, token, key


def _headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
    }


def _find_managed_gist(token: str) -> dict[str, Any] | None:
    """Find this app's Secret Gist without requiring a separately stored GIST_ID."""
    page = 1
    while page <= 10:
        response = requests.get(
            f"{GITHUB_API}/gists",
            headers=_headers(token),
            params={"per_page": 100, "page": page},
            timeout=REQUEST_TIMEOUT,
        )
        if response.status_code != 200:
            raise RuntimeError(f"GitHub Gist list failed: HTTP {response.status_code}")
        payload = response.json()
        if not isinstance(payload, list):
            raise RuntimeError("GitHub Gist list returned an invalid response")
        for item in payload:
            if not isinstance(item, dict):
                continue
            files = item.get("files") or {}
            if (
                item.get("public") is False
                and item.get("description") == MANAGED_GIST_DESCRIPTION
                and MANAGED_GIST_MARKER in files
                and item.get("id")
            ):
                return item
        if len(payload) < 100:
            return None
        page += 1
    raise RuntimeError("More than 1,000 Gists found; set GIST_ID explicitly")


def _create_managed_gist(token: str) -> str:
    """Create the app's own unlisted Gist once the user supplies a Gist token."""
    response = requests.post(
        f"{GITHUB_API}/gists",
        headers=_headers(token),
        json={
            "description": MANAGED_GIST_DESCRIPTION,
            "public": False,
            "files": {
                MANAGED_GIST_MARKER: {"content": MANAGED_GIST_MARKER_CONTENT},
            },
        },
        timeout=REQUEST_TIMEOUT,
    )
    if response.status_code != 201:
        raise RuntimeError(f"GitHub Secret Gist creation failed: HTTP {response.status_code}")
    payload = response.json()
    gist_id = str(payload.get("id") or "").strip() if isinstance(payload, dict) else ""
    if not gist_id or payload.get("public") is not False:
        raise PermissionError("GitHub did not confirm the new Gist is non-public")
    return gist_id


def _resolve_gist_id(gist_id: str, token: str, *, create: bool = False) -> str:
    """Use a configured legacy ID, discover an existing managed Gist, or create one."""
    if gist_id:
        return gist_id
    existing = _find_managed_gist(token)
    if existing:
        return str(existing["id"])
    if create:
        return _create_managed_gist(token)
    return ""


def _get_gist(gist_id: str, token: str) -> dict[str, Any]:
    response = requests.get(
        f"{GITHUB_API}/gists/{gist_id}",
        headers=_headers(token),
        timeout=REQUEST_TIMEOUT,
    )
    if response.status_code != 200:
        raise RuntimeError(f"GitHub Gist read failed: HTTP {response.status_code}")
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError("GitHub Gist returned an invalid response")
    # The database is personal and may contain bank history and bet decisions.
    # A public Gist is never accepted for backup or restore.
    if payload.get("public") is not False:
        raise PermissionError(
            "Gist is public or its visibility could not be verified; backup refused"
        )
    return payload


def _fernet(key: str) -> Fernet:
    if not key:
        raise ValueError("NEURO_BACKUP_KEY is not configured")
    try:
        return Fernet(key.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        raise ValueError("NEURO_BACKUP_KEY is not a valid Fernet key") from exc


def _assert_backup_does_not_regress(
    previous: dict[str, int], current: dict[str, int],
) -> None:
    """Never replace an older remote backup with a database missing prior rows."""
    missing = {
        table: (int(previous_count), int(current.get(table, 0)))
        for table, previous_count in previous.items()
        if int(current.get(table, 0)) < int(previous_count)
    }
    if missing:
        detail = ", ".join(
            f"{table} {old}->{new}" for table, (old, new) in sorted(missing.items())
        )
        raise ValueError(
            "Local SQLite contains fewer rows than the verified remote backup; "
            "remote data was preserved (" + detail + ")"
        )


def _assert_retained_scan_details(previous_raw, raw, previous_counts, counts):
    """Only expired completed runs may lose detail rows across backups."""
    tables = [table for table in SCAN_DETAIL_KEYS if previous_counts.get(table)]
    if not tables:
        return
    with _sqlite_image_path(raw) as current, _sqlite_image_path(previous_raw) as previous:
        with closing(sqlite3.connect(current.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            conn.execute("ATTACH DATABASE ? AS previous", (previous.resolve().as_uri() + "?mode=ro",))
            for table in tables:
                if table not in counts:
                    raise ValueError(f"Local SQLite is missing {table}; remote data was preserved")
                same_key = " AND ".join(f"new.{field}=old.{field}" for field in SCAN_DETAIL_KEYS[table])
                missing = conn.execute(
                    f"""
                    WITH expired AS ({EXPIRED_SCAN_RUN_IDS})
                    SELECT 1 FROM previous.{table} AS old
                    WHERE old.scan_run_id NOT IN (SELECT scan_run_id FROM expired)
                      AND NOT EXISTS (SELECT 1 FROM main.{table} AS new WHERE {same_key})
                    LIMIT 1
                    """,
                    (COMPLETED_SCAN_DETAILS_LIMIT,),
                ).fetchone()
                if missing:
                    raise ValueError(f"Local SQLite is missing retained {table} rows; remote data was preserved")


def _pack_dashboard_state(conn: sqlite3.Connection) -> bool:
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone() is None:
        return False
    row = conn.execute("SELECT value FROM meta WHERE key='app_state_json'").fetchone()
    if not row or not isinstance(row[0], str):
        return False
    packed = pack_sqlite_json(row[0], max_bytes=MAX_APP_STATE_BYTES)
    if isinstance(packed, str):
        return False
    with conn:
        conn.execute("UPDATE meta SET value=? WHERE key='app_state_json'", (packed,))
    return True


def _snapshot_sqlite_file(db_path: str | os.PathLike, snapshot_path: Path) -> dict[str, int]:
    """Create and validate a compacted SQLite file without reading it into heap memory."""
    source = Path(db_path)
    if not source.is_file():
        raise FileNotFoundError(f"SQLite database does not exist: {source.name}")
    source_uri = source.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(snapshot_path, timeout=15)) as dst:
        with closing(sqlite3.connect(source_uri, uri=True, timeout=15)) as src:
            src.backup(dst)
        dst.execute("PRAGMA journal_mode=DELETE")
        with dst:
            prune_completed_scan_details(dst)
        if dst.execute("PRAGMA freelist_count").fetchone()[0]:
            dst.execute("VACUUM")
        # Packing every card individually can more than double the gzip payload.
        # Try a limited batch before resorting to full per-row compression.
        for pack in (_pack_dashboard_state, pack_backup_user_datasets,
                     pack_backup_card_batch, pack_backup_scan_details):
            if snapshot_path.stat().st_size <= MAX_SQLITE_BYTES:
                break
            if pack(dst):
                dst.execute("VACUUM")
        size = snapshot_path.stat().st_size
        if size > MAX_SQLITE_BYTES:
            details = ""
            try:
                tables = dst.execute(
                    "SELECT name, SUM(pgsize) FROM dbstat GROUP BY name ORDER BY 2 DESC LIMIT 3"
                ).fetchall()
                details = "; largest: " + ", ".join(f"{name} {n / 1048576:.1f} MiB" for name, n in tables)
            except sqlite3.DatabaseError:
                pass
            raise ValueError(
                f"Compacted SQLite snapshot is {size / 1048576:.1f} MiB; "
                f"limit {MAX_SQLITE_BYTES / 1048576:.1f} MiB{details}"
            )
    return _validate_sqlite_file(snapshot_path)


def _snapshot_sqlite(db_path: str | os.PathLike) -> bytes:
    # The explicit manual download API still returns bytes.
    with tempfile.TemporaryDirectory(prefix="neuro-db-") as directory:
        snapshot_path = Path(directory) / "snapshot.sqlite"
        _snapshot_sqlite_file(db_path, snapshot_path)
        return snapshot_path.read_bytes()


@contextmanager
def _sqlite_image_path(image: bytes | Path):
    """Borrow a disk-backed image, or privately spool a legacy byte image."""
    if isinstance(image, Path):
        yield image
        return
    with tempfile.TemporaryDirectory(prefix="neuro-image-") as directory:
        path = Path(directory) / "image.sqlite"
        path.write_bytes(image)
        yield path


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _gzip_sqlite_file(path: Path) -> bytes:
    """Only hold the compressed bytes, not the uncompressed SQLite image."""
    with io.BytesIO() as buffer:
        with path.open("rb") as source, gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=6) as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        return buffer.getvalue()


def _validate_sqlite_file(path: Path) -> dict[str, int]:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=15)) as conn:
        result = conn.execute("PRAGMA integrity_check").fetchone()
        if not result or str(result[0]).casefold() != "ok":
            raise ValueError("SQLite integrity_check failed")
        tables = [
            str(row[0]) for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        counts = {}
        for table in tables:
            safe_table = table.replace('"', '""')
            counts[table] = int(
                conn.execute(f'SELECT COUNT(*) FROM "{safe_table}"').fetchone()[0]
            )
        return counts


def _validate_sqlite_bytes(raw: bytes) -> dict[str, int]:
    with _sqlite_image_path(raw) as path:
        return _validate_sqlite_file(path)


def _database_has_user_rows(db_path: str | os.PathLike) -> bool:
    path = Path(db_path)
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        uri = path.resolve().as_uri() + "?mode=ro"
        with sqlite_session(uri, uri=True, timeout=5) as conn:
            tables = [
                str(row[0]) for row in conn.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
            for table in tables:
                safe_table = table.replace('"', '""')
                if conn.execute(
                    f'SELECT 1 FROM "{safe_table}" LIMIT 1'
                ).fetchone():
                    return True
        return False
    except sqlite3.DatabaseError:
        # Never overwrite a present but unreadable database automatically.
        return True


def _bounded_gzip_decompress(payload: bytes, *, max_bytes: int) -> bytes:
    """Decompress one gzip member without allowing output beyond max_bytes."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise ValueError("Uploaded SQLite backup must be gzip bytes")
    if isinstance(max_bytes, bool) or int(max_bytes) < 0:
        raise ValueError("Invalid SQLite backup size limit")
    # Check the supplied buffer length before copying it into a bytes object.
    if len(payload) > int(max_bytes) + 1024 * 1024:
        raise ValueError("Uploaded SQLite backup exceeds the safety limit")
    compressed = bytes(payload)
    try:
        decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        raw = decoder.decompress(compressed, int(max_bytes) + 1)
    except zlib.error as exc:
        raise ValueError("Uploaded SQLite backup is not a valid gzip stream") from exc
    if len(raw) > int(max_bytes) or decoder.unconsumed_tail:
        raise ValueError("Uploaded SQLite backup exceeds the safety limit")
    if not decoder.eof or decoder.unused_data:
        raise ValueError("Uploaded SQLite backup is truncated or contains trailing data")
    return raw


def create_sqlite_backup_bytes(db_path: str | os.PathLike = DB_FILE) -> bytes:
    """Return a portable gzip-compressed SQLite snapshot for manual download."""
    with tempfile.TemporaryDirectory(prefix="neuro-download-") as directory:
        path = Path(directory) / "current.sqlite"
        _snapshot_sqlite_file(db_path, path)
        return _gzip_sqlite_file(path)


def restore_sqlite_backup_bytes(
    payload: bytes,
    db_path: str | os.PathLike = DB_FILE,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Restore a manual .sqlite.gz backup after integrity validation."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _RESTORE_LOCK, tempfile.TemporaryDirectory(dir=target.parent) as directory:
        temporary = Path(directory) / "checked.sqlite"
        _bounded_gzip_decompress_file(payload, temporary, max_bytes=MAX_SQLITE_BYTES)
        counts = _validate_sqlite_file(temporary)
        size = temporary.stat().st_size
        if target.exists() and _database_has_user_rows(target) and not overwrite:
            raise FileExistsError("Local SQLite database contains data; explicit overwrite is required")
        for suffix in ("-wal", "-shm"):
            Path(str(target) + suffix).unlink(missing_ok=True)
        os.replace(temporary, target)
    return {"restored": True, "bytes": size, "tables": counts}


def _read_text_file(files: dict, name: str, token: str) -> str:
    item = files.get(name)
    if not isinstance(item, dict):
        raise FileNotFoundError(f"Backup file {name} is missing from Gist")
    content = item.get("content")
    if item.get("truncated") or (content is None and item.get("raw_url")):
        raw_url = str(item.get("raw_url") or "")
        if not raw_url.startswith("https://gist.githubusercontent.com/"):
            raise ValueError("Backup file has no trusted GitHub raw URL")
        response = requests.get(raw_url, headers=_headers(token), timeout=REQUEST_TIMEOUT)
        if response.status_code != 200:
            raise RuntimeError(f"GitHub Gist file download failed: HTTP {response.status_code}")
        content = response.text
    if not isinstance(content, str):
        raise ValueError(f"Backup file {name} has no text content")
    return content


def _manifest_from_gist(gist: dict, token: str) -> dict[str, Any] | None:
    files = gist.get("files") or {}
    if MANIFEST_NAME not in files:
        return None
    manifest = json.loads(_read_text_file(files, MANIFEST_NAME, token))
    if not isinstance(manifest, dict) or manifest.get("format") != "neuro-sqlite-fernet-chunks-v1":
        raise ValueError("Unsupported remote SQLite backup format")
    parts = int(manifest.get("parts") or 0)
    if not 1 <= parts <= MAX_PARTS:
        raise ValueError("Remote SQLite backup has an invalid part count")
    return manifest


def _bounded_gzip_decompress_file(payload: bytes, path: Path, *, max_bytes: int) -> None:
    """Stream one bounded gzip member to disk; reject trailing members and bombs."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise ValueError("Uploaded SQLite backup must be gzip bytes")
    if isinstance(max_bytes, bool) or int(max_bytes) < 0:
        raise ValueError("Invalid SQLite backup size limit")
    max_bytes = int(max_bytes)
    if len(payload) > max_bytes + 1024 * 1024:
        raise ValueError("Uploaded SQLite backup exceeds the safety limit")
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    written = 0
    block = 1024 * 1024
    try:
        with path.open("wb") as target:
            for offset in range(0, len(payload), block):
                pending = memoryview(payload)[offset:offset + block]
                while pending:
                    if decoder.eof:
                        raise ValueError("Uploaded SQLite backup is truncated or contains trailing data")
                    raw = decoder.decompress(pending, min(block, max_bytes - written + 1))
                    written += len(raw)
                    if written > max_bytes:
                        raise ValueError("Uploaded SQLite backup exceeds the safety limit")
                    target.write(raw)
                    if decoder.unused_data:
                        raise ValueError("Uploaded SQLite backup is truncated or contains trailing data")
                    pending = decoder.unconsumed_tail
            # The last call can have produced the full output limit while zlib
            # still has output waiting internally, even with no input left.
            while not decoder.eof:
                raw = decoder.decompress(b"", min(block, max_bytes - written + 1))
                if not raw:
                    break
                written += len(raw)
                if written > max_bytes:
                    raise ValueError("Uploaded SQLite backup exceeds the safety limit")
                target.write(raw)
            if not decoder.eof or decoder.unused_data:
                raise ValueError("Uploaded SQLite backup is truncated or contains trailing data")
    except zlib.error as exc:
        raise ValueError("Uploaded SQLite backup is not a valid gzip stream") from exc


def _decode_remote_snapshot_file(
    gist: dict, token: str, key: str, path: Path,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Decrypt and fully validate a remote snapshot into a private scratch file."""
    files = gist.get("files") or {}
    manifest = _manifest_from_gist(gist, token)
    if manifest is None:
        raise FileNotFoundError("Remote SQLite backup does not exist")
    # Validate declared sizes before joining attacker-controlled Gist contents.
    raw_bytes = manifest.get("raw_bytes")
    if isinstance(raw_bytes, bool) or not isinstance(raw_bytes, int):
        raise ValueError("Remote SQLite backup has an invalid raw size")
    if raw_bytes < 0 or raw_bytes > MAX_SQLITE_BYTES:
        raise ValueError("Remote SQLite backup exceeds the safety limit")
    encrypted_bytes = manifest.get("encrypted_bytes")
    if isinstance(encrypted_bytes, bool) or not isinstance(encrypted_bytes, int):
        raise ValueError("Remote SQLite backup has an invalid encrypted size")
    if encrypted_bytes <= 0 or encrypted_bytes > MAX_ENCRYPTED_BYTES:
        raise ValueError("Remote SQLite backup exceeds the encrypted size limit")

    fernet = _fernet(key)
    def read_part(index):
        filename = f"{PART_PREFIX}{index:03d}.txt"
        part = _read_text_file(files, filename, token)
        if len(part) > PART_BYTES:
            raise ValueError("Remote SQLite backup part exceeds the safety limit")
        try:
            return part.encode("ascii")
        except UnicodeEncodeError as exc:
            raise ValueError("Remote SQLite backup contains invalid encoded data") from exc

    # The API omits inline content on large Gists. Fetch a bounded window in
    # parallel, preserving part order and verifying the full ciphertext below.
    count = int(manifest["parts"])
    with io.BytesIO() as buffer, ThreadPoolExecutor(max_workers=3) as pool:
        for start in range(0, count, 3):
            for part in pool.map(read_part, range(start, min(start + 3, count))):
                if buffer.tell() + len(part) > MAX_ENCRYPTED_BYTES:
                    raise ValueError("Remote SQLite backup exceeds the encrypted size limit")
                buffer.write(part)
        encrypted = buffer.getvalue()
    if len(encrypted) != encrypted_bytes:
        raise ValueError("Remote SQLite backup encrypted size does not match its manifest")
    if hashlib.sha256(encrypted).hexdigest() != manifest.get("encrypted_sha256"):
        raise ValueError("Remote SQLite backup encrypted checksum mismatch")
    del part
    compressed = fernet.decrypt(encrypted)
    del encrypted
    # The manual-restore path is bounded too; the remote encrypted path must be
    # equally resistant to authenticated gzip bombs and corrupted snapshots.
    _bounded_gzip_decompress_file(compressed, path, max_bytes=MAX_SQLITE_BYTES)
    del compressed
    if raw_bytes != path.stat().st_size:
        raise ValueError("Remote SQLite backup size does not match its manifest")
    raw_sha = _file_sha256(path)
    if raw_sha != manifest.get("raw_sha256"):
        raise ValueError("Remote SQLite backup integrity hash mismatch")
    counts = _validate_sqlite_file(path)
    expected_tables = manifest.get("tables") or {}
    if expected_tables and counts != {
        str(name): int(count) for name, count in expected_tables.items()
    }:
        raise ValueError("Remote SQLite backup table counts do not match its manifest")
    return manifest, counts


def _decode_remote_snapshot(
    gist: dict, token: str, key: str,
) -> tuple[bytes, dict[str, Any], dict[str, int]]:
    """Compatibility helper for callers that explicitly need a byte image."""
    with tempfile.TemporaryDirectory(prefix="neuro-decode-") as directory:
        path = Path(directory) / "decoded.sqlite"
        manifest, counts = _decode_remote_snapshot_file(gist, token, key, path)
        return path.read_bytes(), manifest, counts


def _restore_from_gist(gist: dict, token: str, key: str, db_path: str | os.PathLike) -> dict[str, Any]:
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="neuro-restore-", dir=target.parent) as directory:
        temporary = Path(directory) / "restored.sqlite"
        try:
            manifest, counts = _decode_remote_snapshot_file(gist, token, key, temporary)
        except FileNotFoundError:
            if any(name.startswith(PART_PREFIX) or name == MANIFEST_NAME for name in (gist.get("files") or {})):
                raise ValueError("Remote SQLite backup is incomplete")
            return {"restored": False, "state": "no_remote_backup", "message": "Remote SQLite backup does not exist"}
        raw_size = temporary.stat().st_size
        # Re-check after the network request: another session may have initialized the DB.
        if _database_has_user_rows(target):
            return {"restored": False, "state": "local_data_present", "message": "Local SQLite database contains rows; remote restore skipped"}
        for suffix in ("-wal", "-shm"):
            Path(str(target) + suffix).unlink(missing_ok=True)
        os.replace(temporary, target)
    return {
        "restored": True,
        "state": "restored",
        "message": "Encrypted SQLite database restored from secret Gist",
        "bytes": raw_size,
        "tables": counts,
        "backup_at": manifest.get("created_at"),
    }


def restore_database_if_empty(db_path: str | os.PathLike = DB_FILE) -> dict[str, Any]:
    """Restore only into a missing/empty DB; never replace existing user records."""
    gist_id, token, key = _credentials()
    if not token or not key:
        return {
            "restored": False, "state": "not_configured",
            "message": "Remote SQLite backup requires the GITHUB_TOKEN Streamlit Secret",
        }
    if _database_has_user_rows(db_path):
        return {
            "restored": False, "state": "local_data_present",
            "message": "Local SQLite database contains rows; remote restore skipped",
        }
    try:
        resolved_gist_id = _resolve_gist_id(gist_id, token, create=False)
        if not resolved_gist_id:
            return {
                "restored": False, "state": "no_remote_backup",
                "message": "No managed Secret Gist exists yet; the first successful backup will create it",
            }
        gist = _get_gist(resolved_gist_id, token)
        with _RESTORE_LOCK:
            return _restore_from_gist(gist, token, key, db_path)
    except PermissionError as exc:
        error_type = type(exc).__name__
        message = (
            "SQLite restore refused: the configured Gist is public or its visibility is unknown."
        )
    except InvalidToken as exc:
        error_type = type(exc).__name__
        message = (
            "SQLite restore refused: the backup key does not match. In one-secret mode, "
            "use the same GITHUB_TOKEN that was used when the backup was created."
        )
    except Exception as exc:
        error_type = type(exc).__name__
        message = f"Remote SQLite restore failed: {str(exc)[:180] or error_type}"
    log.warning("SQLite remote restore failed: %s", error_type)
    return {"restored": False, "state": "restore_error", "message": message}


def _sqlite_app_state_snapshot(raw: bytes | Path) -> tuple[int, str | None]:
    """Read the monotonic portfolio/dashboard state version from a SQLite image."""
    with _sqlite_image_path(raw) as path:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=15)) as connection:
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
            ).fetchone()
            if not exists:
                return 0, None
            rows = dict(connection.execute(
                "SELECT key,value FROM meta WHERE key IN "
                "('app_state_updated_at_ns','app_state_json')"
            ).fetchall())
        try:
            stamp = int(rows.get("app_state_updated_at_ns") or 0)
        except (TypeError, ValueError):
            raise ValueError("SQLite app-state timestamp is invalid")
        payload = rows.get("app_state_json")
        if stamp < 0:
            raise ValueError("SQLite app-state metadata is invalid")
        return stamp, None if payload is None else decode_sqlite_json(payload, max_bytes=MAX_APP_STATE_BYTES)


def _assert_app_state_present(raw: bytes | Path) -> None:
    """Refuse remote backups that omit the portfolio and dashboard snapshot."""
    stamp, payload = _sqlite_app_state_snapshot(raw)
    if stamp <= 0 or not isinstance(payload, str) or not payload:
        raise ValueError(
            "SQLite backup refused: durable portfolio/dashboard state is missing. "
            "Save app state before uploading the remote backup."
        )
    try:
        decoded = json.loads(payload)
    except (TypeError, ValueError) as exc:
        raise ValueError("SQLite backup refused: durable app state is invalid JSON") from exc
    if not isinstance(decoded, dict):
        raise ValueError("SQLite backup refused: durable app state is not an object")


def _assert_app_state_does_not_regress(previous_raw: bytes | Path, current_raw: bytes | Path) -> None:
    """Refuse to replace a newer portfolio/dashboard snapshot with an older DB."""
    previous_stamp, previous_payload = _sqlite_app_state_snapshot(previous_raw)
    current_stamp, current_payload = _sqlite_app_state_snapshot(current_raw)
    if previous_stamp and not current_stamp:
        raise ValueError(
            "Local SQLite has no durable app state while the remote backup does; "
            "remote portfolio state was preserved."
        )
    if current_stamp < previous_stamp:
        raise ValueError(
            "Local portfolio/dashboard state is older than the verified remote backup; "
            "remote state was preserved."
        )
    if (
        previous_stamp == current_stamp
        and previous_payload is not None
        and current_payload != previous_payload
    ):
        raise ValueError(
            "Local portfolio/dashboard state differs at the same version timestamp; "
            "remote state was preserved."
        )


def backup_database_to_gist(
    db_path: str | os.PathLike = DB_FILE,
) -> dict[str, Any]:
    """Upload a compressed, encrypted, chunked SQLite snapshot to an unlisted Gist."""
    with _BACKUP_WRITE_LOCK:
        return _backup_database_to_gist(db_path)


def _upload_snapshot(gist_id, token, body, old_manifest, manifest):
    """Recover a lost PATCH acknowledgement without overwriting a newer backup."""
    for attempt in range(2):
        body.seek(0)
        try:
            with requests.patch(
                f"{GITHUB_API}/gists/{gist_id}", headers=_headers(token),
                data=body, timeout=BACKUP_UPLOAD_TIMEOUT, stream=True,
            ) as response:
                if response.status_code == 200:
                    return response.json()
                if not 500 <= response.status_code < 600:
                    raise RuntimeError(f"GitHub Gist backup failed: HTTP {response.status_code}")
                failure = f"HTTP {response.status_code}"
        except (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError,
                requests.exceptions.JSONDecodeError) as exc:
            failure = type(exc).__name__

        # GitHub can commit the update before a gateway returns a 5xx.
        # The caller still decrypts and integrity-checks the entire readback.
        latest = _get_gist(gist_id, token)
        current = _manifest_from_gist(latest, token)
        if current == manifest:
            return latest
        if current != old_manifest or (current is None and any(
            key.startswith(PART_PREFIX) for key in (latest.get("files") or {})
        )):
            raise ValueError("Remote backup changed during upload; remote data was preserved")
        if attempt:
            raise RuntimeError(f"GitHub Gist backup failed: {failure}")
        del latest


def _backup_database_to_gist(db_path: str | os.PathLike) -> dict[str, Any]:
    gist_id, token, key = _credentials()
    if not token or not key:
        return {
            "ok": False, "state": "not_configured",
            "message": "Add the GITHUB_TOKEN Streamlit Secret to enable remote SQLite backups",
        }
    stage = "snapshot"
    try:
        with tempfile.TemporaryDirectory(prefix="neuro-remote-") as directory:
            gist_id = _resolve_gist_id(gist_id, token, create=True)
            raw = Path(directory) / "current.sqlite"
            counts = _snapshot_sqlite_file(db_path, raw)
            _assert_app_state_present(raw)
            raw_sha = _file_sha256(raw)
            stage = "read"
            gist = _get_gist(gist_id, token)
            old_manifest = _manifest_from_gist(gist, token)
            if not old_manifest and any(name.startswith(PART_PREFIX) for name in (gist.get("files") or {})):
                raise ValueError("Remote SQLite backup is incomplete")
            if old_manifest:
                previous_raw = Path(directory) / "previous.sqlite"
                verified_old_manifest, previous_counts = _decode_remote_snapshot_file(
                    gist, token, key, previous_raw,
                )
                if verified_old_manifest["raw_sha256"] == raw_sha:
                    return {
                        "ok": True, "state": "current",
                        "message": "Encrypted remote SQLite backup is current",
                        "backup_at": verified_old_manifest.get("created_at"),
                        "bytes": raw.stat().st_size,
                        "tables": counts,
                    }
                _assert_backup_does_not_regress(
                    {table: count for table, count in previous_counts.items() if table not in SCAN_DETAIL_KEYS},
                    counts,
                )
                _assert_retained_scan_details(previous_raw, raw, previous_counts, counts)
                _assert_app_state_does_not_regress(previous_raw, raw)
                previous_raw.unlink()

            stage = "compress"
            del gist
            raw_size = raw.stat().st_size
            encrypted = _fernet(key).encrypt(_gzip_sqlite_file(raw))
            raw.unlink()
            if len(encrypted) > MAX_ENCRYPTED_BYTES:
                raise ValueError(
                    f"Encrypted SQLite backup is {len(encrypted) / 1048576:.1f} MiB; "
                    f"configured chunk limit {MAX_ENCRYPTED_BYTES / 1048576:.1f} MiB"
                )
            chunks = [
                encrypted[offset:offset + PART_BYTES]
                for offset in range(0, len(encrypted), PART_BYTES)
            ]
            if not chunks or len(chunks) > MAX_PARTS:
                raise ValueError("SQLite backup has an invalid number of chunks")
            created_at = datetime.now(timezone.utc).isoformat()
            manifest = {
                "format": "neuro-sqlite-fernet-chunks-v1",
                "created_at": created_at,
                "raw_bytes": raw_size,
                "raw_sha256": raw_sha,
                "encrypted_bytes": len(encrypted),
                "encrypted_sha256": hashlib.sha256(encrypted).hexdigest(),
                "parts": len(chunks),
                "tables": counts,
            }
            updates: dict[str, Any] = {
                MANIFEST_NAME: {"content": json.dumps(manifest, ensure_ascii=False, separators=(",", ":"))}
            }
            for index, chunk in enumerate(chunks):
                updates[f"{PART_PREFIX}{index:03d}.txt"] = {"content": chunk.decode("ascii")}
            old_parts = int((old_manifest or {}).get("parts") or 0)
            for index in range(len(chunks), min(old_parts, MAX_PARTS)):
                updates[f"{PART_PREFIX}{index:03d}.txt"] = None
            del chunks, encrypted

            # Spool the atomic PATCH body so requests does not hold a second copy
            # of every encrypted part in memory throughout the upload.
            with tempfile.TemporaryFile(mode="w+b") as body:
                for fragment in json.JSONEncoder(separators=(",", ":")).iterencode({"files": updates}):
                    body.write(fragment.encode("ascii"))
                del updates
                body.seek(0)
                stage = "upload"
                verified = _upload_snapshot(gist_id, token, body, old_manifest, manifest)
            stage = "verify"
            if verified.get("public") is not False:
                raise PermissionError("GitHub Gist visibility changed; backup refused")
            verified_manifest, verified_counts = _decode_remote_snapshot_file(
                verified, token, key, Path(directory) / "verified.sqlite",
            )
            if (
                verified_manifest.get("raw_sha256") != raw_sha
                or verified_counts != counts
            ):
                raise RuntimeError("Remote SQLite backup decrypt/integrity verification failed")
            return {
                "ok": True, "state": "uploaded",
                "message": "Encrypted SQLite backup uploaded and verified",
                "backup_at": created_at, "bytes": raw_size, "parts": manifest["parts"],
            }
    except PermissionError as exc:
        error_type = type(exc).__name__
        message = (
            "SQLite backup refused: GitHub did not confirm that the configured Gist is non-public."
        )
    except InvalidToken as exc:
        error_type = type(exc).__name__
        message = (
            "SQLite backup refused: the backup key cannot decrypt the existing copy. "
            "The old copy was preserved; in one-secret mode keep the original GITHUB_TOKEN."
        )
    except Exception as exc:
        error_type = type(exc).__name__
        message = f"Remote SQLite backup failed: {str(exc)[:180] or error_type}"
    log.warning("SQLite remote backup failed: %s", error_type)
    return {"ok": False, "state": "backup_error", "message": message,
            "stage": stage, "error_type": error_type}


def remote_backup_status(db_path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Return non-secret status for the application settings panel."""
    gist_id, token, key = _credentials()
    if not token or not key:
        return {
            "ok": False, "state": "not_configured",
            "message": "Add the GITHUB_TOKEN Streamlit Secret to enable remote backups",
        }
    try:
        gist_id = _resolve_gist_id(gist_id, token, create=False)
        if not gist_id:
            return {
                "ok": False, "state": "not_initialized",
                "message": "GitHub token is configured; the app will create its Secret Gist on the first backup",
            }
        gist = _get_gist(gist_id, token)
        with tempfile.TemporaryDirectory(prefix="neuro-status-") as directory:
            try:
                raw = Path(directory) / "remote.sqlite"
                manifest, counts = _decode_remote_snapshot_file(gist, token, key, raw)
            except FileNotFoundError:
                return {
                    "ok": False, "state": "no_remote_backup",
                    "message": "Secret Gist is connected; SQLite backup has not been uploaded yet",
                }
            # A decryptable older backup does not prove that the current database
            # is safe to redeploy. Compare snapshots without uploading anything.
            raw_size = raw.stat().st_size
            raw.unlink()
            del gist
            if db_path is not None:
                local = Path(directory) / "local.sqlite"
                _snapshot_sqlite_file(db_path, local)
                local_sha = _file_sha256(local)
                if local_sha != manifest["raw_sha256"]:
                    return {
                        "ok": False, "state": "local_different",
                        "message": "Remote SQLite is intact but differs from the local snapshot",
                        "backup_at": manifest.get("created_at"), "tables": counts,
                    }
            return {
                "ok": True, "state": "current",
                "message": "Encrypted SQLite backup decrypted and passed SQLite integrity_check",
                "backup_at": manifest.get("created_at"),
                "bytes": raw_size,
                "parts": manifest.get("parts"),
                "tables": counts,
            }
    except PermissionError as exc:
        error_type = type(exc).__name__
        message = (
            "Gist is public or its visibility is unknown; the app refused to write backup data."
        )
    except InvalidToken as exc:
        error_type = type(exc).__name__
        message = (
            "The backup key does not decrypt the existing remote copy. "
            "In one-secret mode, restore the original GITHUB_TOKEN; do not overwrite the Gist."
        )
    except Exception as exc:
        error_type = type(exc).__name__
        message = f"Remote backup status unavailable: {str(exc)[:180] or error_type}"
    log.warning("Remote backup status check failed: %s", error_type)
    return {"ok": False, "state": "status_error", "message": message}
