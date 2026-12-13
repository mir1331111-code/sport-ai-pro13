"""Compatibility for plain and compressed JSON in SQLite snapshots."""
import zlib


MAX_APP_STATE_BYTES = 256 * 1024 * 1024


def decode_sqlite_json(payload: str | bytes, *, max_bytes: int) -> str:
    if isinstance(payload, str):
        return payload
    if not isinstance(payload, bytes):
        raise ValueError("invalid SQLite JSON payload type")
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(payload, max_bytes + 1)
        if len(raw) > max_bytes or not decoder.eof or decoder.unused_data:
            raise ValueError("invalid compressed SQLite JSON size or format")
        return raw.decode("utf-8")
    except (zlib.error, UnicodeDecodeError) as exc:
        raise ValueError("invalid compressed SQLite JSON payload") from exc


def pack_sqlite_json(payload: str, *, max_bytes: int) -> str | bytes:
    raw = payload.encode("utf-8")
    if len(raw) > max_bytes:
        return payload
    compressed = zlib.compress(raw, level=6)
    return compressed if len(compressed) < len(raw) else payload
