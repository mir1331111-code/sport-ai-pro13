"""Compatibility for plain and compressed durable dashboard state."""
import zlib


_MAX_STATE_BYTES = 256 * 1024 * 1024


def decode_app_state_payload(payload: str | bytes) -> str:
    if isinstance(payload, str):
        return payload
    if not isinstance(payload, bytes):
        raise ValueError("invalid SQLite app-state payload type")
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(payload, _MAX_STATE_BYTES + 1)
        if len(raw) > _MAX_STATE_BYTES or not decoder.eof or decoder.unused_data:
            raise ValueError("invalid compressed SQLite app-state size or format")
        return raw.decode("utf-8")
    except (zlib.error, UnicodeDecodeError) as exc:
        raise ValueError("invalid compressed SQLite app-state payload") from exc


def pack_app_state_payload(payload: str) -> str | bytes:
    raw = payload.encode("utf-8")
    if len(raw) > _MAX_STATE_BYTES:
        return payload
    compressed = zlib.compress(raw, level=6)
    return compressed if len(compressed) < len(raw) else payload
