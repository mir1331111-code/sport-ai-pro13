from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

from data.team_names import normalize_team


def _norm_name(value: str) -> str:
    try:
        return normalize_team(value)
    except Exception:
        return re.sub(r"[^a-zа-я0-9]", "", (value or "").lower())


def _parse_provider_date(value) -> Optional[datetime]:
    """Parse SStats timestamps without dropping their UTC offset."""
    if value is None:
        return None
    source = str(value).strip()
    if not source:
        return None
    try:
        # fromisoformat preserves +00:00 / Z, which is essential when converting
        # the provider kickoff to the app's configured timezone.
        return datetime.fromisoformat(source.replace("Z", "+00:00"))
    except (TypeError, ValueError, OverflowError):
        pass
    for fmt in (
        "%d/%m/%Y %H:%M", "%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d",
        "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
    ):
        try:
            return datetime.strptime(source, fmt)
        except (TypeError, ValueError, OverflowError):
            continue
    return None

def _sstats_unwrap(payload):
    """Unwrap the documented ApiResponse envelope without assuming non-null data."""
    if isinstance(payload, dict):
        if str(payload.get("status") or "").casefold() == "error":
            raise ValueError(str(payload.get("message") or "SStats API returned an error"))
        return payload.get("data")
    return payload
