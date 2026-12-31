from __future__ import annotations

import csv
import io
import math
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from functools import partial as bind

import streamlit as st
from ui import scan_runtime

from config import DB_FILE, LLM_PROVIDERS, llm_provider_key_config, normalize_llm_provider
from data.context_data import fixture_row_key
from data.fixture_time import app_timezone, fixture_kickoff_local
from data.prematch_context import context_fixture_row, enrich_match_context, has_match_context
from data.sources import parse_date
from data.team_names import normalize_team
from llm.deep_analysis import (
    MAX_TOP_MATCHES,
    analyze_top_matches,
    build_match_dossier,
    format_top_match_opinion,
    last_top_matches_status,
    merge_context_snapshots,
)
from model.context_model import assess_context_quality, context_probabilities
from model.independent_forecasts import _fixture_identity as forecast_fixture_identity
from model.independent_forecasts import (
    _main_probabilities,
    _observed_time,
    build_ai_crosscheck,
    record_independent_ai_forecasts,
)
from storage import maintenance, usage, user_datasets
from storage.context_store import ContextStore
from storage.scan_state import schedule_preview_rows
from storage.secret_store import load_local_secrets


def _scan_snapshot_metadata(run, card_count, *, fallback_horizon=1):
    status = str(run.get("status") or "completed")
    return {
        "status": status,
        "partial_run": status != "completed",
        "scan_run_id": run.get("scan_run_id"),
        "scan_started_at": run.get("started_at"),
        "scan_completed_at": run.get("completed_at"),
        "horizon_days": run.get("horizon_days") or fallback_horizon,
        "date_from": run.get("date_from"),
        "date_to_inclusive": run.get("date_to_inclusive"),
        "analysed_matches": run.get("analysed_matches") or card_count,
        "forecast_cards": card_count,
        "source_counts": run.get("source_counts") or {},
    }


def _failed_scan_state(previous, message, *, run, recovered_cards, logs, days):
    """Record the outcome separately when the displayed cards are not from this run."""
    result = dict(previous)
    result["scan_failure"] = {"message": message, "recovered_cards": len(recovered_cards)}
    if recovered_cards:
        result["cards"] = recovered_cards
        result["scan_meta"] = _scan_snapshot_metadata(
            {**run, "status": "failed"}, len(recovered_cards), fallback_horizon=days,
        )
        result["report"] = [*logs, message][-100:]
    return result


def _repeated_probability_vector_diagnostic(cards, *, precision=3):
    """Report a dominant repeated raw 1X2 vector without changing any forecast or gate."""
    buckets = {}
    total = 0
    for card in cards or []:
        if not isinstance(card, dict):
            continue
        raw = card.get("raw_model_probabilities")
        if isinstance(raw, dict):
            values = (raw.get("H"), raw.get("D"), raw.get("A"))
        else:
            values = (card.get("p1"), card.get("px"), card.get("p2"))
        try:
            vector = tuple(float(value) for value in values)
        except (TypeError, ValueError):
            continue
        if (
            any(not math.isfinite(value) or value < 0 or value > 1 for value in vector)
            or not 0.98 <= sum(vector) <= 1.02
        ):
            continue
        key = tuple(round(value, max(0, int(precision))) for value in vector)
        entry = buckets.setdefault(key, {"count": 0, "vector": vector})
        entry["count"] += 1
        total += 1

    if not buckets or total == 0:
        return None
    repeated = max(buckets.values(), key=lambda item: item["count"])
    share = repeated["count"] / total
    if repeated["count"] < 3 or share < 0.25:
        return {
            "total": total,
            "unique_vectors": len(buckets),
            "dominant_count": repeated["count"],
            "dominant_share": share,
            "vector": repeated["vector"],
            "warning": False,
        }
    return {
        "total": total,
        "unique_vectors": len(buckets),
        "dominant_count": repeated["count"],
        "dominant_share": share,
        "vector": repeated["vector"],
        "warning": True,
    }


MARKET_FORECAST_DISPLAY_LIMIT = 20


def _runtime_secret(session_key: str, *names: str) -> str:
    """Read credentials from the current password widget, environment, or Streamlit secrets."""
    value = str(scan_runtime.state().get(session_key, "") or "").strip()
    if scan_runtime.scheduled():
        return value
    if value:
        return value
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    try:
        for name in names:
            value = str(st.secrets.get(name, "") or "").strip()
            if value:
                return value
        # Also accept the common nested [api], [apis], [secrets] or [sstats] layouts.
        for section_name in ("api", "apis", "secrets", "sstats", "xai"):
            section = st.secrets.get(section_name, {})
            if hasattr(section, "get"):
                for name in names:
                    value = str(section.get(name, "") or "").strip()
                    if value:
                        return value
                if section_name == "sstats" and "SSTATS_API_KEY" in names:
                    for alias in ("api_key", "key"):
                        value = str(section.get(alias, "") or "").strip()
                        if value:
                            return value
    except Exception:
        pass
    return ""


def _provider_api_key(provider: str) -> str:
    """Resolve only the credential assigned to the selected provider."""
    key_config = llm_provider_key_config(normalize_llm_provider(provider))
    return _runtime_secret(
        key_config["session"], key_config["env"], key_config["storage"],
        *tuple(key_config.get("aliases") or ()),
    ) or load_local_secrets().get(key_config["storage"], "")


def _provider_display_name(provider: str) -> str:
    base = str(LLM_PROVIDERS.get(provider, {}).get("base") or "").casefold()
    if "api.x.ai" in base:
        return "Grok"
    if "groq" in base:
        return "Groq"
    return str(provider or "AI").split(" (", 1)[0]


def _runtime_int(session_key: str, *names: str, default: int, minimum: int = 0):
    """Read an integer deployment setting from session, environment or Streamlit Secrets."""
    raw = _runtime_secret(session_key, *names)
    try:
        return max(int(minimum), int(raw)) if raw else int(default)
    except (TypeError, ValueError, OverflowError):
        return int(default)

def _checkpoint_scan(*, final=False):
    """SQLite already committed. Never wait here for a network upload."""
    from storage.remote_backup import backup_database_to_gist
    return maintenance.backup.start(
        bind(backup_database_to_gist, DB_FILE), 300, force=final, after_current=final,
    )


def _backup_imported_archive(reason: str) -> dict:
    if not _runtime_secret("github_token_input", "GITHUB_TOKEN"):
        return {"ok": False, "state": "not_configured"}
    try:
        _checkpoint_scan(final=True)
        return {"state": "pending", "reason": reason}
    except Exception:
        return {"ok": False, "state": "backup_error"}


def _download_saved_dataset(dataset_key):
    return _historical_rows_csv(user_datasets.load_user_dataset(dataset_key))


def _historical_rows_csv(rows: list[dict]) -> bytes:
    """Serialize validated imported history for a portable local copy."""
    valid = [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []
    if not valid:
        return b""
    columns = sorted({str(key) for row in valid for key in row})
    buffer = io.BytesIO()
    with io.TextIOWrapper(buffer, encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(valid)
        stream.flush()
        return buffer.getvalue()


def _merge_sstats_historical_rows(existing_rows, fetched_rows):
    """Merge verified SStats FT results into the durable custom training archive.

    Identity is competition + calendar date + ordered, normalized team names.
    Existing scores are never overwritten by conflicting provider rows.
    """
    merged = []
    index = {}
    stats = {
        "added": 0, "duplicates": 0, "enriched": 0,
        "conflicts": 0, "invalid": 0,
    }

    def identity(row):
        if not isinstance(row, dict):
            return None
        division = str(row.get("Div") or "").strip().upper()
        stamp = parse_date(row.get("Date") or row.get("date"))
        home = normalize_team(str(row.get("HomeTeam") or row.get("home_team") or ""))
        away = normalize_team(str(row.get("AwayTeam") or row.get("away_team") or ""))
        if not division or stamp is None or not home or not away:
            return None
        return division, stamp.date().isoformat(), home, away

    for raw in existing_rows or []:
        key = identity(raw)
        if key is None:
            stats["invalid"] += 1
            continue
        if key in index:
            stats["duplicates"] += 1
            continue
        item = dict(raw)
        index[key] = item
        merged.append(item)

    score_fields = ("FTHG", "FTAG", "home_goals", "away_goals")
    enrichment_fields = (
        "HxG", "AxG", "HC", "AC", "HY", "AY", "HR", "AR",
        "HTHG", "HTAG", "HTHC", "HTAC", "Referee",
    )
    for raw in fetched_rows or []:
        key = identity(raw)
        if key is None:
            stats["invalid"] += 1
            continue
        current = index.get(key)
        if current is None:
            item = dict(raw)
            index[key] = item
            merged.append(item)
            stats["added"] += 1
            continue

        stats["duplicates"] += 1
        conflict = False
        for field in score_fields:
            old_value, new_value = current.get(field), raw.get(field)
            if old_value not in (None, "") and new_value not in (None, ""):
                try:
                    if int(float(old_value)) != int(float(new_value)):
                        conflict = True
                except (TypeError, ValueError, OverflowError):
                    if str(old_value).strip() != str(new_value).strip():
                        conflict = True
        if conflict:
            stats["conflicts"] += 1
            continue

        changed = False
        for field in score_fields + enrichment_fields:
            if current.get(field) in (None, "") and raw.get(field) not in (None, ""):
                current[field] = raw[field]
                changed = True
        if changed:
            stats["enriched"] += 1

    merged.sort(key=lambda row: (
        str(row.get("Div") or ""),
        (parse_date(row.get("Date") or row.get("date")) or datetime.min).date().isoformat(),
        normalize_team(str(row.get("HomeTeam") or row.get("home_team") or "")),
        normalize_team(str(row.get("AwayTeam") or row.get("away_team") or "")),
    ))
    return merged, stats


def _show_schedule_preview(placeholder, snapshot, *, results_run_id=None):
    if not snapshot:
        return
    now = datetime.now(app_timezone())
    fetched = datetime.fromisoformat(snapshot["fetched_at"]).astimezone(now.tzinfo)
    items = schedule_preview_rows(snapshot, now=now)
    if not items:
        if fetched.date() == now.date():
            placeholder.info(
                f"Расписание получено в {fetched:%H:%M}. "
                "В этом окне нет предстоящих матчей с известным временем начала."
            )
        return
    today = sum(kickoff.date() == now.date() for kickoff, _ in items)
    with placeholder.container():
        with st.expander(
            f"Расписание · сегодня {today} · всего {len(items)}",
            expanded=snapshot["run_id"] != results_run_id,
        ):
            st.caption(f"Получено {fetched:%d.%m.%Y %H:%M} · время приложения")
            st.dataframe(
                [
                    {
                        "Начало": kickoff.strftime("%d.%m %H:%M"),
                        "Матч": f"{row['home']} — {row['away']}",
                        "Турнир": row["league"],
                    }
                    for kickoff, row in items
                ],
                hide_index=True,
                width="stretch",
            )


def _attach_top_analysis(card, analysis, fixture_id, ai_status, received_at):
    model_pick = max(
        ((pick, float(card.get(field) or 0))
         for pick, field in (("П1", "p1"), ("X", "px"), ("П2", "p2"))),
        key=lambda item: item[1],
    )[0]
    card.update(
        ai_forecast_at=received_at.isoformat(), deep_analysis=analysis,
        deep_analysis_provider=ai_status.get("provider"), deep_analysis_model=ai_status.get("model"),
        deep_analysis_fixture_id=fixture_id, deep_analysis_fallback_from=ai_status.get("fallback_from"),
        llm_opinion=format_top_match_opinion(analysis, model_pick_code=model_pick),
        ai_crosscheck=build_ai_crosscheck(card, analysis),
    )
    if ai_status.get("used_fallback"):
        card["deep_analysis_browser_search"] = False


def apply_prematch_context(card, context):
    """Keep the original forecast and refresh its separately validated context variant."""
    card["api_context"] = context
    card["context_quality"] = assess_context_quality(context)
    if context.get("sstats_event_id"):
        card["sstats_event_id"] = context["sstats_event_id"]
    base = _main_probabilities(card)
    if base is not None:
        card["context_forecasts"] = context_probabilities(
            base, context, model=st.session_state.get("_context_blender"),
        )


def refresh_prematch_card(card, kickoff, now):
    """Recheck pre-match context without rescanning or retraining."""
    if not timedelta(seconds=20) < kickoff - now <= timedelta(minutes=90):
        return
    old = card.get("api_context") or {}
    if ((old.get("lineup") or {}).get("is_confirmed") and (old.get("referee") or {}).get("is_confirmed")
            and old.get("injuries_is_confirmed")):
        return

    sstats_key = _runtime_secret("sstats_api_key_input", "SSTATS_API_KEY", "sstats_api_key")
    fdorg_token = _runtime_secret("fdorg_token_input", "FDORG_TOKEN", "fdorg_token")
    if not ((sstats_key and (card.get("sstats_game_id") or card.get("sstats_event_id")))
            or (fdorg_token and card.get("fdorg_match_id"))):
        return
    key = fixture_row_key(card.get("home_team"), card.get("away_team"), card.get("date_iso"))
    attempts = st.session_state.setdefault("_prematch_context_attempts", {})
    previous = attempts.get(key)
    if previous and now - previous < timedelta(minutes=4):
        return
    attempts[key] = now

    try:
        contexts, _ = enrich_match_context(
            [context_fixture_row(card)], sstats_key, fdorg_token,
            now=now, max_injury_checks=1, max_lineup_checks=1,
        )
        fresh = contexts.get(key) or {}
        if not has_match_context(fresh):
            return
        observed_at = _observed_time(fresh.get("timestamp"))
        if observed_at is None or observed_at >= kickoff:
            return
        merged = merge_context_snapshots(old, fresh)
        apply_prematch_context(card, merged)
        ContextStore(DB_FILE).record_snapshot(
            fixture_id="|".join(key), kickoff_at=kickoff.isoformat(),
            observed_at=merged["timestamp"], context=merged, data_source=merged["provider"],
        )
        return True
    except (OSError, sqlite3.Error, TypeError, ValueError):
        # Optional context does not interrupt the displayed pre-match forecast.
        return


def render_ai_refresh(data, candidates, *, button_key):
    """Refresh selected AI dossiers and append their real pre-match probabilities."""
    now = datetime.now(app_timezone())
    selected = []
    for item in candidates:
        card = item["card"]
        kickoff = fixture_kickoff_local(card)
        if kickoff and kickoff > now:
            selected.append(dict(card))
    if not st.button(
        "Обновить ИИ-анализ топ-матчей", key=button_key, disabled=not selected,
        help="Обновляет доступный контекст SStats и отправляет выбранной модели один пакет матчей.",
    ):
        return

    meta = data.get("meta") or {}
    provider = normalize_llm_provider(meta.get("llm_provider"))
    model = str(meta.get("llm_model") or "")
    api_key = _provider_api_key(provider)
    sstats_key = _runtime_secret("sstats_api_key_input", "SSTATS_API_KEY", "sstats_api_key")
    fdorg_token = _runtime_secret("fdorg_token_input", "FDORG_TOKEN", "fdorg_token")
    context_rows = [context_fixture_row(card) for card in selected]
    contexts = {}
    with st.spinner("Проверяю доступные сведения и запрашиваю независимый разбор…"):
        if api_key and (sstats_key or fdorg_token) and context_rows:
            try:
                contexts, _ = enrich_match_context(
                    context_rows, sstats_key, fdorg_token,
                    now=now, max_injury_checks=MAX_TOP_MATCHES, max_lineup_checks=MAX_TOP_MATCHES,
                )
            except Exception:
                contexts = {}

        dossiers = {}
        for rank, card in enumerate(selected, start=1):
            kickoff = fixture_kickoff_local(card)
            if kickoff <= datetime.now(now.tzinfo):
                continue
            fixture_key = fixture_row_key(card.get("home_team"), card.get("away_team"), card.get("date_iso"))
            current_context = merge_context_snapshots(
                card.get("deep_analysis_context"), card.get("api_context"),
            )
            card["deep_analysis_context"] = merge_context_snapshots(
                current_context,
                contexts.get(fixture_key) or {},
            )
            dossier = build_match_dossier(card)
            dossier["shortlist_rank"] = rank
            dossiers[dossier["fixture_id"]] = (dossier, card)
        try:
            analyses = analyze_top_matches({"api_key": api_key, "provider": provider, "model": model,
                                            "candidates": [dossier for dossier, _ in dossiers.values()]})
            status = last_top_matches_status()
        except Exception as exc:
            analyses = {}
            status = {"state": "request_error", "message": f"Ошибка запроса: {type(exc).__name__}."}

    status["provider"] = status.get("provider") or provider
    status["model"] = status.get("model") or model
    recorded_at = datetime.now(timezone.utc)
    accepted = {}
    for fixture_id, analysis in analyses.items():
        if fixture_id not in dossiers:
            continue
        _, card = dossiers[fixture_id]
        if fixture_kickoff_local(card) <= recorded_at:
            continue
        _attach_top_analysis(card, analysis, fixture_id, status, recorded_at)
        identity = forecast_fixture_identity(card)
        if identity:
            accepted[identity[0]] = card

    try:
        saved = record_independent_ai_forecasts(accepted.values(), db_path=DB_FILE) if accepted else 0
    except Exception as exc:
        st.error(f"ИИ вернул разбор, но журнал пока недоступен ({type(exc).__name__}).")
        return

    latest = usage.get_local_data() or data
    if (latest.get("scan_meta") or {}).get("scan_run_id") != (data.get("scan_meta") or {}).get("scan_run_id"):
        st.session_state.data = latest
        st.warning("Во время запроса завершился новый скан. Предматчевые прогнозы уже записаны в статистику.")
        return
    updated = dict(latest)
    updated_cards = []
    for card in latest.get("cards") or []:
        identity = forecast_fixture_identity(card) if isinstance(card, dict) else None
        updated_cards.append(accepted.get(identity[0], card) if identity else card)
    updated["cards"] = updated_cards
    # Store only display metadata. Provider errors can contain credential-bearing URLs.
    message = str(status.get("message") or "Разборы не получены.")
    if api_key:
        message = message.replace(api_key, "[скрыто]")
    updated["ai_analysis_status"] = {
        "provider": status["provider"], "model": status["model"], "state": status.get("state"),
        "message": message[:300], "accepted": len(accepted), "recorded": saved,
    }
    if not usage.set_local_data(updated):
        st.error("Не удалось сохранить разборы вместе с карточками скана.")
        return
    st.session_state.data = usage.latest_portfolio(updated)
    st.rerun()


def attach_team_badges(rows, logs, team_badge_url_by_id):
    # Team-name search is restricted on TheSportsDB's free tier.
    # Use the exact provider team IDs attached to matching event records.
    logo_by_team_id = {}
    logo_lookup_budget = 24
    logo_lookups = 0
    logo_fields_added = 0
    for fixture_row in rows:
        for badge_field, id_field in (
            ("home_badge", "home_team_tsdb_id"),
            ("away_badge", "away_team_tsdb_id"),
        ):
            existing_badge = str(fixture_row.get(badge_field) or "").strip()
            if existing_badge.startswith(("https://", "http://", "//")):
                continue
            team_id = str(fixture_row.get(id_field) or "").strip()
            if not team_id or not team_id.isdigit():
                continue
            if team_id not in logo_by_team_id:
                if logo_lookups >= logo_lookup_budget:
                    continue
                logo_by_team_id[team_id] = team_badge_url_by_id(team_id, logs=logs)
                logo_lookups += 1
            badge_url = logo_by_team_id.get(team_id)
            if badge_url:
                fixture_row[badge_field] = badge_url
                logo_fields_added += 1
    if logo_lookups:
        logs.append(
            "🛡 Эмблемы команд — TheSportsDB lookupteam по ID: "
            f"проверено {logo_lookups} ID, добавлено изображений {logo_fields_added}; "
            "результаты кэшируются на 30 дней."
        )
    else:
        logs.append(
            "ℹ️ Эмблемы команд: в текущих визуальных данных нет ID TheSportsDB; "
            "добавление эмблем пропущено без поиска по названию."
        )
