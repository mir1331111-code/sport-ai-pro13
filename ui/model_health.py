from __future__ import annotations

from storage import sqlite_store as db


# ==================== MODEL HEALTH ====================
def _ece(pairs, n_bins: int = 5) -> float:
    bins = [[] for _ in range(n_bins)]
    for p, y in pairs:
        bins[min(int(p * n_bins), n_bins - 1)].append((p, y))
    total = len(pairs)
    ece = 0.0
    for b in bins:
        if b:
            mp = sum(p for p, _ in b) / len(b)
            my = sum(y for _, y in b) / len(b)
            ece += len(b) / total * abs(mp - my)
    return ece


def _model_health(D):
    closed = [b for b in D.get("bets", [])
              if isinstance(b, dict) and b.get("status") in ("won", "lost")]
    calibration = []
    for b in closed:
        try:
            p = float(b.get("prob"))
        except (TypeError, ValueError):
            continue
        if 0 <= p <= 1:
            calibration.append((p, 1.0 if b.get("status") == "won" else 0.0))

    sample = len(calibration)
    brier = cal_error = None
    if calibration:
        brier = sum((p - y) ** 2 for p, y in calibration) / sample
        cal_error = _ece(calibration)

    clv = {}
    try:
        clv = db.clv_summary() or {}
    except Exception:
        clv = {}
    clv_n = int(clv.get("n", 0) or 0)
    clv_avg = float(clv.get("avg_clv", 0) or 0)

    checks = []
    if sample < 20:
        checks.append(("neutral", "Мало данных", f"{sample} ставок для оценки модели"))
    else:
        if brier is not None and brier > 0.25:
            checks.append(("warn", "Brier выше 0.25", f"{brier:.3f}"))
        if sample >= 50 and cal_error is not None and cal_error > 0.10:
            checks.append(("warn", "ECE > 10 п.п.", f"{cal_error * 100:.1f} п.п."))
    if clv_n >= 20 and clv_avg < 0:
        checks.append(("warn", "CLV отрицательный", f"{clv_avg * 100:+.2f}%"))

    warnings = [x for x in checks if x[0] == "warn"]
    base = {"details": warnings or checks, "sample": sample, "brier": brier,
            "cal_error": cal_error, "clv": clv_avg, "clv_n": clv_n}
    if warnings:
        return {**base, "status": "ATTENTION",
                "label": "⚠️ MODEL HEALTH · ATTENTION"}
    if sample >= 20:
        return {**base, "status": "OK", "label": "🟢 MODEL HEALTH · OK"}
    return {**base, "status": "MONITORING", "label": "🟡 MODEL HEALTH · MONITORING"}
