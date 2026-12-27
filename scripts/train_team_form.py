"""Offline only. Run with python -m scripts.train_team_form and CatBoost 1.2.10."""

import json
import tempfile
from datetime import date
from pathlib import Path

import numpy as np

from model.team_form import FEATURES, OUTCOMES, VERSION, Form, completed_games
from storage.user_datasets import load_user_dataset


def export(model, path):
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "model.json"
        model.save_model(str(raw), format="json")
        data = json.loads(raw.read_text())
    scale, bias = data["scale_and_bias"]
    trees = [
        [
            [s["float_feature_index"] for s in t["splits"]],
            [s["border"] for s in t["splits"]],
            t["leaf_values"],
        ]
        for t in data["oblivious_trees"]
    ]
    path.write_text(
        json.dumps(
            {
                "version": VERSION,
                "features": FEATURES,
                "outcomes": OUTCOMES,
                "scale": scale,
                "bias": bias,
                "trees": trees,
            },
            separators=(",", ":"),
        )
        + "\n"
    )


def train(rows):
    from catboost import CatBoostClassifier

    state = Form()
    games = completed_games(rows)
    features, targets, days = [], [], []
    i = 0
    for game, (home, away) in games:
        while i < len(games) and games[i][0][0] < game[0] - 1:
            state.update(*games[i])
            i += 1
        x = state.features(game)
        if x:
            features.append(x)
            targets.append(0 if home > away else 2 if away > home else 1)
            days.append(game[0])
    x, y, d = map(np.asarray, (features, targets, days))
    train = d < date(2025, 7, 1).toordinal()
    development = (~train) & (d < date(2026, 1, 1).toordinal())
    test = ~(train | development)
    model = CatBoostClassifier(
        iterations=350,
        depth=5,
        learning_rate=0.07,
        loss_function="MultiClass",
        random_seed=42,
        l2_leaf_reg=6,
        allow_writing_files=False,
        thread_count=3,
        verbose=False,
    )
    model.fit(
        x[train],
        y[train],
        eval_set=(x[development], y[development]),
        use_best_model=True,
    )
    if test.any():
        predictions = model.predict_proba(x[test])
        print(
            "Holdout",
            test.sum(),
            "accuracy",
            (predictions.argmax(1) == y[test]).mean(),
            "Brier",
            np.square(np.eye(3)[y[test]] - predictions).sum(1).mean(),
        )
    return model


if __name__ == "__main__":
    export(
        train(load_user_dataset("custom_historical_match_rows")),
        Path("team_form_candidate.json"),
    )
