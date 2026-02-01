"""
TENNISLYTICS: THE TRAINER (V3 - CALIBRATED)
Surface-specific models with market-aware features and walk-forward reporting.
"""

import json
import sqlite3
from datetime import datetime, timezone

import pandas as pd
import numpy as np
import pickle
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from tennislytics.config import DB_PATH, MODELS_DIR, ensure_dirs
from tennislytics.feature_set import LEAN_FEATURES
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    brier_score_loss,
    roc_auc_score,
)

DB_NAME = str(DB_PATH)
SURFACES = ["Hard", "Clay", "Grass"]

FEATURES = LEAN_FEATURES

TEST_CUTOFF = pd.Timestamp("2024-01-01")


def _parse_dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series.astype(str), format="%Y%m%d", errors="coerce")


def _write_registry(surface: str, model_path: str, meta_path: str, metrics: dict) -> None:
    conn = sqlite3.connect(DB_NAME)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS model_registry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            surface TEXT,
            model_path TEXT,
            meta_path TEXT,
            trained_at TEXT,
            metrics TEXT
        )
        """
    )
    conn.execute(
        """
        INSERT INTO model_registry (surface, model_path, meta_path, trained_at, metrics)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            surface,
            model_path,
            meta_path,
            datetime.now(timezone.utc).isoformat(),
            json.dumps(metrics or {}),
        ),
    )
    conn.commit()
    conn.close()


def load_dataset() -> pd.DataFrame:
    conn = sqlite3.connect(DB_NAME)
    query = """
    SELECT
        f.match_id,
        f.player_id,
        f.opponent_id,
        f.is_winner,
        f.elo_diff_surf,
        f.elo_diff_global,
        f.log_rank_diff,
        f.dominance_diff,
        f.clutch_diff,
        f.serve_form_diff,
        f.return_win_pct_diff,
        f.ace_rate_diff,
        f.df_rate_diff,
        f.first_in_pct_diff,
        f.first_win_pct_diff,
        f.second_win_pct_diff,
        f.first_serve_eff_diff,
        f.bp_saved_pct_diff,
        f.bp_conv_pct_diff,
        f.fatigue_diff,
        f.fatigue_minutes_7d_diff,
        f.fatigue_minutes_30d_diff,
        f.serve_advantage_diff,
        f.return_advantage_diff,
        f.pressure_diff,
        f.dominance_momentum_diff,
        f.serve_momentum_diff,
        f.return_momentum_diff,
        f.clutch_momentum_diff,
        m.surface,
        m.date,
        o.odds_w,
        o.odds_l
    FROM features f
    JOIN matches m ON f.match_id = m.match_id
    JOIN odds o ON f.match_id = o.match_id
    WHERE o.odds_w IS NOT NULL AND o.odds_l IS NOT NULL
    """
    df = pd.read_sql(query, conn)
    conn.close()

    df["match_date"] = _parse_dates(df["date"])
    df = df.dropna(subset=["match_date"])
    base_odds = np.where(df["is_winner"] == 1, df["odds_w"], df["odds_l"])
    df["my_odds"] = pd.Series(base_odds, index=df.index)
    df = df[df["my_odds"] > 1.0].copy()
    df["market_implied"] = 1 / df["my_odds"]
    df["line_move"] = 0.0
    df["steam_direction"] = 0.0
    df = df[df["my_odds"] > 1.0].copy()
    df["market_implied"] = 1 / df["my_odds"]
    return df


def _train_model(df: pd.DataFrame) -> tuple[CalibratedClassifierCV, dict]:
    df = df.sort_values("match_date")
    X_train = df[FEATURES].fillna(0)
    y_train = df["is_winner"]

    method = "isotonic" if len(df) >= 1500 else "sigmoid"
    base = LogisticRegression(max_iter=2000, solver="lbfgs")
    model = CalibratedClassifierCV(base, method=method, cv=3)
    model.fit(X_train, y_train)
    meta = {
        "calibration_method": method,
        "train_rows": int(len(df)),
        "model_family": "calibrated_logistic_regression",
    }
    return model, meta


def _evaluate(df: pd.DataFrame, model) -> dict:
    X = df[FEATURES].fillna(0)
    y = df["is_winner"]
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)
    favorite_preds = (df["my_odds"] < (1 / df["market_implied"])).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y, preds)),
        "favorite_accuracy": float(accuracy_score(y, favorite_preds)),
        "log_loss": float(log_loss(y, probs, labels=[0, 1])),
        "brier": float(brier_score_loss(y, probs)),
        "auc": float(roc_auc_score(y, probs)),
        "rows": int(len(df)),
    }
    return metrics


def _walk_forward(df: pd.DataFrame, surface: str) -> list[dict]:
    df = df.sort_values("match_date")
    years = sorted(df["match_date"].dt.year.dropna().unique())
    results = []
    for year in years:
        train_df = df[df["match_date"].dt.year < year]
        test_df = df[df["match_date"].dt.year == year]
        if len(train_df) < 500 or len(test_df) < 100:
            continue
        model, meta = _train_model(train_df)
        metrics = _evaluate(test_df, model)
        metrics.update({"surface": surface, "year": int(year)})
        results.append(metrics)
    return results


def train_surface_models():
    ensure_dirs()
    df = load_dataset()
    if df.empty:
        print("❌ Error: No data found.")
        return

    print("--- TRAINING V3 CALIBRATED MODELS ---")
    for surf in SURFACES:
        df_surf = df[df["surface"] == surf].copy()
        if len(df_surf) < 800:
            print(f"⚠️  Skipping {surf} (Not enough data: {len(df_surf)})")
            continue

        print(f"\n⚡ TRAINING {surf.upper()} MODEL...")
        model, meta = _train_model(df_surf[df_surf["match_date"] < TEST_CUTOFF])
        test_df = df_surf[df_surf["match_date"] >= TEST_CUTOFF]
        metrics = _evaluate(test_df, model) if not test_df.empty else {}

        filename = MODELS_DIR / f"model_{surf.lower()}.pkl"
        with open(filename, "wb") as f:
            pickle.dump(model, f)

        report = {
            "surface": surf,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "features": FEATURES,
            "calibration": meta,
            "test_metrics": metrics,
            "walk_forward": _walk_forward(df_surf, surf),
        }
        with open(MODELS_DIR / f"model_{surf.lower()}_meta.json", "w") as f:
            json.dump(report, f, indent=2)

        _write_registry(
            surface=surf,
            model_path=str(filename),
            meta_path=str(MODELS_DIR / f"model_{surf.lower()}_meta.json"),
            metrics=metrics,
        )

        print(f"✅ Saved {filename}")
        if metrics:
            print(f"   Test Accuracy: {metrics['accuracy']:.4f}")
            print(f"   Favorite Acc:  {metrics['favorite_accuracy']:.4f}")
            print(f"   LogLoss:       {metrics['log_loss']:.4f}")
            print(f"   Brier:         {metrics['brier']:.4f}")
            print(f"   AUC:           {metrics['auc']:.4f}")


if __name__ == "__main__":
    train_surface_models()
