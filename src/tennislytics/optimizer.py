"""
TENNISLYTICS: OPTIMIZER (LEAN)
Finds profitable betting strategies using walk-forward validation.
"""

import json
import sqlite3
from itertools import product
from statistics import mean, median

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from tennislytics.config import DB_PATH, OUTPUT_DIR, ensure_dirs
from tennislytics.feature_set import LEAN_FEATURES

DB_NAME = str(DB_PATH)
TEST_CUTOFF = pd.Timestamp("2024-01-01")
SURFACES = ["Hard", "Clay", "Grass"]

FEATURES = LEAN_FEATURES


def _load_data() -> pd.DataFrame:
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
        f.first_serve_eff_diff,
        f.fatigue_minutes_30d_diff,
        o.odds_w,
        o.odds_l,
        m.surface,
        m.date
    FROM features f
    JOIN odds o ON f.match_id = o.match_id
    JOIN matches m ON f.match_id = m.match_id
    WHERE o.odds_w IS NOT NULL AND o.odds_l IS NOT NULL
    """
    df = pd.read_sql(query, conn)
    conn.close()
    df["match_date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["match_date"])
    return df


def _ensure_market_fields(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    base_odds = np.where(df["is_winner"] == 1, df["odds_w"], df["odds_l"])
    df["my_odds"] = base_odds
    df = df[df["my_odds"] > 1.0].copy()
    df["market_implied"] = 1 / df["my_odds"]
    return df


def _train_surface_models(df: pd.DataFrame) -> dict[str, CalibratedClassifierCV]:
    models: dict[str, CalibratedClassifierCV] = {}
    for surf in SURFACES:
        df_surf = df[df["surface"] == surf]
        if len(df_surf) < 200:
            continue
        X = df_surf[FEATURES].fillna(0)
        y = df_surf["is_winner"]
        method = "isotonic" if len(df_surf) >= 1500 else "sigmoid"
        base = LogisticRegression(max_iter=2000, solver="lbfgs")
        model = CalibratedClassifierCV(base, method=method, cv=3)
        model.fit(X, y)
        models[surf] = model
    return models


def _score_df(df: pd.DataFrame, models: dict[str, CalibratedClassifierCV]) -> pd.DataFrame:
    df = df.copy()
    df["model_prob"] = 0.5
    for surf, model in models.items():
        idx = df["surface"] == surf
        if not idx.any():
            continue
        X = df.loc[idx, FEATURES].fillna(0)
        df.loc[idx, "model_prob"] = model.predict_proba(X)[:, 1]
    return df


def _prepare_edges(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["confidence"] = df[FEATURES].notna().mean(axis=1)
    df["p_blend"] = df["market_implied"] + (
        (df["model_prob"] - df["market_implied"]) * df["confidence"]
    )
    df["edge"] = df["p_blend"] - df["market_implied"]
    df["no_bet_zone"] = df["model_prob"].between(0.3, 0.7)
    best_per_match = df.sort_values("edge", ascending=False).drop_duplicates("match_id")
    best_per_match["edge_rank_pct"] = best_per_match["edge"].rank(pct=True, ascending=False)
    return best_per_match


def _stake(edge: pd.Series, odds: pd.Series) -> pd.Series:
    return (0.15 * edge / odds).clip(lower=0, upper=0.02)


def _metrics(bets: pd.DataFrame) -> dict:
    if bets.empty:
        return {
            "bets": 0,
            "roi": 0.0,
            "net_units": 0.0,
            "win_rate": 0.0,
            "avg_edge": 0.0,
            "avg_odds": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
        }

    vig = 0.06
    stake = _stake(bets["edge"], bets["my_odds"])
    profit = np.where(
        bets["is_winner"] == 1,
        (bets["my_odds"] - 1) * (1 - vig) * stake,
        -stake,
    )
    total_units = float(stake.sum())
    roi = float((profit.sum() / total_units) * 100) if total_units else 0.0
    win_rate = float((bets["is_winner"] == 1).mean())
    avg_edge = float(bets["edge"].mean())
    avg_odds = float(bets["my_odds"].mean())

    profit_series = pd.Series(profit)
    sharpe = float(
        (profit_series.mean() / (profit_series.std(ddof=0) + 1e-9)) * np.sqrt(len(profit_series))
    )
    cumulative = profit_series.cumsum()
    drawdown = (cumulative - cumulative.cummax()).min()

    return {
        "bets": int(len(bets)),
        "roi": roi,
        "net_units": float(profit.sum()),
        "win_rate": win_rate,
        "avg_edge": avg_edge,
        "avg_odds": avg_odds,
        "sharpe": sharpe,
        "max_drawdown": float(drawdown),
        "profit_series": profit_series,
    }


def _strategy_edge(df: pd.DataFrame, params: dict) -> pd.Series:
    mask = (
        (df["my_odds"] >= params["min_odds"])
        & (df["my_odds"] <= params["max_odds"])
        & (df["edge"] > params["min_edge"])
        & (df["model_prob"] >= params["min_prob"])
        & (df["edge_rank_pct"] <= params["max_edge_rank"])
    )
    mask = mask & (~df["no_bet_zone"] | (df["edge"] >= params["no_bet_edge"]))
    return mask


def _strategy_lock(df: pd.DataFrame, params: dict) -> pd.Series:
    return (
        (df["my_odds"] >= params["min_odds"])
        & (df["my_odds"] <= params["max_odds"])
        & (df["model_prob"] >= params["min_prob"])
        & (df["edge"] > params["min_edge"])
    )


def _strategy_value_underdog(df: pd.DataFrame, params: dict) -> pd.Series:
    return (
        (df["my_odds"] >= params["min_odds"])
        & (df["my_odds"] <= params["max_odds"])
        & (df["model_prob"] >= params["min_prob"])
        & (df["market_implied"] <= params["max_market_implied"])
        & (df["serve_form_diff"] > 0)
        & (df["first_serve_eff_diff"] > 0)
        & (df["edge"] > params["min_edge"])
    )


STRATEGIES = {
    "edge": {
        "grid": {
            "min_odds": [1.15, 1.2, 1.4, 1.8],
            "max_odds": [2.2, 3.0, 4.0, 5.0],
            "min_edge": [0.01, 0.02, 0.04],
            "min_prob": [0.50, 0.52, 0.55],
            "max_edge_rank": [0.3, 0.4, 0.5],
            "no_bet_edge": [0.06, 0.08, 0.10],
            "min_bets": [15, 25, 40],
        },
        "mask_fn": _strategy_edge,
    },
    "lock": {
        "grid": {
            "min_odds": [1.15, 1.25, 1.35],
            "max_odds": [1.9, 2.2],
            "min_prob": [0.85, 0.90, 0.93],
            "min_edge": [0.005, 0.01, 0.02],
            "min_bets": [10, 20],
        },
        "mask_fn": _strategy_lock,
    },
    "value_underdog": {
        "grid": {
            "min_odds": [2.5],
            "max_odds": [4.5, 6.0],
            "min_prob": [0.48, 0.50, 0.52],
            "min_edge": [0.01, 0.02, 0.04],
            "max_market_implied": [0.40],
            "min_bets": [8, 15],
        },
        "mask_fn": _strategy_value_underdog,
    },
}


def _grid_params(grid: dict) -> list[dict]:
    keys = list(grid.keys())
    values = [grid[k] for k in keys]
    return [dict(zip(keys, combo)) for combo in product(*values)]


def _evaluate_strategy(df: pd.DataFrame, strategy: str, params: dict) -> dict:
    mask = STRATEGIES[strategy]["mask_fn"](df, params)
    bets = df[mask].copy()
    min_bets = int(params.get("min_bets", 0))
    if min_bets and len(bets) < min_bets:
        bets = bets.iloc[0:0]
    metrics = _metrics(bets)
    params_key = json.dumps(params, sort_keys=True)
    metrics.update({"strategy": strategy, "params": params, "params_key": params_key})
    return metrics


def _walk_forward(df_all: pd.DataFrame) -> list[dict]:
    years = sorted(df_all["match_date"].dt.year.unique())
    results = []
    for year in years[1:]:
        train_df = df_all[df_all["match_date"].dt.year < year]
        test_df = df_all[df_all["match_date"].dt.year == year]
        if len(train_df) < 800 or len(test_df) < 200:
            continue

        train_df = _ensure_market_fields(train_df)
        test_df = _ensure_market_fields(test_df)

        models = _train_surface_models(train_df)
        scored = _score_df(test_df, models)
        scored = _prepare_edges(scored)

        for strat, cfg in STRATEGIES.items():
            for params in _grid_params(cfg["grid"]):
                metrics = _evaluate_strategy(scored, strat, params)
                metrics["year"] = int(year)
                results.append(metrics)
    return results


def _summarize_walk_forward(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    grp = df.groupby(["strategy", "params_key"], dropna=False)
    summary = grp.agg(
        avg_roi=("roi", "mean"),
        median_roi=("roi", "median"),
        min_roi=("roi", "min"),
        avg_bets=("bets", "mean"),
        avg_drawdown=("max_drawdown", "mean"),
        years_positive=("roi", lambda x: int((x > 0).sum())),
        years_total=("roi", "count"),
    ).reset_index()
    params_lookup = (
        df.groupby("params_key", dropna=False)["params"]
        .first()
        .reset_index()
    )
    summary = summary.merge(params_lookup, on="params_key", how="left")
    summary["consistency"] = summary["years_positive"] / summary["years_total"]
    return summary


def train_and_optimize():
    ensure_dirs()
    df_all = _load_data()
    if df_all.empty:
        print("❌ No data found.")
        return

    print("🧠 Running walk-forward strategy search...")
    wf_rows = _walk_forward(df_all)
    wf_summary = _summarize_walk_forward(wf_rows)
    if wf_summary.empty:
        print("⚠️  Not enough data for walk-forward evaluation.")
        return

    wf_summary = wf_summary.sort_values(
        ["avg_roi", "consistency", "avg_bets"], ascending=False
    )
    top = wf_summary.head(10)
    print("\n--- WALK-FORWARD TOP 10 ---")
    print(top[["strategy", "avg_roi", "median_roi", "avg_bets", "consistency", "avg_drawdown"]].to_string(index=False))

    best_row = top.iloc[0]
    best_strategy = best_row["strategy"]
    best_params = best_row["params"]

    print("\n🏆 Best strategy (walk-forward):", best_strategy, best_params)

    # Final backtest on holdout (2024+)
    train_df = df_all[df_all["match_date"] < TEST_CUTOFF]
    test_df = df_all[df_all["match_date"] >= TEST_CUTOFF]

    train_df = _ensure_market_fields(train_df)
    test_df = _ensure_market_fields(test_df)

    models = _train_surface_models(train_df)
    scored = _score_df(test_df, models)
    scored = _prepare_edges(scored)

    metrics = _evaluate_strategy(scored, best_strategy, best_params)
    print("\n--- HOLDOUT PERFORMANCE (2024+) ---")
    print(
        f"Bets: {metrics['bets']} | ROI: {metrics['roi']:.2f}% | "
        f"Win%: {metrics['win_rate']:.2%} | Drawdown: {metrics['max_drawdown']:.2f}"
    )

    # Save best strategy + bets
    best_path = OUTPUT_DIR / "best_strategy.json"
    with open(best_path, "w") as f:
        json.dump(
            {
                "strategy": best_strategy,
                "params": best_params,
                "walk_forward": {
                    "avg_roi": float(best_row["avg_roi"]),
                    "median_roi": float(best_row["median_roi"]),
                    "consistency": float(best_row["consistency"]),
                },
            },
            f,
            indent=2,
        )

    mask = STRATEGIES[best_strategy]["mask_fn"](scored, best_params)
    bets = scored[mask].copy()
    if not bets.empty:
        bets["stake"] = _stake(bets["edge"], bets["my_odds"])
        bets["expected_edge"] = bets["edge"]
        bets.sort_values("expected_edge", ascending=False, inplace=True)
        backtest_path = OUTPUT_DIR / "bets_backtest.csv"
        bets.to_csv(backtest_path, index=False)
        print(f"📄 Exported {len(bets)} bets to {backtest_path}")


if __name__ == "__main__":
    train_and_optimize()
