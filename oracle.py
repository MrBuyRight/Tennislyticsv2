"""
TENNISLYTICS: THE ORACLE (DEPLOYMENT)
1. Trains and saves the final model.
2. Provides a Live Interface to predict matches.
"""

from __future__ import annotations

import math
import os
import pickle
import re
import sqlite3
from datetime import datetime, timezone
from dataclasses import dataclass
from difflib import SequenceMatcher

import pandas as pd

from config import DB_PATH, MODELS_DIR, ensure_dirs
from feature_set import LEAN_FEATURES

DB_NAME = str(DB_PATH)

PAPER_SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_trades (
    paper_id TEXT PRIMARY KEY,
    upcoming_id TEXT,
    source TEXT,
    fetched_at TEXT,
    commence_time TEXT,
    tournament TEXT,
    surface TEXT,
    player1 TEXT,
    player2 TEXT,
    player1_id INTEGER,
    player2_id INTEGER,
    player1_name_std TEXT,
    player2_name_std TEXT,
    odds_p1 REAL,
    odds_p2 REAL,
    model_prob_p1 REAL,
    model_prob_p2 REAL,
    edge_p1 REAL,
    edge_p2 REAL,
    decision TEXT,
    bet_on TEXT,
    bet_on_id INTEGER,
    stake REAL,
    strategy TEXT,
    created_at TEXT,
    settled_at TEXT,
    result TEXT,
    pnl REAL,
    match_id TEXT,
    notes TEXT
);
CREATE INDEX IF NOT EXISTS idx_paper_trades_settle ON paper_trades(settled_at);
CREATE INDEX IF NOT EXISTS idx_paper_trades_players ON paper_trades(player1_id, player2_id);
"""

# --- CONFIGURATION ---
FEATURES = LEAN_FEATURES

ELO_START = 1500.0
ELO_K = 20


def get_db():
    return sqlite3.connect(DB_NAME)


def ensure_paper_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(PAPER_SCHEMA)
    conn.commit()


def _paper_id(upcoming_id: str, fetched_at: str | None) -> str:
    if fetched_at:
        return f"{upcoming_id}|{fetched_at}"
    return upcoming_id


def _parse_dates(df: pd.DataFrame) -> pd.Series:
    real_date = pd.to_datetime(df["match_date_real"], errors="coerce", format="%m/%d/%y")
    real_date = real_date.combine_first(
        pd.to_datetime(df["match_date_real"], errors="coerce", format="%m/%d/%Y")
    )
    fallback_date = pd.to_datetime(df["date"], errors="coerce", format="%Y%m%d")
    return real_date.combine_first(fallback_date)


@dataclass
class PlayerSnapshot:
    player_id: int
    name: str
    elo_global: float
    elo_surf: float
    last_rank: int | None
    last_match_date: pd.Timestamp | None
    dominance: float | None
    clutch: float | None
    serve_pct: float | None
    return_win_pct: float | None
    ace_rate: float | None
    df_rate: float | None
    first_in_pct: float | None
    first_win_pct: float | None
    second_win_pct: float | None
    first_serve_eff: float | None
    bp_saved_pct: float | None
    bp_conv_pct: float | None
    fatigue_minutes_7d: float | None
    fatigue_minutes_30d: float | None
    dominance_short: float | None
    clutch_short: float | None
    serve_pct_short: float | None
    return_win_pct_short: float | None


def _model_path(surface: str) -> str:
    return str(MODELS_DIR / f"model_{surface.lower()}.pkl")


def load_model(surface: str):
    ensure_dirs()
    model_file = _model_path(surface)
    if not os.path.exists(model_file):
        raise FileNotFoundError(
            f"Model file not found: {model_file}. "
            "Run trainer.py to create surface models."
        )
    with open(model_file, "rb") as f:
        return pickle.load(f)


def _normalize_person_name(name: str) -> str:
    cleaned = name.replace("&apos;", "")
    cleaned = re.sub(r"[^a-zA-Z\\s]", " ", cleaned)
    cleaned = re.sub(r"\\s+", " ", cleaned).strip().lower()
    return cleaned


def _split_initial_last(name: str) -> tuple[str | None, str | None]:
    tokens = _normalize_person_name(name).split()
    if len(tokens) < 2:
        return None, None
    first = tokens[0]
    if len(first) == 1:
        return first, tokens[-1]
    return None, tokens[-1]


def _best_name_match(candidates: list[tuple[int, str]], target: str, initial: str | None) -> tuple[int, str] | None:
    target_norm = _normalize_person_name(target)
    best = None
    best_score = 0.0
    for pid, name in candidates:
        name_norm = _normalize_person_name(name)
        if initial:
            parts = name_norm.split()
            if not parts or parts[0][0] != initial:
                continue
        score = SequenceMatcher(None, target_norm, name_norm).ratio()
        if score > best_score:
            best_score = score
            best = (pid, name)
    if best and best_score >= 0.6:
        return best
    return None


def _resolve_player_id(conn: sqlite3.Connection, player_name: str) -> tuple[int, str] | None:
    if not player_name:
        return None
    cursor = conn.cursor()
    normalized = _normalize_person_name(player_name)

    # Exact case-insensitive match
    cursor.execute(
        "SELECT id, name_standard FROM players WHERE lower(name_standard) = ? LIMIT 1",
        (normalized,),
    )
    res = cursor.fetchone()
    if res:
        return int(res[0]), str(res[1])

    # Broad LIKE match
    cursor.execute(
        "SELECT id, name_standard FROM players WHERE lower(name_standard) LIKE ? LIMIT 1",
        (f"%{normalized}%",),
    )
    res = cursor.fetchone()
    if res:
        return int(res[0]), str(res[1])

    # Initial + last name match (e.g., "C. Alcaraz")
    initial, last = _split_initial_last(player_name)
    if last:
        cursor.execute(
            "SELECT id, name_standard FROM players WHERE lower(name_standard) LIKE ?",
            (f"% {last}",),
        )
        candidates = [(int(r[0]), str(r[1])) for r in cursor.fetchall()]
        if not candidates:
            cursor.execute(
                "SELECT id, name_standard FROM players WHERE lower(name_standard) LIKE ?",
                (f"%{last}%",),
            )
            candidates = [(int(r[0]), str(r[1])) for r in cursor.fetchall()]
        best = _best_name_match(candidates, player_name, initial)
        if best:
            return best

    # Fallback: best similarity over any partial last-name matches
    if last:
        cursor.execute(
            "SELECT id, name_standard FROM players WHERE lower(name_standard) LIKE ?",
            (f"%{last}%",),
        )
        candidates = [(int(r[0]), str(r[1])) for r in cursor.fetchall()]
        best = _best_name_match(candidates, player_name, None)
        if best:
            return best

    return None


def _compute_elos(conn: sqlite3.Connection) -> tuple[dict[int, float], dict[str, dict[int, float]]]:
    matches = pd.read_sql(
        """
        SELECT match_id, match_date_real, date, winner_id, loser_id, surface
        FROM matches
        """,
        conn,
    )
    matches["match_date"] = _parse_dates(matches)
    matches = matches.dropna(subset=["match_date"]).sort_values(["match_date", "match_id"])

    global_elo: dict[int, float] = {}
    surface_elo: dict[str, dict[int, float]] = {
        "Hard": {},
        "Clay": {},
        "Grass": {},
    }
    for _, row in matches.iterrows():
        winner = int(row["winner_id"])
        loser = int(row["loser_id"])
        surface = row["surface"] if row["surface"] in surface_elo else "Hard"

        w_elo = global_elo.get(winner, ELO_START)
        l_elo = global_elo.get(loser, ELO_START)
        expected_w = 1.0 / (1.0 + 10 ** ((l_elo - w_elo) / 400))
        expected_l = 1.0 - expected_w
        global_elo[winner] = w_elo + ELO_K * (1 - expected_w)
        global_elo[loser] = l_elo + ELO_K * (0 - expected_l)

        w_s = surface_elo[surface].get(winner, ELO_START)
        l_s = surface_elo[surface].get(loser, ELO_START)
        expected_sw = 1.0 / (1.0 + 10 ** ((l_s - w_s) / 400))
        expected_sl = 1.0 - expected_sw
        surface_elo[surface][winner] = w_s + ELO_K * (1 - expected_sw)
        surface_elo[surface][loser] = l_s + ELO_K * (0 - expected_sl)
    return global_elo, surface_elo


def _player_recent_stats(conn: sqlite3.Connection, player_id: int) -> dict[str, float] | None:
    query = """
    SELECT
        match_date_real,
        date,
        winner_id,
        loser_id,
        minutes,
        w_ace,
        w_df,
        w_svpt,
        w_1stIn,
        w_1stWon,
        w_2ndWon,
        l_ace,
        l_df,
        l_svpt,
        l_1stIn,
        l_1stWon,
        l_2ndWon,
        w_bpSaved,
        w_bpFaced,
        l_bpSaved,
        l_bpFaced
    FROM matches
    WHERE winner_id = ? OR loser_id = ?
    ORDER BY date ASC
    """
    df = pd.read_sql(query, conn, params=(player_id, player_id))
    if df.empty:
        return None
    df["match_date"] = _parse_dates(df)
    df = df.dropna(subset=["match_date"]).sort_values("match_date")

    history = []
    for _, row in df.iterrows():
        if int(row["winner_id"]) == player_id:
            sv_pt = row["w_svpt"] or 0
            first_in = row["w_1stIn"] or 0
            first_won = row["w_1stWon"] or 0
            second_won = row["w_2ndWon"] or 0
            ace = row["w_ace"] or 0
            dfp = row["w_df"] or 0
            ret_pt = row["l_svpt"] or 0
            ret_won = (row["l_svpt"] or 0) - ((row["l_1stWon"] or 0) + (row["l_2ndWon"] or 0))
            bp_faced = row["w_bpFaced"] or 0
            bp_saved = row["w_bpSaved"] or 0
            bp_chances = row["l_bpFaced"] or 0
            bp_converted = (row["l_bpFaced"] or 0) - (row["l_bpSaved"] or 0)
        else:
            sv_pt = row["l_svpt"] or 0
            first_in = row["l_1stIn"] or 0
            first_won = row["l_1stWon"] or 0
            second_won = row["l_2ndWon"] or 0
            ace = row["l_ace"] or 0
            dfp = row["l_df"] or 0
            ret_pt = row["w_svpt"] or 0
            ret_won = (row["w_svpt"] or 0) - ((row["w_1stWon"] or 0) + (row["w_2ndWon"] or 0))
            bp_faced = row["l_bpFaced"] or 0
            bp_saved = row["l_bpSaved"] or 0
            bp_chances = row["w_bpFaced"] or 0
            bp_converted = (row["w_bpFaced"] or 0) - (row["w_bpSaved"] or 0)

        if sv_pt == 0 or ret_pt == 0:
            continue

        serve_win_pct = (first_won + second_won) / sv_pt if sv_pt else 0
        return_win_pct = ret_won / ret_pt if ret_pt else 0
        first_in_pct = first_in / sv_pt if sv_pt else 0
        first_win_pct = first_won / first_in if first_in else 0
        second_pts = max(sv_pt - first_in, 0)
        second_win_pct = second_won / second_pts if second_pts else 0
        first_serve_eff = first_in_pct * first_win_pct
        ace_rate = ace / sv_pt if sv_pt else 0
        df_rate = dfp / sv_pt if sv_pt else 0
        bp_saved_pct = (bp_saved / bp_faced) if bp_faced else 0.5
        bp_conv_pct = (bp_converted / bp_chances) if bp_chances else 0.5
        serve_loss_pct = max(1 - serve_win_pct, 0.01)
        dominance = return_win_pct / serve_loss_pct
        clutch = bp_saved_pct * bp_conv_pct

        history.append(
            {
                "dominance": dominance,
                "clutch": clutch,
                "serve_pct": serve_win_pct,
                "return_win_pct": return_win_pct,
                "ace_rate": ace_rate,
                "df_rate": df_rate,
                "first_in_pct": first_in_pct,
                "first_win_pct": first_win_pct,
                "second_win_pct": second_win_pct,
                "first_serve_eff": first_serve_eff,
                "bp_saved_pct": bp_saved_pct,
                "bp_conv_pct": bp_conv_pct,
                "minutes": row.get("minutes", 0) or 0,
                "match_date": row["match_date"],
            }
        )

    if len(history) < 5:
        return None

    recent = history[-50:]
    recent_short = history[-10:]
    keys = [
        "dominance",
        "clutch",
        "serve_pct",
        "return_win_pct",
        "ace_rate",
        "df_rate",
        "first_in_pct",
        "first_win_pct",
        "second_win_pct",
        "first_serve_eff",
        "bp_saved_pct",
        "bp_conv_pct",
    ]
    base = {key: sum(m[key] for m in recent) / len(recent) for key in keys}
    short = {key: sum(m[key] for m in recent_short) / len(recent_short) for key in keys}

    latest_date = recent[-1]["match_date"]
    def _sum_minutes(days: int) -> float:
        total = 0.0
        for m in recent:
            m_date = m["match_date"]
            if m_date is None or pd.isna(m_date):
                continue
            delta = (latest_date - m_date).days
            if 0 < delta <= days:
                total += m["minutes"]
        return total

    base["fatigue_minutes_7d"] = _sum_minutes(7)
    base["fatigue_minutes_30d"] = _sum_minutes(30)
    base["dominance_short"] = short["dominance"]
    base["clutch_short"] = short["clutch"]
    base["serve_pct_short"] = short["serve_pct"]
    base["return_win_pct_short"] = short["return_win_pct"]
    return base


def _latest_rank(conn: sqlite3.Connection, player_id: int) -> int | None:
    query = """
    SELECT winner_id, loser_id, winner_rank, loser_rank, date
    FROM matches
    WHERE winner_id = ? OR loser_id = ?
    ORDER BY date DESC
    LIMIT 1
    """
    df = pd.read_sql(query, conn, params=(player_id, player_id))
    if df.empty:
        return None
    row = df.iloc[0]
    if int(row["winner_id"]) == player_id:
        return int(row["winner_rank"]) if pd.notna(row["winner_rank"]) else None
    return int(row["loser_rank"]) if pd.notna(row["loser_rank"]) else None


def _last_match_date(conn: sqlite3.Connection, player_id: int) -> pd.Timestamp | None:
    query = """
    SELECT match_date_real, date
    FROM matches
    WHERE winner_id = ? OR loser_id = ?
    ORDER BY date DESC
    LIMIT 1
    """
    df = pd.read_sql(query, conn, params=(player_id, player_id))
    if df.empty:
        return None
    return _parse_dates(df).iloc[0]


def _log_rank(rank: int | None) -> float:
    if rank is None or rank <= 0:
        return math.log2(500)
    return math.log2(rank)


def get_latest_snapshot(player_name: str, surface: str) -> PlayerSnapshot | None:
    conn = get_db()
    res = _resolve_player_id(conn, player_name)
    if not res:
        print(f"Player '{player_name}' not found in DB.")
        conn.close()
        return None
    player_id, name = res

    global_elos, surface_elos = _compute_elos(conn)
    elo_global = global_elos.get(player_id, ELO_START)
    elo_surf = surface_elos.get(surface, {}).get(player_id, ELO_START)

    recent_stats = _player_recent_stats(conn, player_id)
    if recent_stats is None:
        print(f"No recent stats found for {name}")
        conn.close()
        return None

    last_rank = _latest_rank(conn, player_id)
    last_match_date = _last_match_date(conn, player_id)
    conn.close()

    return PlayerSnapshot(
        player_id=player_id,
        name=name,
        elo_global=elo_global,
        elo_surf=elo_surf,
        last_rank=last_rank,
        last_match_date=last_match_date,
        dominance=recent_stats["dominance"],
        clutch=recent_stats["clutch"],
        serve_pct=recent_stats["serve_pct"],
        return_win_pct=recent_stats["return_win_pct"],
        ace_rate=recent_stats["ace_rate"],
        df_rate=recent_stats["df_rate"],
        first_in_pct=recent_stats["first_in_pct"],
        first_win_pct=recent_stats["first_win_pct"],
        second_win_pct=recent_stats["second_win_pct"],
            first_serve_eff=recent_stats["first_serve_eff"],
        bp_saved_pct=recent_stats["bp_saved_pct"],
        bp_conv_pct=recent_stats["bp_conv_pct"],
        fatigue_minutes_7d=recent_stats.get("fatigue_minutes_7d"),
        fatigue_minutes_30d=recent_stats.get("fatigue_minutes_30d"),
        dominance_short=recent_stats.get("dominance_short"),
        clutch_short=recent_stats.get("clutch_short"),
        serve_pct_short=recent_stats.get("serve_pct_short"),
        return_win_pct_short=recent_stats.get("return_win_pct_short"),
    )


def _build_input(stats1: PlayerSnapshot, stats2: PlayerSnapshot, market_implied: float) -> dict:
    log_rank_diff = _log_rank(stats2.last_rank) - _log_rank(stats1.last_rank)
    fatigue_minutes_30d_diff = (stats1.fatigue_minutes_30d or 0) - (stats2.fatigue_minutes_30d or 0)
    return {
        "elo_diff_surf": stats1.elo_surf - stats2.elo_surf,
        "elo_diff_global": stats1.elo_global - stats2.elo_global,
        "log_rank_diff": log_rank_diff,
        "dominance_diff": (stats1.dominance or 0.0) - (stats2.dominance or 0.0),
        "clutch_diff": (stats1.clutch or 0.0) - (stats2.clutch or 0.0),
        "serve_form_diff": (stats1.serve_pct or 0.0) - (stats2.serve_pct or 0.0),
        "return_win_pct_diff": (stats1.return_win_pct or 0.0) - (stats2.return_win_pct or 0.0),
        "fatigue_minutes_30d_diff": fatigue_minutes_30d_diff,
        "first_serve_eff_diff": (stats1.first_serve_eff or 0.0) - (stats2.first_serve_eff or 0.0),
        "market_implied": market_implied,
    }


def predict_match(
    p1_input: str, p2_input: str, odds_1: float, odds_2: float, surface: str = "Hard"
) -> None:
    model = load_model(surface)

    if surface not in {"Hard", "Clay", "Grass"}:
        surface = "Hard"
    stats1 = get_latest_snapshot(p1_input, surface)
    stats2 = get_latest_snapshot(p2_input, surface)
    if stats1 is None or stats2 is None:
        return

    raw_input_vector = pd.DataFrame([_build_input(stats1, stats2, 1 / odds_1)])
    input_vector = raw_input_vector.fillna(0)
    prob_p1_raw = float(model.predict_proba(input_vector)[0][1])
    market_p1 = 1 / odds_1
    # Confidence uses feature coverage + recent activity
    feature_coverage = raw_input_vector.notna().mean(axis=1).iloc[0]
    days = 30 if stats1.last_match_date is None else (pd.Timestamp.today() - stats1.last_match_date).days
    time_decay = max(0.1, min(1.0, 1.0 - (days / 90)))
    confidence = feature_coverage * time_decay
    prob_p1 = market_p1 + (prob_p1_raw - market_p1) * confidence
    prob_p2 = 1 - prob_p1

    print(f"\n--- MATCH ANALYSIS: {stats1.name} vs {stats2.name} ({surface}) ---")
    print(f"Surface Elo: {stats1.name} {stats1.elo_surf:.1f} | {stats2.name} {stats2.elo_surf:.1f}")
    print(f"Model Probability (raw): {stats1.name} ({prob_p1_raw:.1%})")
    print(f"Market-Blend Prob:       {stats1.name} ({prob_p1:.1%}) | {stats2.name} ({prob_p2:.1%})")

    implied_1 = 1 / odds_1
    edge_1 = prob_p1 - implied_1
    implied_2 = 1 / odds_2
    edge_2 = prob_p2 - implied_2

    print(f"\n[{stats1.name}] Odds: {odds_1} (Implied {implied_1:.1%}) -> Edge: {edge_1:+.1%}")
    print(f"[{stats2.name}] Odds: {odds_2} (Implied {implied_2:.1%}) -> Edge: {edge_2:+.1%}")

    def _stake(edge: float, odds: float) -> float:
        return max(0.0, min(0.02, 0.15 * (edge / odds)))

    verdict = "PASS (No Value)"
    stake = 0.0
    if odds_1 >= 1.4 and prob_p1 >= 0.95 and edge_1 > 0:
        stake = _stake(edge_1, odds_1)
        verdict = f"BET {stats1.name} (Lock)"
    elif odds_2 >= 1.4 and prob_p2 >= 0.95 and edge_2 > 0:
        stake = _stake(edge_2, odds_2)
        verdict = f"BET {stats2.name} (Lock)"
    elif 2.5 <= odds_1 <= 4.0 and prob_p1 >= 0.50 and market_p1 <= 0.40:
        if (stats1.serve_pct or 0) > (stats2.serve_pct or 0) and (stats1.first_serve_eff or 0) > (stats2.first_serve_eff or 0):
            stake = _stake(edge_1, odds_1)
            verdict = f"BET {stats1.name} (Value Upset)"
    elif 2.5 <= odds_2 <= 4.0 and prob_p2 >= 0.50 and (1 / odds_2) <= 0.40:
        if (stats2.serve_pct or 0) > (stats1.serve_pct or 0) and (stats2.first_serve_eff or 0) > (stats1.first_serve_eff or 0):
            stake = _stake(edge_2, odds_2)
            verdict = f"BET {stats2.name} (Value Upset)"

    if (0.3 <= prob_p1 <= 0.7 and abs(edge_1) < 0.12) or (0.3 <= prob_p2 <= 0.7 and abs(edge_2) < 0.12):
        verdict = "PASS (No Bet Zone)"
        stake = 0.0

    if stake > 0:
        print(f"Suggested Stake: {stake * 100:.2f}% of bankroll")

    print(f"\n>>> ORACLE VERDICT: {verdict}")


def generate_signals(preview_all: bool = False, record_paper: bool = False) -> None:
    """Generate betting signals from upcoming_matches table."""
    conn = get_db()
    if record_paper:
        ensure_paper_schema(conn)
    
    # Load upcoming matches
    try:
        df = pd.read_sql(
            """
            SELECT id, source, player1, player2, odds_p1, odds_p2, surface, tournament,
                   commence_time, fetched_at
            FROM upcoming_matches
            WHERE odds_p1 IS NOT NULL AND odds_p2 IS NOT NULL
            ORDER BY commence_time
            """,
            conn,
        )
    except Exception:
        print("No upcoming_matches table. Run: python ingest_upcoming.py")
        conn.close()
        return
    
    if df.empty:
        print("No upcoming matches with odds found.")
        conn.close()
        return
    
    print(f"\n🎾 ANALYZING {len(df)} UPCOMING MATCHES...")
    print("="*60)
    
    signals = []
    previews = []
    skipped_missing_stats = 0
    skipped_missing_model = 0
    for _, row in df.iterrows():
        p1, p2 = row["player1"], row["player2"]
        odds_1, odds_2 = row["odds_p1"], row["odds_p2"]
        surface = row["surface"] or "Hard"
        upcoming_id = row["id"]
        source = row.get("source")
        fetched_at = row.get("fetched_at")
        p1_id, p1_std = (None, None)
        p2_id, p2_std = (None, None)
        resolved_1 = _resolve_player_id(conn, p1)
        if resolved_1:
            p1_id, p1_std = resolved_1
        resolved_2 = _resolve_player_id(conn, p2)
        if resolved_2:
            p2_id, p2_std = resolved_2
        
        # Get player snapshots
        stats1 = get_latest_snapshot(p1, surface)
        stats2 = get_latest_snapshot(p2, surface)
        
        if stats1 is None or stats2 is None:
            skipped_missing_stats += 1
            if record_paper:
                paper_id = _paper_id(upcoming_id, fetched_at)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO paper_trades (
                        paper_id, upcoming_id, source, fetched_at, commence_time, tournament,
                        surface, player1, player2, player1_id, player2_id, player1_name_std,
                        player2_name_std, odds_p1, odds_p2, decision, strategy, created_at, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        paper_id,
                        upcoming_id,
                        source,
                        fetched_at,
                        row.get("commence_time"),
                        row.get("tournament"),
                        surface,
                        p1,
                        p2,
                        p1_id,
                        p2_id,
                        p1_std,
                        p2_std,
                        odds_1,
                        odds_2,
                        "SKIP",
                        "missing_stats",
                        datetime.now(timezone.utc).isoformat(),
                        "player_stats_missing",
                    ),
                )
            continue
        
        # Load model
        try:
            model = load_model(surface)
        except FileNotFoundError:
            skipped_missing_model += 1
            if record_paper:
                paper_id = _paper_id(upcoming_id, fetched_at)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO paper_trades (
                        paper_id, upcoming_id, source, fetched_at, commence_time, tournament,
                        surface, player1, player2, player1_id, player2_id, player1_name_std,
                        player2_name_std, odds_p1, odds_p2, decision, strategy, created_at, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        paper_id,
                        upcoming_id,
                        source,
                        fetched_at,
                        row.get("commence_time"),
                        row.get("tournament"),
                        surface,
                        p1,
                        p2,
                        p1_id,
                        p2_id,
                        p1_std,
                        p2_std,
                        odds_1,
                        odds_2,
                        "SKIP",
                        "missing_model",
                        datetime.now(timezone.utc).isoformat(),
                        "surface_model_missing",
                    ),
                )
            continue
        
        # Build feature vector
        input_vector = pd.DataFrame([_build_input(stats1, stats2, 1 / odds_1)]).fillna(0)
        
        # Get prediction
        prob_p1 = float(model.predict_proba(input_vector)[0][1])
        
        # Calculate edges
        implied_1 = 1 / odds_1
        implied_2 = 1 / odds_2
        edge_1 = prob_p1 - implied_1
        edge_2 = (1 - prob_p1) - implied_2
        
        # Store preview row
        previews.append(
            {
                "match": f"{p1_std or p1} vs {p2_std or p2}",
                "tournament": row["tournament"],
                "surface": surface,
                "odds_p1": odds_1,
                "odds_p2": odds_2,
                "model_prob_p1": prob_p1,
                "model_prob_p2": 1 - prob_p1,
                "edge_p1": edge_1,
                "edge_p2": edge_2,
            }
        )

        # Signal logic
        bet_on = None
        bet_on_id = None
        stake = 0.0
        reason = ""
        
        # Strategy A: Lock (high confidence)
        if prob_p1 >= 0.70 and edge_1 > 0.05 and odds_1 >= 1.4:
            bet_on = p1_std or p1
            bet_on_id = p1_id
            stake = min(0.02, 0.15 * edge_1 / odds_1)
            reason = "Lock" if prob_p1 >= 0.95 else "Value"
        elif (1 - prob_p1) >= 0.70 and edge_2 > 0.05 and odds_2 >= 1.4:
            bet_on = p2_std or p2
            bet_on_id = p2_id
            stake = min(0.02, 0.15 * edge_2 / odds_2)
            reason = "Lock" if (1 - prob_p1) >= 0.95 else "Value"
        # Strategy B: Value Upset
        elif 2.5 <= odds_1 <= 4.0 and prob_p1 >= 0.50 and implied_1 <= 0.40:
            bet_on = p1_std or p1
            bet_on_id = p1_id
            stake = min(0.02, 0.15 * edge_1 / odds_1)
            reason = "Upset"
        elif 2.5 <= odds_2 <= 4.0 and (1 - prob_p1) >= 0.50 and implied_2 <= 0.40:
            bet_on = p2_std or p2
            bet_on_id = p2_id
            stake = min(0.02, 0.15 * edge_2 / odds_2)
            reason = "Upset"
        
        decision = "PASS"
        if bet_on and stake > 0:
            decision = "BET"
            is_p1 = bet_on_id == p1_id if bet_on_id and p1_id else bet_on == (p1_std or p1)
            signals.append({
                "match": f"{p1_std or p1} vs {p2_std or p2}",
                "tournament": row["tournament"],
                "surface": surface,
                "bet": bet_on,
                "odds": odds_1 if is_p1 else odds_2,
                "model_prob": f"{prob_p1:.1%}" if is_p1 else f"{1-prob_p1:.1%}",
                "edge": f"{edge_1:.1%}" if is_p1 else f"{edge_2:.1%}",
                "stake": f"{stake*100:.2f}%",
                "type": reason,
            })

        if record_paper:
            paper_id = _paper_id(upcoming_id, fetched_at)
            conn.execute(
                """
                INSERT OR IGNORE INTO paper_trades (
                    paper_id, upcoming_id, source, fetched_at, commence_time, tournament,
                    surface, player1, player2, player1_id, player2_id, player1_name_std,
                    player2_name_std, odds_p1, odds_p2, model_prob_p1, model_prob_p2,
                    edge_p1, edge_p2, decision, bet_on, bet_on_id, stake, strategy, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    paper_id,
                    upcoming_id,
                    source,
                    fetched_at,
                    row.get("commence_time"),
                    row.get("tournament"),
                    surface,
                    p1,
                    p2,
                    p1_id,
                    p2_id,
                    p1_std,
                    p2_std,
                    odds_1,
                    odds_2,
                    prob_p1,
                    1 - prob_p1,
                    edge_1,
                    edge_2,
                    decision,
                    bet_on,
                    bet_on_id,
                    stake,
                    reason or "pass",
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
    
    if not signals:
        print("\n⚠️  No qualifying bets found.")
        if preview_all:
            print("\n📋 PREVIEW (all matches with odds)")
            print("-" * 60)
            for p in previews:
                print(f"📍 {p['match']} ({p['surface']})")
                print(f"   Odds: {p['odds_p1']} / {p['odds_p2']}")
                print(
                    f"   Model: {p['model_prob_p1']:.1%} | {p['model_prob_p2']:.1%} "
                    f"Edge: {p['edge_p1']:+.1%} | {p['edge_p2']:+.1%}"
                )
                print()
        if skipped_missing_stats:
            print(f"\nℹ️  Skipped (missing stats): {skipped_missing_stats}")
        if skipped_missing_model:
            print(f"ℹ️  Skipped (missing models): {skipped_missing_model}")
        if record_paper:
            conn.commit()
            conn.close()
        else:
            conn.close()
        return
    
    # Display signals
    print(f"\n🎯 SIGNALS: {len(signals)} bets")
    print("-" * 60)
    for s in signals:
        print(f"📍 {s['match']} ({s['surface']})")
        print(f"   BET: {s['bet']} @ {s['odds']} ({s['type']})")
        print(f"   Model: {s['model_prob']} | Edge: {s['edge']} | Stake: {s['stake']}")
        print()

    if preview_all:
        print("\n📋 PREVIEW (all matches with odds)")
        print("-" * 60)
        for p in previews:
            print(f"📍 {p['match']} ({p['surface']})")
            print(f"   Odds: {p['odds_p1']} / {p['odds_p2']}")
            print(
                f"   Model: {p['model_prob_p1']:.1%} | {p['model_prob_p2']:.1%} "
                f"Edge: {p['edge_p1']:+.1%} | {p['edge_p2']:+.1%}"
            )
            print()

    if skipped_missing_stats:
        print(f"\nℹ️  Skipped (missing stats): {skipped_missing_stats}")
    if skipped_missing_model:
        print(f"ℹ️  Skipped (missing models): {skipped_missing_model}")
    if record_paper:
        conn.commit()
    conn.close()
    
    # Save to CSV
    pd.DataFrame(signals).to_csv("bets_today.csv", index=False)
    print(f"✅ Saved to bets_today.csv")


def main() -> None:
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description="Tennislytics Oracle")
    parser.add_argument("--signals", action="store_true", help="Generate betting signals")
    parser.add_argument("--preview", action="store_true", help="Show all scored matches")
    parser.add_argument("--paper", action="store_true", help="Log paper trades to DB")
    parser.add_argument("player1", nargs="?", help="Player 1 name")
    parser.add_argument("player2", nargs="?", help="Player 2 name")
    parser.add_argument("odds1", nargs="?", type=float, help="Odds for player 1")
    parser.add_argument("odds2", nargs="?", type=float, help="Odds for player 2")
    parser.add_argument("surface", nargs="?", default="Hard", help="Surface")
    
    args = parser.parse_args()
    
    if args.signals:
        generate_signals(preview_all=args.preview, record_paper=args.paper)
    elif args.player1 and args.player2 and args.odds1 and args.odds2:
        predict_match(args.player1, args.player2, args.odds1, args.odds2, args.surface)
    else:
        print("\n🎾 TENNISLYTICS ORACLE")
        print("="*40)
        p1 = input("Player 1 Name: ")
        p2 = input("Player 2 Name: ")
        o1 = float(input(f"Odds for {p1}: "))
        o2 = float(input(f"Odds for {p2}: "))
        surface = input("Surface (Hard/Clay/Grass) [Hard]: ").strip() or "Hard"
        predict_match(p1, p2, o1, o2, surface)


if __name__ == "__main__":
    main()
