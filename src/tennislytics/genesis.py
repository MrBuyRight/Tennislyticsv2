import argparse
import os
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz
from sqlalchemy import create_engine, text

from tennislytics.config import DB_PATH, RAW_DATA_DIR, ensure_dirs


ROUND_MAP = {
    "The Final": "F",
    "Semifinals": "SF",
    "Quarterfinals": "QF",
    "4th Round": "R16",
    "3rd Round": "R32",
    "2nd Round": "R64",
    "1st Round": "R128",
}

STAT_COLS = [
    "minutes",
    "w_ace",
    "w_df",
    "w_svpt",
    "w_1stIn",
    "w_1stWon",
    "w_2ndWon",
    "w_bpSaved",
    "w_bpFaced",
    "l_ace",
    "l_df",
    "l_svpt",
    "l_1stIn",
    "l_1stWon",
    "l_2ndWon",
    "l_bpSaved",
    "l_bpFaced",
]


def _parse_sackmann_date(val: str) -> datetime | None:
    if pd.isna(val):
        return None
    try:
        return datetime.strptime(str(val), "%Y%m%d")
    except ValueError:
        return None


def _parse_finance_date(val: str) -> datetime | None:
    if pd.isna(val):
        return None
    for fmt in ("%m/%d/%y", "%m/%d/%Y"):
        try:
            return datetime.strptime(str(val), fmt)
        except ValueError:
            continue
    return None


def _normalize_name(name: str) -> str:
    if pd.isna(name):
        return ""
    return (
        str(name)
        .replace(".", " ")
        .replace(",", " ")
        .replace("-", " ")
        .lower()
        .strip()
    )


def _parse_finance_name(name: str) -> tuple[str, str]:
    """
    Finance format: "Zverev A." -> last_name="zverev", first_initial="a"
    """
    cleaned = _normalize_name(name)
    parts = [p for p in cleaned.split() if p]
    if not parts:
        return "", ""
    last = parts[0]
    first_initial = parts[1][0] if len(parts) > 1 else ""
    return last, first_initial


def _parse_full_name(name: str) -> tuple[str, str]:
    """
    Physics format: "Alexander Zverev" -> first_initial="a", full="alexander zverev"
    """
    cleaned = _normalize_name(name)
    parts = [p for p in cleaned.split() if p]
    if not parts:
        return "", ""
    first_initial = parts[0][0]
    return first_initial, cleaned


def _first_initial_match(finance_name: str, full_name: str) -> bool:
    finance_last, finance_initial = _parse_finance_name(finance_name)
    full_initial, _ = _parse_full_name(full_name)
    return bool(finance_initial) and finance_initial == full_initial


def _name_match(finance_name: str, full_name: str) -> bool:
    if not _first_initial_match(finance_name, full_name):
        return False
    score = fuzz.token_set_ratio(_normalize_name(finance_name), _normalize_name(full_name))
    return score > 85


def _round_match(fin_round: str, sack_round: str) -> bool:
    mapped = ROUND_MAP.get(fin_round, "")
    if not mapped or not sack_round:
        return False
    if mapped == sack_round:
        return True
    # Looser tie-break for smaller events where "1st Round" could be R64/R32.
    if fin_round == "1st Round" and sack_round in {"R128", "R64", "R32"}:
        return True
    return False


def link_datasets(sackmann_df: pd.DataFrame, finance_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns linked dataframe (finance enriched with matched sackmann row) and
    unlinked finance rows.
    """
    sackmann_df = sackmann_df.copy()
    finance_df = finance_df.copy()

    sackmann_df["sack_date"] = sackmann_df["tourney_date"].apply(_parse_sackmann_date)
    finance_df["fin_date"] = finance_df["Date"].apply(_parse_finance_date)

    sackmann_df["surface_norm"] = sackmann_df.get("surface", "").astype(str).str.lower()
    finance_df["surface_norm"] = finance_df.get("Surface", "").astype(str).str.lower()

    linked_rows = []
    unlinked_rows = []

    for _, fin_row in finance_df.iterrows():
        fin_date = fin_row["fin_date"]
        if fin_date is None:
            unlinked_rows.append(fin_row.to_dict())
            continue

        window_start = fin_date - timedelta(days=21)
        window_end = fin_date + timedelta(days=9)

        candidate_df = sackmann_df[
            (sackmann_df["sack_date"] >= window_start)
            & (sackmann_df["sack_date"] <= window_end)
            & (sackmann_df["surface_norm"] == fin_row["surface_norm"])
        ]

        if candidate_df.empty:
            unlinked_rows.append(fin_row.to_dict())
            continue

        candidates = []
        for _, sack_row in candidate_df.iterrows():
            winner_match = _name_match(fin_row["Winner"], sack_row.get("winner_name", ""))
            loser_match = _name_match(fin_row["Loser"], sack_row.get("loser_name", ""))
            if winner_match and loser_match:
                date_diff = abs((sack_row["sack_date"] - fin_date).days)
                round_ok = _round_match(fin_row.get("Round", ""), sack_row.get("round", ""))
                candidates.append((round_ok, date_diff, sack_row))

        if not candidates:
            unlinked_rows.append(fin_row.to_dict())
            continue

        candidates.sort(key=lambda x: (not x[0], x[1]))
        best_row = candidates[0][2]
        merged = fin_row.to_dict()
        merged.update(best_row.to_dict())
        linked_rows.append(merged)

    linked_df = pd.DataFrame(linked_rows)
    unlinked_df = pd.DataFrame(unlinked_rows)
    return linked_df, unlinked_df


def _pick_odds(fin_row: pd.Series) -> tuple[str | None, float | None, float | None]:
    for book, w_key, l_key in [
        ("PSW", "PSW", "PSL"),
        ("B365W", "B365W", "B365L"),
        ("AvgW", "AvgW", "AvgL"),
    ]:
        if w_key in fin_row and l_key in fin_row:
            w_val = fin_row.get(w_key)
            l_val = fin_row.get(l_key)
            if pd.notna(w_val) and pd.notna(l_val):
                return book, float(w_val), float(l_val)
    return None, None, None


def _ensure_schema(engine) -> None:
    matches_columns = {
        "tourney_id": "TEXT",
        "tourney_name": "TEXT",
        "draw_size": "INTEGER",
        "tourney_level": "TEXT",
        "tourney_date": "TEXT",
        "match_num": "INTEGER",
        "winner_seed": "TEXT",
        "winner_entry": "TEXT",
        "winner_hand": "TEXT",
        "winner_ht": "INTEGER",
        "winner_age": "REAL",
        "loser_seed": "TEXT",
        "loser_entry": "TEXT",
        "loser_hand": "TEXT",
        "loser_ht": "INTEGER",
        "loser_age": "REAL",
        "best_of": "INTEGER",
        "w_1stIn": "INTEGER",
        "w_1stWon": "INTEGER",
        "w_2ndWon": "INTEGER",
        "w_SvGms": "INTEGER",
        "w_bpSaved": "INTEGER",
        "w_bpFaced": "INTEGER",
        "l_1stIn": "INTEGER",
        "l_1stWon": "INTEGER",
        "l_2ndWon": "INTEGER",
        "l_SvGms": "INTEGER",
        "l_bpSaved": "INTEGER",
        "l_bpFaced": "INTEGER",
        "winner_rank": "INTEGER",
        "winner_rank_points": "INTEGER",
        "loser_rank": "INTEGER",
        "loser_rank_points": "INTEGER",
    }
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS players (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name_standard TEXT UNIQUE,
                    country TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS matches (
                    match_id TEXT PRIMARY KEY,
                    date TEXT,
                    match_date_real TEXT,
                    winner_id INTEGER,
                    loser_id INTEGER,
                    tourney_id TEXT,
                    tourney_name TEXT,
                    draw_size INTEGER,
                    tourney_level TEXT,
                    tourney_date TEXT,
                    match_num INTEGER,
                    score TEXT,
                    best_of INTEGER,
                    surface TEXT,
                    round TEXT,
                    minutes INTEGER,
                    w_ace INTEGER,
                    l_ace INTEGER,
                    w_df INTEGER,
                    l_df INTEGER,
                    w_svpt INTEGER,
                    l_svpt INTEGER,
                    w_1stIn INTEGER,
                    w_1stWon INTEGER,
                    w_2ndWon INTEGER,
                    w_SvGms INTEGER,
                    w_bpSaved INTEGER,
                    w_bpFaced INTEGER,
                    l_1stIn INTEGER,
                    l_1stWon INTEGER,
                    l_2ndWon INTEGER,
                    l_SvGms INTEGER,
                    l_bpSaved INTEGER,
                    l_bpFaced INTEGER,
                    winner_seed TEXT,
                    winner_entry TEXT,
                    winner_hand TEXT,
                    winner_ht INTEGER,
                    winner_age REAL,
                    loser_seed TEXT,
                    loser_entry TEXT,
                    loser_hand TEXT,
                    loser_ht INTEGER,
                    loser_age REAL,
                    winner_rank INTEGER,
                    winner_rank_points INTEGER,
                    loser_rank INTEGER,
                    loser_rank_points INTEGER,
                    comment TEXT
                )
                """
            )
        )
        existing = {
            row[1] for row in conn.execute(text("PRAGMA table_info(matches)")).fetchall()
        }
        for col_name, col_type in matches_columns.items():
            if col_name not in existing:
                conn.execute(text(f"ALTER TABLE matches ADD COLUMN {col_name} {col_type}"))
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS odds (
                    match_id TEXT,
                    date TEXT,
                    bookmaker TEXT,
                    odds_w REAL,
                    odds_l REAL,
                    PRIMARY KEY (match_id, bookmaker)
                )
                """
            )
        )
        # finance_only table removed in lean schema


def _get_or_create_player(conn, name: str, country: str | None) -> int | None:
    if not name:
        return None
    conn.execute(
        text(
            """
            INSERT OR IGNORE INTO players (name_standard, country)
            VALUES (:name_standard, :country)
            """
        ),
        {"name_standard": name, "country": country},
    )
    row = conn.execute(
        text("SELECT id FROM players WHERE name_standard = :name_standard"),
        {"name_standard": name},
    ).fetchone()
    return row[0] if row else None


def load_to_db(linked_df: pd.DataFrame, db_path: str) -> None:
    engine = create_engine(f"sqlite:///{db_path}")
    _ensure_schema(engine)

    with engine.begin() as conn:
        for _, row in linked_df.iterrows():
            winner = row.get("winner_name")
            loser = row.get("loser_name")
            winner_country = row.get("winner_ioc") if "winner_ioc" in row else None
            loser_country = row.get("loser_ioc") if "loser_ioc" in row else None

            winner_id = _get_or_create_player(conn, winner, winner_country)
            loser_id = _get_or_create_player(conn, loser, loser_country)

            match_id = row.get("match_id")
            if pd.isna(match_id) or not match_id:
                match_id = f"{row.get('tourney_date')}_{winner}_{loser}_{row.get('round')}"

            conn.execute(
                text(
                    """
                    INSERT INTO matches (
                        match_id, date, match_date_real, winner_id, loser_id, score,
                        surface, round, minutes, w_ace, l_ace, w_df, l_df, w_svpt, l_svpt,
                        tourney_id, tourney_name, draw_size, tourney_level, tourney_date, match_num,
                        best_of, w_1stIn, w_1stWon, w_2ndWon, w_SvGms, w_bpSaved, w_bpFaced,
                        l_1stIn, l_1stWon, l_2ndWon, l_SvGms, l_bpSaved, l_bpFaced,
                        winner_seed, winner_entry, winner_hand, winner_ht, winner_age,
                        loser_seed, loser_entry, loser_hand, loser_ht, loser_age,
                        winner_rank, winner_rank_points, loser_rank, loser_rank_points,
                        comment
                    ) VALUES (
                        :match_id, :date, :match_date_real, :winner_id, :loser_id, :score,
                        :surface, :round, :minutes, :w_ace, :l_ace, :w_df, :l_df, :w_svpt, :l_svpt,
                        :tourney_id, :tourney_name, :draw_size, :tourney_level, :tourney_date, :match_num,
                        :best_of, :w_1stIn, :w_1stWon, :w_2ndWon, :w_SvGms, :w_bpSaved, :w_bpFaced,
                        :l_1stIn, :l_1stWon, :l_2ndWon, :l_SvGms, :l_bpSaved, :l_bpFaced,
                        :winner_seed, :winner_entry, :winner_hand, :winner_ht, :winner_age,
                        :loser_seed, :loser_entry, :loser_hand, :loser_ht, :loser_age,
                        :winner_rank, :winner_rank_points, :loser_rank, :loser_rank_points,
                        :comment
                    )
                    ON CONFLICT(match_id) DO UPDATE SET
                        date=excluded.date,
                        match_date_real=excluded.match_date_real,
                        winner_id=excluded.winner_id,
                        loser_id=excluded.loser_id,
                        score=excluded.score,
                        surface=excluded.surface,
                        round=excluded.round,
                        minutes=excluded.minutes,
                        w_ace=excluded.w_ace,
                        l_ace=excluded.l_ace,
                        w_df=excluded.w_df,
                        l_df=excluded.l_df,
                        w_svpt=excluded.w_svpt,
                        l_svpt=excluded.l_svpt,
                        tourney_id=excluded.tourney_id,
                        tourney_name=excluded.tourney_name,
                        draw_size=excluded.draw_size,
                        tourney_level=excluded.tourney_level,
                        tourney_date=excluded.tourney_date,
                        match_num=excluded.match_num,
                        best_of=excluded.best_of,
                        w_1stIn=excluded.w_1stIn,
                        w_1stWon=excluded.w_1stWon,
                        w_2ndWon=excluded.w_2ndWon,
                        w_SvGms=excluded.w_SvGms,
                        w_bpSaved=excluded.w_bpSaved,
                        w_bpFaced=excluded.w_bpFaced,
                        l_1stIn=excluded.l_1stIn,
                        l_1stWon=excluded.l_1stWon,
                        l_2ndWon=excluded.l_2ndWon,
                        l_SvGms=excluded.l_SvGms,
                        l_bpSaved=excluded.l_bpSaved,
                        l_bpFaced=excluded.l_bpFaced,
                        winner_seed=excluded.winner_seed,
                        winner_entry=excluded.winner_entry,
                        winner_hand=excluded.winner_hand,
                        winner_ht=excluded.winner_ht,
                        winner_age=excluded.winner_age,
                        loser_seed=excluded.loser_seed,
                        loser_entry=excluded.loser_entry,
                        loser_hand=excluded.loser_hand,
                        loser_ht=excluded.loser_ht,
                        loser_age=excluded.loser_age,
                        winner_rank=excluded.winner_rank,
                        winner_rank_points=excluded.winner_rank_points,
                        loser_rank=excluded.loser_rank,
                        loser_rank_points=excluded.loser_rank_points,
                        comment=excluded.comment
                    """
                ),
                {
                    "match_id": match_id,
                    "date": row.get("tourney_date"),
                    "match_date_real": row.get("Date"),
                    "winner_id": winner_id,
                    "loser_id": loser_id,
                    "score": row.get("score"),
                    "surface": row.get("surface"),
                    "round": row.get("round"),
                    "minutes": row.get("minutes"),
                    "w_ace": row.get("w_ace"),
                    "l_ace": row.get("l_ace"),
                    "w_df": row.get("w_df"),
                    "l_df": row.get("l_df"),
                    "w_svpt": row.get("w_svpt"),
                    "l_svpt": row.get("l_svpt"),
                    "tourney_id": row.get("tourney_id"),
                    "tourney_name": row.get("tourney_name"),
                    "draw_size": row.get("draw_size"),
                    "tourney_level": row.get("tourney_level"),
                    "tourney_date": row.get("tourney_date"),
                    "match_num": row.get("match_num"),
                    "best_of": row.get("best_of"),
                    "w_1stIn": row.get("w_1stIn"),
                    "w_1stWon": row.get("w_1stWon"),
                    "w_2ndWon": row.get("w_2ndWon"),
                    "w_SvGms": row.get("w_SvGms"),
                    "w_bpSaved": row.get("w_bpSaved"),
                    "w_bpFaced": row.get("w_bpFaced"),
                    "l_1stIn": row.get("l_1stIn"),
                    "l_1stWon": row.get("l_1stWon"),
                    "l_2ndWon": row.get("l_2ndWon"),
                    "l_SvGms": row.get("l_SvGms"),
                    "l_bpSaved": row.get("l_bpSaved"),
                    "l_bpFaced": row.get("l_bpFaced"),
                    "winner_seed": row.get("winner_seed"),
                    "winner_entry": row.get("winner_entry"),
                    "winner_hand": row.get("winner_hand"),
                    "winner_ht": row.get("winner_ht"),
                    "winner_age": row.get("winner_age"),
                    "loser_seed": row.get("loser_seed"),
                    "loser_entry": row.get("loser_entry"),
                    "loser_hand": row.get("loser_hand"),
                    "loser_ht": row.get("loser_ht"),
                    "loser_age": row.get("loser_age"),
                    "winner_rank": row.get("winner_rank"),
                    "winner_rank_points": row.get("winner_rank_points"),
                    "loser_rank": row.get("loser_rank"),
                    "loser_rank_points": row.get("loser_rank_points"),
                    "comment": row.get("Comment"),
                },
            )

            bookmaker, odds_w, odds_l = _pick_odds(row)
            if bookmaker:
                conn.execute(
                    text(
                        """
                        INSERT OR IGNORE INTO odds (match_id, date, bookmaker, odds_w, odds_l)
                        VALUES (:match_id, :date, :bookmaker, :odds_w, :odds_l)
                        """
                    ),
                    {
                        "match_id": match_id,
                        "date": row.get("Date"),
                        "bookmaker": bookmaker,
                        "odds_w": odds_w,
                        "odds_l": odds_l,
                    },
                )

    # Ensure every winner/loser id in matches has a players row
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT OR IGNORE INTO players (id, name_standard)
                SELECT winner_id, NULL FROM matches
                WHERE winner_id IS NOT NULL
                UNION
                SELECT loser_id, NULL FROM matches
                WHERE loser_id IS NOT NULL
                """
            )
        )


def load_sackmann_matches(sackmann_df: pd.DataFrame, db_path: str) -> None:
    engine = create_engine(f"sqlite:///{db_path}")
    _ensure_schema(engine)

    with engine.begin() as conn:
        for _, row in sackmann_df.iterrows():
            winner = row.get("winner_name")
            loser = row.get("loser_name")
            winner_country = row.get("winner_ioc") if "winner_ioc" in row else None
            loser_country = row.get("loser_ioc") if "loser_ioc" in row else None

            winner_id = _get_or_create_player(conn, winner, winner_country)
            loser_id = _get_or_create_player(conn, loser, loser_country)

            match_id = row.get("match_id")
            if pd.isna(match_id) or not match_id:
                match_id = f"{row.get('tourney_date')}_{winner}_{loser}_{row.get('round')}"

            conn.execute(
                text(
                    """
                    INSERT OR IGNORE INTO matches (
                        match_id, date, match_date_real, winner_id, loser_id, score,
                        surface, round, minutes, w_ace, l_ace, w_df, l_df, w_svpt, l_svpt,
                        tourney_id, tourney_name, draw_size, tourney_level, tourney_date, match_num,
                        best_of, w_1stIn, w_1stWon, w_2ndWon, w_SvGms, w_bpSaved, w_bpFaced,
                        l_1stIn, l_1stWon, l_2ndWon, l_SvGms, l_bpSaved, l_bpFaced,
                        winner_seed, winner_entry, winner_hand, winner_ht, winner_age,
                        loser_seed, loser_entry, loser_hand, loser_ht, loser_age,
                        winner_rank, winner_rank_points, loser_rank, loser_rank_points,
                        comment
                    ) VALUES (
                        :match_id, :date, :match_date_real, :winner_id, :loser_id, :score,
                        :surface, :round, :minutes, :w_ace, :l_ace, :w_df, :l_df, :w_svpt, :l_svpt,
                        :tourney_id, :tourney_name, :draw_size, :tourney_level, :tourney_date, :match_num,
                        :best_of, :w_1stIn, :w_1stWon, :w_2ndWon, :w_SvGms, :w_bpSaved, :w_bpFaced,
                        :l_1stIn, :l_1stWon, :l_2ndWon, :l_SvGms, :l_bpSaved, :l_bpFaced,
                        :winner_seed, :winner_entry, :winner_hand, :winner_ht, :winner_age,
                        :loser_seed, :loser_entry, :loser_hand, :loser_ht, :loser_age,
                        :winner_rank, :winner_rank_points, :loser_rank, :loser_rank_points,
                        :comment
                    )
                    """
                ),
                {
                    "match_id": match_id,
                    "date": row.get("tourney_date"),
                    "match_date_real": row.get("date"),
                    "winner_id": winner_id,
                    "loser_id": loser_id,
                    "score": row.get("score"),
                    "surface": row.get("surface"),
                    "round": row.get("round"),
                    "minutes": row.get("minutes"),
                    "w_ace": row.get("w_ace"),
                    "l_ace": row.get("l_ace"),
                    "w_df": row.get("w_df"),
                    "l_df": row.get("l_df"),
                    "w_svpt": row.get("w_svpt"),
                    "l_svpt": row.get("l_svpt"),
                    "tourney_id": row.get("tourney_id"),
                    "tourney_name": row.get("tourney_name"),
                    "draw_size": row.get("draw_size"),
                    "tourney_level": row.get("tourney_level"),
                    "tourney_date": row.get("tourney_date"),
                    "match_num": row.get("match_num"),
                    "best_of": row.get("best_of"),
                    "w_1stIn": row.get("w_1stIn"),
                    "w_1stWon": row.get("w_1stWon"),
                    "w_2ndWon": row.get("w_2ndWon"),
                    "w_SvGms": row.get("w_SvGms"),
                    "w_bpSaved": row.get("w_bpSaved"),
                    "w_bpFaced": row.get("w_bpFaced"),
                    "l_1stIn": row.get("l_1stIn"),
                    "l_1stWon": row.get("l_1stWon"),
                    "l_2ndWon": row.get("l_2ndWon"),
                    "l_SvGms": row.get("l_SvGms"),
                    "l_bpSaved": row.get("l_bpSaved"),
                    "l_bpFaced": row.get("l_bpFaced"),
                    "winner_seed": row.get("winner_seed"),
                    "winner_entry": row.get("winner_entry"),
                    "winner_hand": row.get("winner_hand"),
                    "winner_ht": row.get("winner_ht"),
                    "winner_age": row.get("winner_age"),
                    "loser_seed": row.get("loser_seed"),
                    "loser_entry": row.get("loser_entry"),
                    "loser_hand": row.get("loser_hand"),
                    "loser_ht": row.get("loser_ht"),
                    "loser_age": row.get("loser_age"),
                    "winner_rank": row.get("winner_rank"),
                    "winner_rank_points": row.get("winner_rank_points"),
                    "loser_rank": row.get("loser_rank"),
                    "loser_rank_points": row.get("loser_rank_points"),
                    "comment": row.get("comment"),
                },
            )


def backfill_players_from_sackmann(sackmann_df: pd.DataFrame, db_path: str) -> None:
    """Populate missing player names/countries from raw Sackmann data."""
    required = {"winner_id", "winner_name", "loser_id", "loser_name"}
    if not required.issubset(set(sackmann_df.columns)):
        return

    winners = sackmann_df[["winner_id", "winner_name"]].rename(
        columns={"winner_id": "player_id", "winner_name": "name_standard"}
    )
    losers = sackmann_df[["loser_id", "loser_name"]].rename(
        columns={"loser_id": "player_id", "loser_name": "name_standard"}
    )
    winners["country"] = sackmann_df.get("winner_ioc")
    losers["country"] = sackmann_df.get("loser_ioc")

    merged = pd.concat([winners, losers], ignore_index=True)
    merged = merged.dropna(subset=["player_id", "name_standard"])
    merged["player_id"] = pd.to_numeric(merged["player_id"], errors="coerce")
    merged = merged.dropna(subset=["player_id"])

    if merged.empty:
        return

    # Pick the most common name per player_id
    name_counts = (
        merged.groupby(["player_id", "name_standard"])
        .size()
        .reset_index(name="cnt")
        .sort_values(["player_id", "cnt"], ascending=[True, False])
    )
    best_names = name_counts.drop_duplicates("player_id")

    # Pick a non-null country if present
    countries = (
        merged.dropna(subset=["country"])
        .groupby("player_id")["country"]
        .first()
        .reset_index()
    )
    best = best_names.merge(countries, on="player_id", how="left")

    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        existing = conn.execute(text("SELECT id, name_standard FROM players")).fetchall()
        existing_by_id = {row[0]: row[1] for row in existing}
        existing_names = {row[1] for row in existing if row[1]}

        for _, row in best.iterrows():
            pid = int(row["player_id"])
            name = row["name_standard"]
            country = row.get("country")

            current_name = existing_by_id.get(pid)
            if current_name:
                continue
            if name in existing_names:
                # Avoid violating unique name constraint
                continue

            try:
                conn.execute(
                    text(
                        """
                        INSERT INTO players (id, name_standard, country)
                        VALUES (:id, :name_standard, :country)
                        ON CONFLICT(id) DO UPDATE SET
                            name_standard=COALESCE(players.name_standard, excluded.name_standard),
                            country=COALESCE(players.country, excluded.country)
                        """
                    ),
                    {"id": pid, "name_standard": name, "country": country},
                )
                if name:
                    existing_names.add(name)
            except Exception:
                # Skip any conflicting name_standard rows
                continue


def sync_sackmann_stats(sackmann_df: pd.DataFrame, db_path: str) -> None:
    """Ensure matches table has all Sackmann columns populated where possible."""
    if sackmann_df.empty:
        return

    df = sackmann_df.copy()
    if "match_id" not in df.columns:
        df["match_id"] = df.apply(
            lambda r: f"{r.get('tourney_date')}_{r.get('winner_name')}_{r.get('loser_name')}_{r.get('round')}",
            axis=1,
        )

    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        existing_cols = {
            row[1] for row in conn.execute(text("PRAGMA table_info(matches)")).fetchall()
        }

        # Add any missing columns from Sackmann
        for col in df.columns:
            if col in existing_cols:
                continue
            if col in {"winner_name", "loser_name", "winner_id", "loser_id"}:
                continue
            # Infer column type
            series = df[col]
            if pd.api.types.is_integer_dtype(series):
                col_type = "INTEGER"
            elif pd.api.types.is_float_dtype(series):
                col_type = "REAL"
            else:
                col_type = "TEXT"
            conn.execute(text(f"ALTER TABLE matches ADD COLUMN {col} {col_type}"))
            existing_cols.add(col)

        updatable_cols = [
            c
            for c in df.columns
            if c in existing_cols
            and c not in {"match_id", "winner_id", "loser_id", "winner_name", "loser_name"}
        ]
        if not updatable_cols:
            return

        update_sql = "UPDATE matches SET {sets} WHERE match_id = :match_id"
        for _, row in df.iterrows():
            if pd.isna(row.get("match_id")):
                continue
            payload = {"match_id": row.get("match_id")}
            sets = []
            for col in updatable_cols:
                val = row.get(col)
                if pd.isna(val):
                    continue
                payload[col] = val
                sets.append(f"{col} = :{col}")
            if sets:
                conn.execute(text(update_sql.format(sets=", ".join(sets))), payload)


def repair_match_player_ids(sackmann_df: pd.DataFrame, db_path: str) -> None:
    """Re-attach winner_id/loser_id from Sackmann names to players table ids."""
    if sackmann_df.empty:
        return

    df = sackmann_df.copy()
    if "match_id" not in df.columns:
        df["match_id"] = df.apply(
            lambda r: f"{r.get('tourney_date')}_{r.get('winner_name')}_{r.get('loser_name')}_{r.get('round')}",
            axis=1,
        )

    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        for _, row in df.iterrows():
            match_id = row.get("match_id")
            if pd.isna(match_id):
                continue
            winner = row.get("winner_name")
            loser = row.get("loser_name")
            winner_country = row.get("winner_ioc") if "winner_ioc" in row else None
            loser_country = row.get("loser_ioc") if "loser_ioc" in row else None

            winner_id = _get_or_create_player(conn, winner, winner_country)
            loser_id = _get_or_create_player(conn, loser, loser_country)

            conn.execute(
                text(
                    """
                    UPDATE matches
                    SET winner_id = :winner_id, loser_id = :loser_id
                    WHERE match_id = :match_id
                    """
                ),
                {
                    "winner_id": winner_id,
                    "loser_id": loser_id,
                    "match_id": match_id,
                },
            )


def backfill_match_surfaces(db_path: str) -> None:
    """Fill missing surfaces using majority surface by tournament, then default to Hard."""
    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                UPDATE matches
                SET surface = (
                    SELECT m2.surface
                    FROM matches m2
                    WHERE m2.tourney_name = matches.tourney_name
                      AND m2.surface IS NOT NULL
                    GROUP BY m2.surface
                    ORDER BY COUNT(*) DESC
                    LIMIT 1
                )
                WHERE surface IS NULL
                  AND tourney_name IS NOT NULL
                """
            )
        )
        conn.execute(
            text(
                """
                UPDATE matches
                SET surface = 'Hard'
                WHERE surface IS NULL
                """
            )
        )


def ensure_match_key_flags(db_path: str) -> None:
    """Populate match_key and coverage flags on matches."""
    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        existing = {
            row[1] for row in conn.execute(text("PRAGMA table_info(matches)")).fetchall()
        }
        for col_name, col_type in {
            "match_key": "TEXT",
            "source": "TEXT",
            "has_stats": "INTEGER",
            "has_odds": "INTEGER",
        }.items():
            if col_name not in existing:
                conn.execute(text(f"ALTER TABLE matches ADD COLUMN {col_name} {col_type}"))

        # Compute match_key using date + player names + round + surface
        conn.execute(
            text(
                """
                UPDATE matches
                SET match_key = (
                    COALESCE(date, '') || '|' ||
                    COALESCE(
                        (SELECT name_standard FROM players p WHERE p.id = matches.winner_id),
                        ''
                    ) || '|' ||
                    COALESCE(
                        (SELECT name_standard FROM players p WHERE p.id = matches.loser_id),
                        ''
                    ) || '|' ||
                    COALESCE(round, '') || '|' ||
                    COALESCE(lower(surface), '')
                )
                WHERE match_key IS NULL
                """
            )
        )

        # has_stats = any stat column present
        stat_checks = " OR ".join([f"{c} IS NOT NULL" for c in STAT_COLS])
        conn.execute(
            text(
                f"""
                UPDATE matches
                SET has_stats = CASE WHEN {stat_checks} THEN 1 ELSE 0 END
                """
            )
        )
        # has_odds = match_id exists in odds
        conn.execute(
            text(
                """
                UPDATE matches
                SET has_odds = CASE
                    WHEN EXISTS (SELECT 1 FROM odds o WHERE o.match_id = matches.match_id)
                    THEN 1 ELSE 0 END
                """
            )
        )
        # source label
        conn.execute(
            text(
                """
                UPDATE matches
                SET source = CASE
                    WHEN has_stats = 1 THEN 'sackmann'
                    ELSE 'finance'
                END
                WHERE source IS NULL
                """
            )
        )


def fill_stats_from_sackmann_by_key(sackmann_df: pd.DataFrame, db_path: str) -> None:
    """Fill missing stats by matching on date + winner/loser name + round."""
    if sackmann_df.empty:
        return

    df = sackmann_df.copy()
    df["key_date"] = df.get("tourney_date")
    df["key_round"] = df.get("round")
    df["key_winner"] = df.get("winner_name").map(_normalize_name)
    df["key_loser"] = df.get("loser_name").map(_normalize_name)
    df["match_key"] = (
        df["key_date"].astype(str)
        + "|"
        + df["key_winner"].fillna("")
        + "|"
        + df["key_loser"].fillna("")
        + "|"
        + df["key_round"].astype(str)
    )

    stat_cols = [
        "minutes",
        "w_ace",
        "w_df",
        "w_svpt",
        "w_1stIn",
        "w_1stWon",
        "w_2ndWon",
        "w_bpSaved",
        "w_bpFaced",
        "l_ace",
        "l_df",
        "l_svpt",
        "l_1stIn",
        "l_1stWon",
        "l_2ndWon",
        "l_bpSaved",
        "l_bpFaced",
    ]
    stat_cols = [c for c in stat_cols if c in df.columns]

    # Build lookup
    lookup = (
        df[["match_key"] + stat_cols]
        .dropna(subset=["match_key"])
        .drop_duplicates("match_key")
        .set_index("match_key")
    )
    if lookup.empty:
        return

    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        matches = pd.read_sql(
            """
            SELECT m.match_id, m.date, m.round, m.winner_id, m.loser_id
            FROM matches m
            """,
            conn,
        )
        players = pd.read_sql("SELECT id, name_standard FROM players", conn)

    if matches.empty:
        return

    players_map = players.set_index("id")["name_standard"]
    matches["winner_name"] = matches["winner_id"].map(players_map)
    matches["loser_name"] = matches["loser_id"].map(players_map)
    matches["key_winner"] = matches["winner_name"].map(_normalize_name)
    matches["key_loser"] = matches["loser_name"].map(_normalize_name)
    matches["match_key"] = (
        matches["date"].astype(str)
        + "|"
        + matches["key_winner"].fillna("")
        + "|"
        + matches["key_loser"].fillna("")
        + "|"
        + matches["round"].astype(str)
    )

    to_update = matches.merge(
        lookup.reset_index(), on="match_key", how="inner"
    )
    if to_update.empty:
        return

    update_cols = [c for c in stat_cols if c in to_update.columns]
    if not update_cols:
        return

    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        sql = "UPDATE matches SET {sets} WHERE match_id = :match_id"
        for _, row in to_update.iterrows():
            payload = {"match_id": row["match_id"]}
            sets = []
            for col in update_cols:
                val = row.get(col)
                if pd.isna(val):
                    continue
                payload[col] = val
                sets.append(f"{col} = :{col}")
            if sets:
                conn.execute(text(sql.format(sets=", ".join(sets))), payload)


def load_finance_only(unlinked_df: pd.DataFrame, db_path: str) -> None:
    if unlinked_df.empty:
        return
    engine = create_engine(f"sqlite:///{db_path}")
    _ensure_schema(engine)

    needed_cols = ["Date", "Winner", "Loser", "Round", "Surface"]
    for col in needed_cols:
        if col not in unlinked_df.columns:
            unlinked_df[col] = None

    with engine.begin() as conn:
        for _, row in unlinked_df.iterrows():
            winner = row.get("Winner")
            loser = row.get("Loser")
            surface = row.get("Surface")
            round_val = row.get("Round")
            date_val = row.get("Date")
            bookmaker, odds_w, odds_l = _pick_odds(row)

            winner_id = _get_or_create_player(conn, winner, None)
            loser_id = _get_or_create_player(conn, loser, None)

            match_id = f"{date_val}_{winner}_{loser}_{round_val}_{surface}"
            conn.execute(
                text(
                    """
                    INSERT OR IGNORE INTO matches (
                        match_id, date, match_date_real, winner_id, loser_id, surface, round
                    ) VALUES (
                        :match_id, :date, :match_date_real, :winner_id, :loser_id, :surface, :round
                    )
                    """
                ),
                {
                    "match_id": match_id,
                    "date": date_val,
                    "match_date_real": date_val,
                    "winner_id": winner_id,
                    "loser_id": loser_id,
                    "surface": surface,
                    "round": round_val,
                },
            )
            if bookmaker:
                conn.execute(
                    text(
                        """
                        INSERT OR IGNORE INTO odds (match_id, date, bookmaker, odds_w, odds_l)
                        VALUES (:match_id, :date, :bookmaker, :odds_w, :odds_l)
                        """
                    ),
                    {
                        "match_id": match_id,
                        "date": date_val,
                        "bookmaker": bookmaker,
                        "odds_w": odds_w,
                        "odds_l": odds_l,
                    },
                )


def write_unlinked_log(unlinked_df: pd.DataFrame, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cols = ["Date", "Winner", "Loser", "Round", "Surface"]
    for col in cols:
        if col not in unlinked_df.columns:
            unlinked_df[col] = None
    unlinked_df[cols].to_csv(output_path, index=False)


def write_raw_tables(
    sackmann_df: pd.DataFrame, finance_df: pd.DataFrame, db_path: str
) -> None:
    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        sackmann_df.to_sql("raw_sackmann", conn, if_exists="replace", index=False)
        finance_df.to_sql("raw_finance", conn, if_exists="replace", index=False)


def _load_csvs(path_value: str, pattern: str) -> pd.DataFrame:
    path = Path(path_value)
    if path.is_dir():
        files = sorted(path.glob(pattern))
        if not files:
            raise FileNotFoundError(f"No files matched {pattern} in {path}")
        return pd.concat((pd.read_csv(p) for p in files), ignore_index=True)
    if "*" in path_value:
        files = sorted(Path(".").glob(path_value))
        if not files:
            raise FileNotFoundError(f"No files matched {path_value}")
        return pd.concat((pd.read_csv(p) for p in files), ignore_index=True)
    if not path.exists() and path.parent.exists():
        # If a single file path was provided but doesn't exist, try matching
        # the expected pattern within the same directory.
        files = sorted(path.parent.glob(pattern))
        if files:
            return pd.concat((pd.read_csv(p) for p in files), ignore_index=True)
    return pd.read_csv(path)


def _is_finance_csv(path: Path) -> bool:
    try:
        header = pd.read_csv(path, nrows=1)
    except Exception:
        return False
    cols = set(header.columns)
    required = {"Date", "Winner", "Loser", "Surface"}
    return required.issubset(cols) and "winner_name" not in cols


def _load_finance_csvs(path_value: str) -> pd.DataFrame:
    path = Path(path_value)
    files: list[Path] = []

    if path.is_dir():
        files = sorted(path.glob("men_lta*.csv"))
        # Include other finance-format CSVs in the same directory (e.g. 2025 (1).csv)
        extras = [
            p
            for p in sorted(path.glob("*.csv"))
            if p not in files and _is_finance_csv(p)
        ]
        files += extras
    elif "*" in path_value:
        files = sorted(Path(".").glob(path_value))
        files = [p for p in files if _is_finance_csv(p)]
    else:
        if path.exists():
            files = [path]
        elif path.parent.exists():
            files = sorted(path.parent.glob("men_lta*.csv"))
            extras = [
                p
                for p in sorted(path.parent.glob("*.csv"))
                if p not in files and _is_finance_csv(p)
            ]
            files += extras

    if not files:
        raise FileNotFoundError(f"No finance CSVs found in {path_value}")
    return pd.concat((pd.read_csv(p) for p in files), ignore_index=True)


def main() -> None:
    ensure_dirs()
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Merge Sackmann and Tennis-Data into tennis.db")
    parser.add_argument(
        "--sackmann",
        default=str(RAW_DATA_DIR),
        help="Path to atp_matches CSV or directory containing atp_matches*.csv",
    )
    parser.add_argument(
        "--finance",
        default=str(RAW_DATA_DIR),
        help="Path to men_lta CSV or directory containing men_lta*.csv",
    )
    parser.add_argument(
        "--db",
        default=str(DB_PATH),
        help="Path to output sqlite DB",
    )
    parser.add_argument(
        "--unlinked-log",
        default=str(base_dir / "data" / "debug" / "unlinked_log.csv"),
        help="Path to write unlinked rows log",
    )
    args = parser.parse_args()

    sackmann_df = _load_csvs(args.sackmann, "atp_matches*.csv")
    finance_df = _load_finance_csvs(args.finance)

    write_raw_tables(sackmann_df, finance_df, args.db)
    linked_df, unlinked_df = link_datasets(sackmann_df, finance_df)
    # Full Sackmann coverage
    load_sackmann_matches(sackmann_df, args.db)
    # Load linked odds + any finance-linked updates
    load_to_db(linked_df, args.db)
    # Backfill names from raw Sackmann
    backfill_players_from_sackmann(sackmann_df, args.db)
    # Ensure all Sackmann stats are populated on matches
    sync_sackmann_stats(sackmann_df, args.db)
    # Repair winner/loser ids (avoid raw id overwrite)
    repair_match_player_ids(sackmann_df, args.db)
    # Backfill missing surfaces
    backfill_match_surfaces(args.db)
    # Fill remaining stats by fuzzy key match
    fill_stats_from_sackmann_by_key(sackmann_df, args.db)
    # Compute match_key + flags
    ensure_match_key_flags(args.db)
    # Finance-only rows -> matches + odds
    load_finance_only(unlinked_df, args.db)
    write_unlinked_log(unlinked_df, args.unlinked_log)


if __name__ == "__main__":
    main()
