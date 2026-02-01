#!/usr/bin/env python3
"""
TENNISLYTICS: PAPER TRADING MANAGER
Settle paper trades and report performance over time.
"""

from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime, timedelta, timezone

from config import DB_PATH, ensure_dirs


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


def _parse_commence(value: str | None) -> datetime | None:
    if not value:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%d.%m.%YT%H:%M"):
        try:
            return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _date_key(dt: datetime) -> str:
    return dt.strftime("%Y%m%d")


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(PAPER_SCHEMA)
    conn.commit()


def _find_match(conn: sqlite3.Connection, p1_id: int | None, p2_id: int | None,
                commence_time: str | None, surface: str | None) -> tuple[str, int] | None:
    if not p1_id or not p2_id:
        return None
    base_dt = _parse_commence(commence_time)
    if not base_dt:
        return None
    start = _date_key(base_dt - timedelta(days=3))
    end = _date_key(base_dt + timedelta(days=3))

    rows = conn.execute(
        """
        SELECT match_id, winner_id, loser_id, surface, date
        FROM matches
        WHERE date BETWEEN ? AND ?
          AND ((winner_id = ? AND loser_id = ?) OR (winner_id = ? AND loser_id = ?))
        ORDER BY date ASC
        """,
        (start, end, p1_id, p2_id, p2_id, p1_id),
    ).fetchall()
    if not rows:
        return None
    if surface:
        for row in rows:
            if row[3] and row[3].lower() == surface.lower():
                return row[0], int(row[1])
    return rows[0][0], int(rows[0][1])


def settle() -> None:
    ensure_dirs()
    conn = sqlite3.connect(DB_PATH)
    ensure_schema(conn)
    pending = conn.execute(
        """
        SELECT paper_id, player1_id, player2_id, commence_time, surface, decision,
               bet_on_id, stake, odds_p1, odds_p2, player1_name_std, player2_name_std
        FROM paper_trades
        WHERE settled_at IS NULL
        """
    ).fetchall()

    if not pending:
        print("No pending paper trades to settle.")
        conn.close()
        return

    settled = 0
    skipped = 0
    for row in pending:
        (
            paper_id,
            p1_id,
            p2_id,
            commence_time,
            surface,
            decision,
            bet_on_id,
            stake,
            odds_p1,
            odds_p2,
            p1_std,
            p2_std,
        ) = row
        match = _find_match(conn, p1_id, p2_id, commence_time, surface)
        if not match:
            skipped += 1
            continue
        match_id, winner_id = match

        pnl = 0.0
        result = "pass"
        if decision == "BET" and bet_on_id and stake:
            if bet_on_id == winner_id:
                odds = odds_p1 if bet_on_id == p1_id else odds_p2
                pnl = float(stake) * (float(odds) - 1.0) if odds else 0.0
                result = "win"
            else:
                pnl = -float(stake)
                result = "loss"
        elif decision == "SKIP":
            result = "skip"

        conn.execute(
            """
            UPDATE paper_trades
            SET settled_at = ?, result = ?, pnl = ?, match_id = ?
            WHERE paper_id = ?
            """,
            (datetime.now(timezone.utc).isoformat(), result, pnl, match_id, paper_id),
        )
        settled += 1

    conn.commit()
    conn.close()
    print(f"Settled {settled} trades. Pending (no match yet): {skipped}")


def report() -> None:
    ensure_dirs()
    conn = sqlite3.connect(DB_PATH)
    ensure_schema(conn)

    rows = conn.execute(
        """
        SELECT decision, result, stake, pnl
        FROM paper_trades
        WHERE settled_at IS NOT NULL
        """
    ).fetchall()
    conn.close()

    if not rows:
        print("No settled paper trades yet.")
        return

    bets = [r for r in rows if r[0] == "BET"]
    wins = [r for r in bets if r[1] == "win"]
    losses = [r for r in bets if r[1] == "loss"]
    total_stake = sum(float(r[2] or 0) for r in bets)
    total_pnl = sum(float(r[3] or 0) for r in bets)
    roi = (total_pnl / total_stake * 100) if total_stake else 0.0
    win_rate = (len(wins) / len(bets) * 100) if bets else 0.0

    print("📊 PAPER TRADING REPORT")
    print("=" * 40)
    print(f"Total bets: {len(bets)}")
    print(f"Wins: {len(wins)} | Losses: {len(losses)} | Win%: {win_rate:.1f}%")
    print(f"Total stake: {total_stake:.4f} | PnL: {total_pnl:.4f} | ROI: {roi:.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper trading utilities")
    parser.add_argument("action", choices=["settle", "report"], help="Action to run")
    args = parser.parse_args()

    if args.action == "settle":
        settle()
    else:
        report()


if __name__ == "__main__":
    main()
