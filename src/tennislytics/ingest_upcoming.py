"""
TENNISLYTICS: UNIFIED UPCOMING MATCH INGESTION
One script. One table. Two APIs.

Usage:
    python ingest_upcoming.py                # Fetch from all available APIs
    python ingest_upcoming.py --source odds  # Odds API only
    python ingest_upcoming.py --source statpal  # StatPal only
"""

import argparse
import json
import os
import sqlite3
from datetime import datetime, timezone

import requests
from rapidfuzz import fuzz

from tennislytics.config import DB_PATH, ensure_dirs

DB_PATH = os.getenv("TENNIS_DB", str(DB_PATH))

# === FILTERS ===
def _allowed_tournament(name: str | None) -> bool:
    if not name:
        return False
    n = name.lower()
    if "doubles" in n:
        return False
    if "wta" in n:
        return False
    if "atp" in n or "challenger" in n:
        return True
    return False

# === SCHEMA ===
SCHEMA = """
CREATE TABLE IF NOT EXISTS upcoming_matches (
    id TEXT PRIMARY KEY,
    source TEXT,
    player1 TEXT,
    player2 TEXT,
    commence_time TEXT,
    tournament TEXT,
    surface TEXT,
    odds_p1 REAL,
    odds_p2 REAL,
    raw_json TEXT,
    fetched_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_upcoming_time ON upcoming_matches(commence_time);
"""


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def upsert_match(conn: sqlite3.Connection, match: dict) -> None:
    conn.execute(
        """
        INSERT INTO upcoming_matches (id, source, player1, player2, commence_time, 
                                       tournament, surface, odds_p1, odds_p2, raw_json, fetched_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            source=excluded.source,
            player1=excluded.player1,
            player2=excluded.player2,
            commence_time=excluded.commence_time,
            tournament=excluded.tournament,
            surface=excluded.surface,
            odds_p1=excluded.odds_p1,
            odds_p2=excluded.odds_p2,
            raw_json=excluded.raw_json,
            fetched_at=excluded.fetched_at
        """,
        (
            match["id"],
            match["source"],
            match["player1"],
            match["player2"],
            match.get("commence_time"),
            match.get("tournament"),
            match.get("surface"),
            match.get("odds_p1"),
            match.get("odds_p2"),
            json.dumps(match.get("raw", {})),
            datetime.now(timezone.utc).isoformat(),
        ),
    )


# === ODDS API ===
def fetch_odds_api() -> list[dict]:
    """Fetch upcoming matches from The Odds API."""
    api_key = os.getenv("ODDS_API_KEY")
    if not api_key:
        print("⚠️  ODDS_API_KEY not set, skipping Odds API.")
        return []

    print("📡 Fetching from The Odds API...")
    
    # Get available tennis sports
    try:
        sports_resp = requests.get(
            "https://api.the-odds-api.com/v4/sports",
            params={"apiKey": api_key},
            timeout=15,
        )
        sports_resp.raise_for_status()
        tennis_sports = [s["key"] for s in sports_resp.json() if s["key"].startswith("tennis_")]
    except Exception as e:
        print(f"❌ Odds API sports list failed: {e}")
        return []

    if not tennis_sports:
        print("⚠️  No tennis sports available on your Odds API plan.")
        return []

    matches = []
    for sport_key in tennis_sports[:5]:  # Limit to first 5 tennis tournaments
        try:
            resp = requests.get(
                f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds",
                params={"apiKey": api_key, "regions": "us,eu", "markets": "h2h", "oddsFormat": "decimal"},
                timeout=15,
            )
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            
            for event in resp.json():
                # Extract best odds from bookmakers
                odds_p1, odds_p2 = None, None
                home = event.get("home_team", "")
                away = event.get("away_team", "")
                tournament_title = event.get("sport_title") or event.get("sport_key") or ""
                if not _allowed_tournament(tournament_title):
                    continue
                
                for bookmaker in event.get("bookmakers", []):
                    for market in bookmaker.get("markets", []):
                        if market.get("key") != "h2h":
                            continue
                        for outcome in market.get("outcomes", []):
                            if outcome.get("name") == home:
                                price = outcome.get("price")
                                if price and (odds_p1 is None or price > odds_p1):
                                    odds_p1 = price
                            elif outcome.get("name") == away:
                                price = outcome.get("price")
                                if price and (odds_p2 is None or price > odds_p2):
                                    odds_p2 = price
                
                matches.append({
                    "id": f"odds_{event.get('id')}",
                    "source": "odds_api",
                    "player1": home,
                    "player2": away,
                    "commence_time": event.get("commence_time"),
                    "tournament": tournament_title or sport_key.replace("tennis_", "").replace("_", " ").title(),
                    "surface": None,  # Odds API doesn't provide surface
                    "odds_p1": odds_p1,
                    "odds_p2": odds_p2,
                    "raw": event,
                })
        except requests.HTTPError as e:
            if e.response.status_code == 401:
                print("❌ Odds API: Invalid API key.")
                break
            print(f"⚠️  Odds API {sport_key}: {e}")
        except Exception as e:
            print(f"⚠️  Odds API {sport_key}: {e}")

    print(f"✅ Odds API: {len(matches)} matches.")
    return matches


# === STATPAL API ===
def _normalize_name(name: str | None) -> str:
    if not name:
        return ""
    return "".join(ch for ch in name.lower() if ch.isalnum() or ch.isspace()).strip()


def _fetch_statpal_odds(api_key: str) -> dict[str, dict]:
    """Return odds keyed by match_id, by player-pair, and a list for fuzzy matching."""
    odds_url = "https://statpal.io/api/v1/tennis/odds"
    odds_by_match: dict[str, dict] = {}
    odds_by_pair: dict[str, dict] = {}
    odds_rows: list[dict] = []
    try:
        resp = requests.get(odds_url, params={"access_key": api_key}, timeout=15)
        if resp.status_code == 401:
            print("❌ StatPal odds: Invalid API key.")
            return {}
        resp.raise_for_status()
        payload = resp.json()
        odds_root = payload.get("odds", {})
        tourneys = odds_root.get("tournament", []) or []
        if isinstance(tourneys, dict):
            tourneys = [tourneys]
        if isinstance(tourneys, str):
            tourneys = []
        for tourney in tourneys:
            if not isinstance(tourney, dict):
                continue
            matches_container = tourney.get("matches", {}) or {}
            match_list = matches_container.get("match", []) or []
            if isinstance(match_list, dict):
                match_list = [match_list]
            if isinstance(match_list, str):
                match_list = []
            for match in match_list:
                if not isinstance(match, dict):
                    continue
                match_id = str(match.get("id") or match.get("match_id") or "")
                players = match.get("player", []) or []
                if isinstance(players, dict):
                    players = [players]
                if isinstance(players, str) or len(players) < 2:
                    continue
                p1 = players[0].get("name") if isinstance(players[0], dict) else None
                p2 = players[1].get("name") if isinstance(players[1], dict) else None
                if not p1 or not p2:
                    continue
                odds_p1, odds_p2 = None, None
                odds_data = match.get("odds", {})
                types = odds_data.get("type", []) or []
                if isinstance(types, dict):
                    types = [types]
                if isinstance(types, str):
                    types = []
                for t in types:
                    if not isinstance(t, dict):
                        continue
                    if t.get("value") not in {"Home/Away", "Match Winner", "Winner", "Moneyline"}:
                        continue
                    bookmakers = t.get("bookmaker", []) or []
                    if isinstance(bookmakers, dict):
                        bookmakers = [bookmakers]
                    if isinstance(bookmakers, str):
                        bookmakers = []
                    for book in bookmakers:
                        if not isinstance(book, dict):
                            continue
                        odds_list = book.get("odd", []) or []
                        if isinstance(odds_list, dict):
                            odds_list = [odds_list]
                        if isinstance(odds_list, str):
                            odds_list = []
                        for odd in odds_list:
                            if not isinstance(odd, dict):
                                continue
                            name = odd.get("name")
                            val = odd.get("value")
                            try:
                                val = float(val)
                            except (TypeError, ValueError):
                                continue
                            if name == "Home" and (odds_p1 is None or val > odds_p1):
                                odds_p1 = val
                            elif name == "Away" and (odds_p2 is None or val > odds_p2):
                                odds_p2 = val
                if odds_p1 and odds_p2:
                    record = {"odds_p1": odds_p1, "odds_p2": odds_p2}
                    if match_id:
                        odds_by_match[match_id] = record
                    if p1 and p2:
                        pair_key = f"{p1}||{p2}"
                        odds_by_pair[pair_key] = record
                        odds_rows.append(
                            {
                                "match_id": match_id,
                                "p1": p1,
                                "p2": p2,
                                "tournament": tourney.get("name", ""),
                                "odds_p1": odds_p1,
                                "odds_p2": odds_p2,
                            }
                        )
    except Exception as e:  # noqa: BLE001
        print(f"⚠️  StatPal odds fetch failed: {e}")
    return {"by_match": odds_by_match, "by_pair": odds_by_pair, "rows": odds_rows}


def fetch_statpal() -> list[dict]:
    """Fetch upcoming matches from StatPal API."""
    api_key = os.getenv("STATPAL_API_KEY")
    if not api_key:
        print("⚠️  STATPAL_API_KEY not set, skipping StatPal.")
        return []

    print("📡 Fetching from StatPal API...")
    
    matches = []
    base_url = "https://statpal.io/api/v1/tennis"
    odds_lookup = _fetch_statpal_odds(api_key)
    odds_by_match = odds_lookup.get("by_match", {})
    odds_by_pair = odds_lookup.get("by_pair", {})
    odds_rows = odds_lookup.get("rows", [])
    
    # Fetch today + next 7 days for upcoming matches
    day_tokens = ["d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7"]
    
    for day_token in day_tokens:
        try:
            resp = requests.get(
                f"{base_url}/daily/{day_token}",
                params={"access_key": api_key},
                timeout=15,
            )
            if resp.status_code == 401:
                print("❌ StatPal: Invalid API key.")
                return []
            if resp.status_code != 200:
                continue
            
            data = resp.json()
            scores = data.get("scores", {})
            tourneys = scores.get("tournament", [])
            
            # Normalize to list
            if isinstance(tourneys, dict):
                tourneys = [tourneys]
            if isinstance(tourneys, str):
                tourneys = []
            
            for tourney in tourneys:
                if not isinstance(tourney, dict):
                    continue
                
                tourney_name = tourney.get("name", "")
                surface = tourney.get("surface")
                match_list = tourney.get("match", [])
                
                if isinstance(match_list, dict):
                    match_list = [match_list]
                
                for match in match_list:
                    if not isinstance(match, dict):
                        continue
                    
                    # Skip finished matches
                    status = match.get("status", "").lower()
                    if status in ("finished", "ended", "completed"):
                        continue
                    
                    players = match.get("player", [])
                    p1 = players[0].get("name") if len(players) > 0 else None
                    p2 = players[1].get("name") if len(players) > 1 else None
                    
                    if not p1 or not p2:
                        continue
                    
                    # Parse start time
                    date_str = match.get("date", "")
                    time_str = match.get("time", "")
                    commence = f"{date_str}T{time_str}" if date_str and time_str else None
                    
                    # Extract odds (prefer pre-match odds endpoint)
                    odds_p1, odds_p2 = None, None
                match_id = match.get("id") or match.get("match_id")
                if not _allowed_tournament(tourney_name):
                    continue
                    if match_id and str(match_id) in odds_by_match:
                        odds_p1 = odds_by_match[str(match_id)]["odds_p1"]
                        odds_p2 = odds_by_match[str(match_id)]["odds_p2"]
                    if odds_p1 is None or odds_p2 is None:
                        pair_key = f"{p1}||{p2}"
                        if pair_key in odds_by_pair:
                            odds_p1 = odds_by_pair[pair_key]["odds_p1"]
                            odds_p2 = odds_by_pair[pair_key]["odds_p2"]
                    if odds_p1 is None or odds_p2 is None:
                        # Fuzzy match on player names (handles initials/abbrev)
                        target_1 = _normalize_name(p1)
                        target_2 = _normalize_name(p2)
                        best = None
                        best_score = 0
                        for row in odds_rows:
                            cand_1 = _normalize_name(row.get("p1"))
                            cand_2 = _normalize_name(row.get("p2"))
                            score = min(
                                fuzz.token_set_ratio(target_1, cand_1) + fuzz.token_set_ratio(target_2, cand_2),
                                fuzz.token_set_ratio(target_1, cand_2) + fuzz.token_set_ratio(target_2, cand_1),
                            )
                            if score > best_score:
                                best_score = score
                                best = row
                        if best and best_score >= 160:
                            odds_p1 = best["odds_p1"]
                            odds_p2 = best["odds_p2"]
                    if odds_p1 is None or odds_p2 is None:
                        odds_data = match.get("odds", {})
                        for t in odds_data.get("type", []) or []:
                            if t.get("value") not in {"Home/Away", "Match Winner", "Winner", "Moneyline"}:
                                continue
                            for book in t.get("bookmaker", []) or []:
                                for odd in book.get("odd", []) or []:
                                    name = odd.get("name")
                                    val = odd.get("value")
                                    try:
                                        val = float(val)
                                    except (TypeError, ValueError):
                                        continue
                                    if name == "Home" and (odds_p1 is None or val > odds_p1):
                                        odds_p1 = val
                                    elif name == "Away" and (odds_p2 is None or val > odds_p2):
                                        odds_p2 = val
                    
                    match_id = match.get("id") or match.get("match_id") or f"{p1}_{p2}_{date_str}"
                    matches.append({
                        "id": f"statpal_{match_id}",
                        "source": "statpal",
                        "player1": p1,
                        "player2": p2,
                        "commence_time": commence,
                        "tournament": tourney_name,
                        "surface": surface,
                        "odds_p1": odds_p1,
                        "odds_p2": odds_p2,
                        "raw": match,
                    })
                    
        except requests.HTTPError as e:
            print(f"⚠️  StatPal {day_token}: {e}")
        except Exception as e:
            print(f"⚠️  StatPal {day_token}: {e}")

    print(f"✅ StatPal: {len(matches)} matches.")
    return matches


# === MAIN ===
def main():
    ensure_dirs()
    parser = argparse.ArgumentParser(description="Ingest upcoming matches from APIs")
    parser.add_argument("--db", default=DB_PATH, help="Path to tennis.db")
    parser.add_argument("--source", choices=["odds", "statpal", "all"], default="all", 
                        help="Which API(s) to fetch from")
    args = parser.parse_args()

    print("=" * 50)
    print("🎾 TENNISLYTICS: UPCOMING MATCH INGESTION")
    print("=" * 50)

    all_matches = []

    if args.source in ("odds", "all"):
        all_matches.extend(fetch_odds_api())

    if args.source in ("statpal", "all"):
        all_matches.extend(fetch_statpal())

    if not all_matches:
        print("\n⚠️  No matches fetched. Check your API keys:")
        print("   export ODDS_API_KEY=your_key")
        print("   export STATPAL_API_KEY=your_key")
        return

    # Write to DB
    with sqlite3.connect(args.db) as conn:
        ensure_schema(conn)
        for match in all_matches:
            upsert_match(conn, match)
        conn.commit()

    # Summary
    print("\n" + "=" * 50)
    print(f"✅ TOTAL: {len(all_matches)} matches ingested")
    
    with_odds = sum(1 for m in all_matches if m.get("odds_p1") and m.get("odds_p2"))
    print(f"   With odds: {with_odds}")
    print(f"   Without odds: {len(all_matches) - with_odds}")
    print("=" * 50)


if __name__ == "__main__":
    main()
