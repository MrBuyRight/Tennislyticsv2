"""
TENNISLYTICS: FEATURES V3 (THE SPECIALIST)
- Surface-Specific Elo Ratings
- Opponent-Adjusted Dominance metrics
- Log-Linear Rank Differentials
"""

import argparse
import sqlite3
from datetime import datetime, timezone

import pandas as pd
import numpy as np
import math

from tennislytics.config import DB_PATH, ensure_dirs

DB_NAME = str(DB_PATH)
FEATURE_VERSION = "v4"
K_FACTOR = 20
MIN_HISTORY = 5
ROLLING_WINDOW = 50
SHORT_WINDOW = 10

def get_log_rank(rank):
    """Converts linear rank to log-scale (handling NaNs)."""
    if pd.isna(rank) or rank <= 0:
        return math.log2(500) # Assumed low rank
    return math.log2(rank)

def calculate_weight(opponent_elo):
    """Calculates importance of a match based on opponent quality."""
    weight = 1 + (opponent_elo - 1500) / 500
    return max(0.5, weight)

def build_features(incremental: bool = False):
    ensure_dirs()
    print("🧠 INITIALIZING BRAIN V3 (The Specialist)...")
    conn = sqlite3.connect(DB_NAME)
    
    # 1. Load Data
    print("⏳ Loading Match History...")
    query = """
    SELECT 
        m.match_id, m.date, m.surface,
        m.winner_id, m.loser_id,
        m.winner_rank, m.loser_rank,
        m.minutes,
        m.w_ace, m.w_df, m.w_svpt, m.w_1stIn, m.w_1stWon, m.w_2ndWon, m.w_bpSaved, m.w_bpFaced,
        m.l_ace, m.l_df, m.l_svpt, m.l_1stIn, m.l_1stWon, m.l_2ndWon, m.l_bpSaved, m.l_bpFaced
    FROM matches m
    ORDER BY m.date ASC
    """
    df = pd.read_sql(query, conn)
    df["match_date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d", errors="coerce")
    
    # 2. Initialize State
    player_stats = {}
    features = []
    last_match_date = {}
    
    print(f"⚙️  Processing {len(df)} matches with Surface Logic...")

    for _, row in df.iterrows():
        mid = row['match_id']
        surf = row['surface']
        if surf not in ['Hard', 'Clay', 'Grass']: 
            surf = 'Hard'
            
        w_id = row['winner_id']
        l_id = row['loser_id']
        
        # Initialize Players
        for pid in [w_id, l_id]:
            if pid not in player_stats:
                player_stats[pid] = {
                    'Global': 1500, 
                    'Hard': 1500, 'Clay': 1500, 'Grass': 1500, 
                    'history': []
                }
        
        # --- PRE-MATCH SNAPSHOT ---
        w_curr = player_stats[w_id]
        l_curr = player_stats[l_id]
        
        w_elo_surf = w_curr.get(surf, 1500)
        l_elo_surf = l_curr.get(surf, 1500)
        w_elo_global = w_curr['Global']
        l_elo_global = l_curr['Global']
        
        w_log_rank = get_log_rank(row['winner_rank'])
        l_log_rank = get_log_rank(row['loser_rank'])
        
        # Weighted Rolling Stats
        def get_weighted_stats(pid, window):
            hist = player_stats[pid]['history']
            if len(hist) < MIN_HISTORY:
                return None
            recent = hist[-window:]
            metric_keys = [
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
            
            totals = {key: 0 for key in metric_keys}
            total_weight = 0
            
            for m in recent:
                wt = m['weight']
                for key in metric_keys:
                    totals[key] += m[key] * wt
                total_weight += wt
            
            if total_weight == 0:
                return None
            return {key: totals[key] / total_weight for key in metric_keys}

        w_roll = get_weighted_stats(w_id, ROLLING_WINDOW)
        l_roll = get_weighted_stats(l_id, ROLLING_WINDOW)
        w_roll_short = get_weighted_stats(w_id, SHORT_WINDOW)
        l_roll_short = get_weighted_stats(l_id, SHORT_WINDOW)

        def get_fatigue_minutes(pid, match_date, days):
            if match_date is None or pd.isna(match_date):
                return None
            total = 0
            for m in player_stats[pid]["history"]:
                m_date = m.get("match_date")
                if m_date is None or pd.isna(m_date):
                    continue
                delta_days = (match_date - m_date).days
                if 0 < delta_days <= days:
                    total += m.get("minutes", 0) or 0
            return total
        
        match_date = row["match_date"]
        w_last = last_match_date.get(w_id)
        l_last = last_match_date.get(l_id)
        w_days = (match_date - w_last).days if pd.notna(match_date) and w_last is not None else None
        l_days = (match_date - l_last).days if pd.notna(match_date) and l_last is not None else None
        fatigue_diff = w_days - l_days if w_days is not None and l_days is not None else None
        w_minutes_7d = get_fatigue_minutes(w_id, match_date, 7)
        l_minutes_7d = get_fatigue_minutes(l_id, match_date, 7)
        w_minutes_30d = get_fatigue_minutes(w_id, match_date, 30)
        l_minutes_30d = get_fatigue_minutes(l_id, match_date, 30)
        fatigue_minutes_7d_diff = (
            w_minutes_7d - l_minutes_7d
            if w_minutes_7d is not None and l_minutes_7d is not None
            else None
        )
        fatigue_minutes_30d_diff = (
            w_minutes_30d - l_minutes_30d
            if w_minutes_30d is not None and l_minutes_30d is not None
            else None
        )

        # --- FEATURE ROWS ---
        if w_roll and l_roll and w_roll_short and l_roll_short:
            elo_diff_surf = w_elo_surf - l_elo_surf
            elo_diff_global = w_elo_global - l_elo_global
            log_rank_diff = l_log_rank - w_log_rank # Low rank is good, so Higher - Lower = Positive for Favorite
            
            dom_diff = w_roll['dominance'] - l_roll['dominance']
            clutch_diff = w_roll['clutch'] - l_roll['clutch']
            serve_diff = w_roll['serve_pct'] - l_roll['serve_pct']
            return_win_diff = w_roll["return_win_pct"] - l_roll["return_win_pct"]
            ace_rate_diff = w_roll["ace_rate"] - l_roll["ace_rate"]
            df_rate_diff = w_roll["df_rate"] - l_roll["df_rate"]
            first_in_diff = w_roll["first_in_pct"] - l_roll["first_in_pct"]
            first_win_diff = w_roll["first_win_pct"] - l_roll["first_win_pct"]
            second_win_diff = w_roll["second_win_pct"] - l_roll["second_win_pct"]
            first_serve_eff_diff = w_roll["first_serve_eff"] - l_roll["first_serve_eff"]
            bp_saved_diff = w_roll["bp_saved_pct"] - l_roll["bp_saved_pct"]
            bp_conv_diff = w_roll["bp_conv_pct"] - l_roll["bp_conv_pct"]

            serve_advantage_diff = (w_roll["serve_pct"] - l_roll["return_win_pct"]) - (
                l_roll["serve_pct"] - w_roll["return_win_pct"]
            )
            return_advantage_diff = (w_roll["return_win_pct"] - l_roll["serve_pct"]) - (
                l_roll["return_win_pct"] - w_roll["serve_pct"]
            )
            w_pressure = (w_roll["bp_saved_pct"] + w_roll["bp_conv_pct"]) / 2
            l_pressure = (l_roll["bp_saved_pct"] + l_roll["bp_conv_pct"]) / 2
            pressure_diff = w_pressure - l_pressure

            dominance_momentum_diff = (
                (w_roll_short["dominance"] - w_roll["dominance"])
                - (l_roll_short["dominance"] - l_roll["dominance"])
            )
            serve_momentum_diff = (
                (w_roll_short["serve_pct"] - w_roll["serve_pct"])
                - (l_roll_short["serve_pct"] - l_roll["serve_pct"])
            )
            return_momentum_diff = (
                (w_roll_short["return_win_pct"] - w_roll["return_win_pct"])
                - (l_roll_short["return_win_pct"] - l_roll["return_win_pct"])
            )
            clutch_momentum_diff = (
                (w_roll_short["clutch"] - w_roll["clutch"])
                - (l_roll_short["clutch"] - l_roll["clutch"])
            )
            
            # Winner
            features.append({
                'match_id': mid, 'player_id': w_id, 'opponent_id': l_id, 'is_winner': 1,
                'surface': surf,
                'elo_diff_surf': elo_diff_surf,
                'elo_diff_global': elo_diff_global,
                'log_rank_diff': log_rank_diff,
                'dominance_diff': dom_diff,
                'clutch_diff': clutch_diff,
                'serve_form_diff': serve_diff,
                'return_win_pct_diff': return_win_diff,
                'ace_rate_diff': ace_rate_diff,
                'df_rate_diff': df_rate_diff,
                'first_in_pct_diff': first_in_diff,
                'first_win_pct_diff': first_win_diff,
                'second_win_pct_diff': second_win_diff,
                'first_serve_eff_diff': first_serve_eff_diff,
                'bp_saved_pct_diff': bp_saved_diff,
                'bp_conv_pct_diff': bp_conv_diff,
                'fatigue_diff': fatigue_diff,
                'fatigue_minutes_7d_diff': fatigue_minutes_7d_diff,
                'fatigue_minutes_30d_diff': fatigue_minutes_30d_diff,
                'serve_advantage_diff': serve_advantage_diff,
                'return_advantage_diff': return_advantage_diff,
                'pressure_diff': pressure_diff,
                'dominance_momentum_diff': dominance_momentum_diff,
                'serve_momentum_diff': serve_momentum_diff,
                'return_momentum_diff': return_momentum_diff,
                'clutch_momentum_diff': clutch_momentum_diff
            })
            
            # Loser
            features.append({
                'match_id': mid, 'player_id': l_id, 'opponent_id': w_id, 'is_winner': 0,
                'surface': surf,
                'elo_diff_surf': -elo_diff_surf,
                'elo_diff_global': -elo_diff_global,
                'log_rank_diff': -log_rank_diff,
                'dominance_diff': -dom_diff,
                'clutch_diff': -clutch_diff,
                'serve_form_diff': -serve_diff,
                'return_win_pct_diff': -return_win_diff,
                'ace_rate_diff': -ace_rate_diff,
                'df_rate_diff': -df_rate_diff,
                'first_in_pct_diff': -first_in_diff,
                'first_win_pct_diff': -first_win_diff,
                'second_win_pct_diff': -second_win_diff,
                'first_serve_eff_diff': -first_serve_eff_diff,
                'bp_saved_pct_diff': -bp_saved_diff,
                'bp_conv_pct_diff': -bp_conv_diff,
                'fatigue_diff': -fatigue_diff if fatigue_diff is not None else None,
                'fatigue_minutes_7d_diff': (
                    -fatigue_minutes_7d_diff
                    if fatigue_minutes_7d_diff is not None
                    else None
                ),
                'fatigue_minutes_30d_diff': (
                    -fatigue_minutes_30d_diff
                    if fatigue_minutes_30d_diff is not None
                    else None
                ),
                'serve_advantage_diff': -serve_advantage_diff,
                'return_advantage_diff': -return_advantage_diff,
                'pressure_diff': -pressure_diff,
                'dominance_momentum_diff': -dominance_momentum_diff,
                'serve_momentum_diff': -serve_momentum_diff,
                'return_momentum_diff': -return_momentum_diff,
                'clutch_momentum_diff': -clutch_momentum_diff
            })

        # --- UPDATE STATE ---
        def update_elo(w_r, l_r):
            exp = 1 / (1 + 10 ** ((l_r - w_r) / 400))
            return K_FACTOR * (1 - exp), K_FACTOR * (0 - (1 - exp))
        
        w_change, l_change = update_elo(w_elo_global, l_elo_global)
        player_stats[w_id]['Global'] += w_change
        player_stats[l_id]['Global'] += l_change
        
        w_surf_change, l_surf_change = update_elo(w_elo_surf, l_elo_surf)
        player_stats[w_id][surf] += w_surf_change
        player_stats[l_id][surf] += l_surf_change
        
        # Match Stats (Heuristic for speed)
        def calc_match_stats(p_row, opp_row, is_winner):
            sv_pt = (p_row['w_svpt'] if is_winner else p_row['l_svpt']) or 0
            if sv_pt == 0:
                return None
            first_in = (p_row['w_1stIn'] or 0) if is_winner else (p_row['l_1stIn'] or 0)
            first_won = (p_row['w_1stWon'] or 0) if is_winner else (p_row['l_1stWon'] or 0)
            second_won = (p_row['w_2ndWon'] or 0) if is_winner else (p_row['l_2ndWon'] or 0)
            second_pts = max(sv_pt - first_in, 0)

            serve_win_pct = (first_won + second_won) / sv_pt if sv_pt else 0
            first_in_pct = first_in / sv_pt if sv_pt else 0
            first_win_pct = first_won / first_in if first_in else 0
            second_win_pct = second_won / second_pts if second_pts else 0
            first_serve_eff = first_in_pct * first_win_pct

            ace = (p_row['w_ace'] if is_winner else p_row['l_ace']) or 0
            df = (p_row['w_df'] if is_winner else p_row['l_df']) or 0
            ace_rate = ace / sv_pt if sv_pt else 0
            df_rate = df / sv_pt if sv_pt else 0

            ret_pt = (opp_row['l_svpt'] if is_winner else opp_row['w_svpt']) or 0
            if ret_pt == 0:
                return None
            o1 = (opp_row['l_1stWon'] or 0) if is_winner else (opp_row['w_1stWon'] or 0)
            o2 = (opp_row['l_2ndWon'] or 0) if is_winner else (opp_row['w_2ndWon'] or 0)
            ret_won = ret_pt - (o1 + o2)
            return_win_pct = ret_won / ret_pt if ret_pt else 0

            sv_loss_pct = 1 - serve_win_pct
            if sv_loss_pct < 0.01:
                sv_loss_pct = 0.01
            dominance = return_win_pct / sv_loss_pct

            bp_faced = (p_row['w_bpFaced'] if is_winner else p_row['l_bpFaced']) or 0
            bp_saved = (p_row['w_bpSaved'] if is_winner else p_row['l_bpSaved']) or 0
            bp_saved_pct = (bp_saved / bp_faced) if bp_faced > 0 else 0.5
            bp_chances = (opp_row['l_bpFaced'] if is_winner else opp_row['w_bpFaced']) or 0
            bp_converted = bp_chances - ((opp_row['l_bpSaved'] if is_winner else opp_row['w_bpSaved']) or 0)
            bp_conv_pct = (bp_converted / bp_chances) if bp_chances > 0 else 0.5
            clutch = bp_saved_pct * bp_conv_pct

            return {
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
            }

        w_stats = calc_match_stats(row, row, True)
        l_stats = calc_match_stats(row, row, False)
        
        # Add to history with Opponent Weight
        if w_stats is not None:
            w_wt = calculate_weight(l_elo_global)
            w_stats["weight"] = w_wt
            w_stats["minutes"] = row["minutes"] or 0
            w_stats["match_date"] = match_date
            player_stats[w_id]['history'].append(w_stats)
        
        if l_stats is not None:
            l_wt = calculate_weight(w_elo_global)
            l_stats["weight"] = l_wt
            l_stats["minutes"] = row["minutes"] or 0
            l_stats["match_date"] = match_date
            player_stats[l_id]['history'].append(l_stats)

        if pd.notna(match_date):
            last_match_date[w_id] = match_date
            last_match_date[l_id] = match_date

    # 3. Save
    print("💾 Saving Features...")
    df_feat = pd.DataFrame(features)
    if incremental:
        existing = pd.read_sql("SELECT match_id, player_id FROM features", conn)
        if not existing.empty:
            existing_set = set(zip(existing["match_id"], existing["player_id"]))
            df_feat = df_feat[
                ~df_feat.apply(
                    lambda r: (r["match_id"], r["player_id"]) in existing_set, axis=1
                )
            ]
        if not df_feat.empty:
            df_feat.to_sql("features", conn, if_exists="append", index=False)
    else:
        df_feat.to_sql("features", conn, if_exists="replace", index=False)

    conn.execute("CREATE INDEX IF NOT EXISTS idx_features_pid ON features(player_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_features_surf ON features(surface)")
    conn.close()
    print("✅ Features Updated.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--incremental", action="store_true", help="Append only new features")
    args = parser.parse_args()
    build_features(incremental=args.incremental)
