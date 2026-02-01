TennislyticsV2
==============

Lean tennis analytics pipeline focused on ROI-first modeling and betting signals.

Quick Start
-----------
1) Create venv and install deps
   - `python -m venv .venv`
   - `. .venv/bin/activate`
   - `pip install -r requirements.txt`

2) Add data
   - Place CSVs in `data/raw/`
     - `atp_matches*.csv`
     - `men_lta*.csv`

3) Run pipeline
   - `python main.py setup`
   - `python main.py update`
   - `python main.py predict`

Structure
---------
`src/tennislytics/` contains all core modules:
- `genesis.py`   : ingest raw CSVs into `tennis.db`
- `features.py`  : build feature store
- `trainer.py`   : train calibrated models
- `optimizer.py` : walk-forward ROI optimization
- `oracle.py`    : prediction + signals
- `ingest_upcoming.py` : upcoming matches from APIs

Key Files
---------
- `models/`   : trained models + meta
- `outputs/`  : strategy + backtest outputs
- `data/raw/` : raw CSV inputs

Environment
-----------
See `.env.example` for API keys.
