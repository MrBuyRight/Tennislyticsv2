#!/usr/bin/env python3
"""
TENNISLYTICS: MAIN CONDUCTOR
============================
One script. Four modes. Total simplicity.

Usage:
    python main.py setup     # First time: ingest CSVs + build features + train
    python main.py update    # Daily: fetch APIs + rebuild features + retrain
    python main.py predict   # Interactive match prediction
    python main.py signals   # Generate today's betting signals
"""

import argparse
import os
import subprocess
import sys
import time


def _with_pythonpath(env: dict) -> dict:
    root = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(root, "src")
    env = env.copy()
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def run(module: str, desc: str, args: list[str] | None = None) -> bool:
    """Run a script and return True if successful."""
    print(f"\n{'='*50}")
    print(f"▶ {desc}")
    print(f"{'='*50}")
    
    cmd = [sys.executable, "-m", module]
    if args:
        cmd.extend(args)
    
    start = time.time()
    env = _with_pythonpath(os.environ)
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    elapsed = time.time() - start
    
    if result.returncode != 0:
        print(f"❌ FAILED ({elapsed:.1f}s)")
        print(result.stdout)
        print(result.stderr)
        return False
    
    # Show last few lines of output
    lines = result.stdout.strip().split('\n')
    for line in lines[-5:]:
        print(f"   {line}")
    print(f"✅ Done ({elapsed:.1f}s)")
    return True


def mode_setup() -> None:
    """First-time setup: ingest historical data and train models."""
    print("\n🎾 TENNISLYTICS: INITIAL SETUP")
    print("="*50)
    
    if not run("tennislytics.genesis", "Ingesting historical CSV data"):
        sys.exit(1)
    if not run("tennislytics.features", "Building feature store"):
        sys.exit(1)
    if not run("tennislytics.trainer", "Training models"):
        sys.exit(1)
    if not run("tennislytics.optimizer", "Backtesting strategies"):
        sys.exit(1)
    
    print("\n" + "="*50)
    print("✅ SETUP COMPLETE!")
    print("   Run 'python main.py predict' to make predictions")
    print("="*50)


def mode_update() -> None:
    """Daily update: fetch new data and retrain."""
    print("\n🎾 TENNISLYTICS: DAILY UPDATE")
    print("="*50)
    
    # Fetch from APIs (optional - won't fail if no keys)
    run("tennislytics.ingest_upcoming", "Fetching upcoming matches from APIs")
    
    # Update features incrementally
    if not run("tennislytics.features", "Updating features", ["--incremental"]):
        sys.exit(1)
    
    # Retrain models
    if not run("tennislytics.trainer", "Retraining models"):
        sys.exit(1)
    
    print("\n" + "="*50)
    print("✅ UPDATE COMPLETE!")
    print("="*50)


def mode_predict() -> None:
    """Interactive prediction mode."""
    env = _with_pythonpath(os.environ)
    os.execve(sys.executable, [sys.executable, "-m", "tennislytics.oracle"], env)


def mode_signals() -> None:
    """Generate betting signals for upcoming matches."""
    print("\n🎾 TENNISLYTICS: GENERATING SIGNALS")
    print("="*50)
    
    # First fetch fresh odds
    run("tennislytics.ingest_upcoming", "Fetching latest odds")
    
    # Run oracle in signal mode
    env = _with_pythonpath(os.environ)
    os.execve(sys.executable, [sys.executable, "-m", "tennislytics.oracle", "--signals"], env)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tennislytics - Tennis Betting Intelligence",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  setup     First-time setup (ingest CSVs → features → train)
  update    Daily update (fetch APIs → features → retrain)  
  predict   Interactive match prediction
  signals   Generate today's betting signals

Examples:
  python main.py setup              # Initial setup
  python main.py predict            # Make predictions
  python main.py update             # Daily refresh
        """
    )
    parser.add_argument(
        "mode",
        nargs="?",
        choices=["setup", "update", "predict", "signals"],
        help="Execution mode"
    )
    args = parser.parse_args()

    if args.mode is None:
        # Interactive menu
        print("\n🎾 TENNISLYTICS COMMAND CENTER")
        print("="*40)
        print("1. Setup   (First-time initialization)")
        print("2. Update  (Daily refresh)")
        print("3. Predict (Interactive predictions)")
        print("4. Signals (Today's betting signals)")
        print("5. Exit")
        print("="*40)
        
        choice = input("Select [1-5]: ").strip()
        mode_map = {"1": "setup", "2": "update", "3": "predict", "4": "signals", "5": None}
        args.mode = mode_map.get(choice)
        
        if args.mode is None:
            print("Goodbye!")
            return

    if args.mode == "setup":
        mode_setup()
    elif args.mode == "update":
        mode_update()
    elif args.mode == "predict":
        mode_predict()
    elif args.mode == "signals":
        mode_signals()


if __name__ == "__main__":
    main()
