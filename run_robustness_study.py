"""Run the new-bidder robustness study (see src/training/robustness.py).

Usage:
    python run_robustness_study.py             # 10 splits per test type
    python run_robustness_study.py --repeats 3 # quicker check
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from config import settings
from src.training.robustness import REPEATS, run_study
from src.utils.logging_config import get_logger

logger = get_logger("robustness")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args(argv)
    if not settings.CLEAN_DATA_FILE.exists():
        logger.error("Run `python run_pipeline.py` first.")
        return 1
    df = pd.read_csv(settings.CLEAN_DATA_FILE, dtype={settings.BIDDER_ID: str})
    results = run_study(df, repeats=args.repeats)
    logger.info("Verdict: %s", results["decision"]["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
