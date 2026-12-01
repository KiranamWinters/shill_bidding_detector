"""Measure what the synthetic (made-up) data adds (see src/training/synthetic_experiment.py).

Usage:
    python make_synthetic_data.py          # once, creates data/synthetic/
    python run_synthetic_experiment.py     # about 5 minutes
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from config import settings
from src.training.robustness import REPEATS
from src.training.synthetic_experiment import load_synthetic, run
from src.utils.logging_config import get_logger

logger = get_logger("synthetic_experiment")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args(argv)
    uci = pd.read_csv(settings.CLEAN_DATA_FILE, dtype={settings.BIDDER_ID: str})
    out = run(uci, load_synthetic(), repeats=args.repeats)
    logger.info("Within synthetic: %s", {k: out["within_synthetic"][k] for k in ("pr_auc", "precision", "recall")})
    logger.info("Decision: %s", out["decision"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
