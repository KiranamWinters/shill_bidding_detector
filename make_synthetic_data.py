"""Generate the synthetic (made-up) shill-bidding dataset.

Usage:
    python make_synthetic_data.py                    # about 5,000 rows, seed 2024
    python make_synthetic_data.py --rows 10000 --seed 7
"""

from __future__ import annotations

import argparse
import sys

from src.data.synthetic import SYNTHETIC_FILE, write_dataset
from src.utils.logging_config import get_logger

logger = get_logger("synthetic")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=5000, help="approximate number of records")
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args(argv)
    summary = write_dataset(n_rows=args.rows, seed=args.seed)
    logger.info("Wrote %s: %s", SYNTHETIC_FILE, summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
