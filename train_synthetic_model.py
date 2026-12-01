"""Train on the synthetic (made-up) data: ~4,000 train / ~1,000 test rows.

Trains and evaluates
  1. the after-auction models (src/training/train_synthetic.py), and
  2. the live early-warning model, replaying the recorded bid logs
     (src/training/train_live_synthetic.py; about 10-15 minutes).

Usage:
    python make_synthetic_data.py                  # once
    python train_synthetic_model.py                # both models
    python train_synthetic_model.py --skip-live    # after-auction models only (~2 minutes)
"""

from __future__ import annotations

import argparse
import sys

from src.training.synthetic_experiment import load_synthetic
from src.training.train_synthetic import run
from src.utils.logging_config import get_logger

logger = get_logger("train_synthetic")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-live", action="store_true", help="skip the live early-warning model")
    args = parser.parse_args(argv)
    records = load_synthetic()
    r = run(records)
    sel = next(c for c in r["comparison"] if c["selected"])
    logger.info("Synthetic: %d train / %d test rows. Selected %s | test precision %.4f recall %.4f F1 %.4f PR-AUC %.4f",
                r["train_rows"], r["test_rows"], r["selected_model_name"], sel["precision"], sel["recall"],
                sel["f1"], sel["pr_auc"])
    if not args.skip_live:
        from src.training.train_live_synthetic import run as run_live

        live = run_live(records)
        s = live["stream"]
        logger.info("Synthetic live model %s | test replay: caught %d/%d, %d false alarms, median first alert at %.0f%%",
                    live["selected_model_name"], s["tp"], s["shill_records"], s["fp"],
                    100 * (s["median_detection_progress"] or 0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
