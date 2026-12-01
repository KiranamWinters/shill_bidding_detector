"""Live (early-warning) model for the synthetic (made-up) data.

Same method as :mod:`src.training.train_live`, but the auctions are replayed
from their recorded bid logs instead of a reconstruction:

* the synthetic 4,003 / 999 auction-grouped split (``train_synthetic``);
* training snapshots at 25/50/75/100 % of every training auction;
* candidates tuned with auction-grouped CV, selected on CV PR-AUC;
* alert threshold optimised on out-of-fold, bid-by-bid replays;
* the 142 test auctions replayed bid by bid for the final numbers.

Saved separately from the real-data live model (``models/synthetic/``).
"""

from __future__ import annotations

import json
from datetime import datetime

import joblib
import pandas as pd
import sklearn

from config import settings
from src.data.synthetic import SYNTHETIC_BIDS_FILE
from src.evaluation import evaluate as ev
from src.realtime.bidlog import events_from_bid_log, snapshots_from_bid_log
from src.training.compare_models import get_candidates, select_best_model
from src.training.train_live import oof_stream_threshold, stream_evaluation
from src.training.train_synthetic import MODEL_DIR, TEST_FILE, TRAIN_FILE, split_train_test
from src.training.tune import tune_candidate
from src.utils.logging_config import get_logger

logger = get_logger("training.live_synthetic")

LIVE_MODEL_FILE = MODEL_DIR / "synthetic_live_model.joblib"
LIVE_RESULTS_FILE = MODEL_DIR / "synthetic_live_results.json"
REPORT_FILE = settings.REPORTS_DIR / "synthetic_live_report.md"


def load_split_and_bids(records: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if TRAIN_FILE.exists() and TEST_FILE.exists():
        train = pd.read_csv(TRAIN_FILE, dtype={settings.BIDDER_ID: str})
        test = pd.read_csv(TEST_FILE, dtype={settings.BIDDER_ID: str})
    else:
        train, test = split_train_test(records)
    bids = pd.read_csv(SYNTHETIC_BIDS_FILE, dtype={settings.BIDDER_ID: str})
    return train, test, bids


def run(records: pd.DataFrame) -> dict:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train, test, bids = load_split_and_bids(records)
    tr_auctions, te_auctions = train[settings.AUCTION_ID].unique(), test[settings.AUCTION_ID].unique()
    assert not set(tr_auctions) & set(te_auctions)
    events_fn = lambda ids, seed: events_from_bid_log(records, bids, ids)  # noqa: E731 - recorded bids, no randomness
    feats = list(settings.LIVE_FEATURES)

    train_snap = snapshots_from_bid_log(records, bids, tr_auctions)
    test_snap = snapshots_from_bid_log(records, bids, te_auctions)
    logger.info("Synthetic live snapshots: %d train rows, %d test rows", len(train_snap), len(test_snap))

    cands = {k: v for k, v in get_candidates().items() if k in settings.LIVE_CANDIDATES}
    y_tr = train_snap[settings.TARGET]
    tuned = {}
    for key, spec in cands.items():
        res = tune_candidate(spec, train_snap, feats)
        thr, _ = ev.optimise_threshold(y_tr, res["oof_proba"])
        res["threshold"] = 0.5 if spec.is_baseline else thr
        tuned[key] = res
    cv_table = pd.DataFrame([{"key": k, "model": cands[k].display_name, "is_baseline": cands[k].is_baseline,
                              "complexity": cands[k].complexity, "cv_pr_auc_mean": r["cv_pr_auc_mean"],
                              "cv_pr_auc_std": r["cv_pr_auc_std"]} for k, r in tuned.items()])
    best_key = select_best_model(cv_table)
    best = tuned[best_key]
    base = {"features": feats, "model_version": "oof", "background": None, "reference_stats": None}
    best["threshold"], n_oof = oof_stream_threshold(records, train_snap, best["pipeline"], base, events_fn=events_fn)

    now = datetime.now()
    yb = train_snap[settings.TARGET]
    bundle = {
        "pipeline": best["pipeline"], "model_key": best_key, "model_name": cands[best_key].display_name,
        "model_version": f"live-sim-{best_key}-{now:%Y%m%d-%H%M%S}", "features": feats,
        "threshold": best["threshold"], "best_params": best["best_params"], "trained_on": "synthetic (made-up) data",
        "trained_at": now.isoformat(timespec="seconds"), "sklearn_version": sklearn.__version__,
        "background": train_snap[feats].sample(min(200, len(train_snap)), random_state=settings.RANDOM_SEED),
        "reference_stats": {"median": train_snap[feats].median().to_dict(),
                            "median_normal": train_snap.loc[yb == 0, feats].median().to_dict(),
                            "median_shill": train_snap.loc[yb == 1, feats].median().to_dict()},
    }

    # Final evaluation: every test auction replayed bid by bid
    stream, _ = stream_evaluation(records, te_auctions, bundle, events_fn=events_fn)
    rule, _ = stream_evaluation(records, te_auctions, {**bundle, "pipeline": tuned["rule_so"]["pipeline"], "threshold": 0.5},
                                events_fn=events_fn)
    curve = []
    proba = best["pipeline"].predict_proba(test_snap)[:, 1]
    for p in settings.SNAPSHOT_PROGRESS:
        mask = test_snap["snapshot"] == p
        m = ev.compute_metrics(test_snap.loc[mask, settings.TARGET], proba[mask], best["threshold"])
        curve.append({"snapshot": p, "rows": int(mask.sum()), **{k: m[k] for k in ("precision", "recall", "f1", "pr_auc")}})
    bundle["stream_metrics"] = stream
    joblib.dump(bundle, LIVE_MODEL_FILE)

    results = {"generated_at": now.isoformat(timespec="seconds"), "model_version": bundle["model_version"],
               "selected_model": best_key, "selected_model_name": cands[best_key].display_name,
               "threshold": best["threshold"], "oof_replay_bidders": n_oof, "features": feats,
               "train_auctions": int(len(tr_auctions)), "test_auctions": int(len(te_auctions)),
               "train_snapshot_rows": len(train_snap), "cv": cv_table.round(4).to_dict(orient="records"),
               "stream": stream, "rule_stream": rule, "progress_curve": curve}
    LIVE_RESULTS_FILE.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    write_report(results)
    return results


def write_report(r: dict) -> None:
    s, rs = r["stream"], r["rule_stream"]
    curve = pd.DataFrame(r["progress_curve"])
    rows = "\n".join(f"| {int(c.snapshot * 100)}% | {c.precision:.4f} | {c.recall:.4f} | {c.f1:.4f} | {c.pr_auc:.4f} |"
                     for c in curve.itertuples())
    text = f"""# Synthetic Data: Live Model Report

*Generated by `train_synthetic_model.py` on {r['generated_at']}. All values measured.*

**Made-up (simulated) data** - auctions replayed from their recorded bid logs. Do not report these numbers
as real-data results. Model version `{r['model_version']}`, stored in `models/synthetic/`.

* Train: {r['train_auctions']} auctions ({r['train_snapshot_rows']} snapshot rows); test: {r['test_auctions']} auctions.
* Selected **{r['selected_model_name']}** by auction-grouped CV PR-AUC; alert threshold **{r['threshold']:.2f}**
  from out-of-fold bid-by-bid replays ({r['oof_replay_bidders']} bidders).

## Test auctions replayed bid by bid

| | Live model | Rule `Successive_Outbidding > 0` |
|---|---|---|
| Shill bidders flagged | {s['tp']}/{s['shill_records']} ({s['recall']:.1%}) | {rs['tp']}/{rs['shill_records']} ({rs['recall']:.1%}) |
| False alarms | {s['fp']} | {rs['fp']} |
| Alert precision | {s['precision']:.1%} | {rs['precision']:.1%} |
| Median auction progress at first alert | {s['median_detection_progress']:.1%} | {rs['median_detection_progress']:.1%} |

## Quality by auction progress (test snapshots)

| Progress | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
{rows}
"""
    REPORT_FILE.write_text(text, encoding="utf-8")
