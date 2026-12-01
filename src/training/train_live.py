"""Train and evaluate the live (early-warning) model.

Methodology mirrors the retrospective model:

* the **same** auction-grouped train/test split (``data/processed/train_test_split.csv``);
* training rows are live-feature snapshots of the training auctions at 25, 50,
  75 and 100 % of each auction, computed by the same :class:`AuctionState` the
  real-time detector uses;
* candidates are tuned with auction-grouped CV (snapshots of one auction never
  span folds), selected on CV PR-AUC, and the threshold is optimised on
  out-of-fold predictions;
* the test auctions are then evaluated twice: per snapshot (how good is the
  score at 25/50/75/100 %?) and as a full **event-by-event replay** through
  :class:`LiveDetector` (who gets flagged, how early, how many false alarms).
"""

from __future__ import annotations

import json
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone

from config import settings
from src.evaluation import evaluate as ev
from src.realtime.engine import LiveDetector
from src.realtime.simulator import (
    build_event_stream,
    profile_lookup_from,
    reconstruction_fidelity,
    snapshot_features,
)
from src.training.compare_models import get_candidates, select_best_model
from src.training.splitting import get_cv
from src.training.tune import tune_candidate
from src.utils.logging_config import get_logger

logger = get_logger("training.live")


def _split_auctions(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if not settings.SPLIT_FILE.exists():
        raise FileNotFoundError("Run the retrospective training first (creates the train/test split).")
    split = pd.read_csv(settings.SPLIT_FILE)
    test_ids = set(split.loc[split.partition == "test", settings.RECORD_ID])
    is_test = df[settings.RECORD_ID].isin(test_ids)
    return df.loc[~is_test, settings.AUCTION_ID].unique(), df.loc[is_test, settings.AUCTION_ID].unique()


def stream_evaluation(df: pd.DataFrame, auction_ids, bundle: dict, events_fn=None) -> tuple[dict, pd.DataFrame]:
    """Replay auctions event by event and score alerts against the labels.

    ``events_fn(auction_ids, seed)`` supplies the events; by default they are
    reconstructed from the UCI aggregates (:func:`build_event_stream`).
    """
    events_fn = events_fn or (lambda ids, seed: build_event_stream(df, ids, seed=seed))
    detector = LiveDetector(bundle, profile_lookup=profile_lookup_from(df), explain=False)
    for event in events_fn(auction_ids, settings.SIMULATION_SEED + 1):
        detector.handle(event)
    records = df[df[settings.AUCTION_ID].isin(auction_ids)][
        [settings.RECORD_ID, settings.AUCTION_ID, settings.BIDDER_ID, settings.TARGET]].copy()
    first_alert = {(a.auction_id, a.bidder_id): a.auction_progress for a in detector.alerts}
    records["alert_progress"] = [first_alert.get((int(a), str(b)), np.nan)
                                 for a, b in zip(records[settings.AUCTION_ID], records[settings.BIDDER_ID])]
    records["flagged"] = records["alert_progress"].notna().astype(int)
    y, flagged = records[settings.TARGET], records["flagged"]
    tp = int(((y == 1) & (flagged == 1)).sum())
    fp = int(((y == 0) & (flagged == 1)).sum())
    fn = int(((y == 1) & (flagged == 0)).sum())
    detected = records.loc[(y == 1) & (flagged == 1), "alert_progress"]
    n_shill = int((y == 1).sum())
    summary = {
        "records": int(len(records)), "shill_records": n_shill,
        "alerts": int(flagged.sum()), "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / n_shill if n_shill else 0.0,
        "median_detection_progress": float(detected.median()) if len(detected) else None,
        "detected_by": {f"{int(p * 100)}%": float((detected <= p).sum() / n_shill) for p in (0.25, 0.5, 0.75, 1.0)},
        **{k: v for k, v in detector.stats().items() if k.startswith("latency") or k in ("bids", "events")},
    }
    return summary, records


def oof_stream_threshold(df: pd.DataFrame, train_snap: pd.DataFrame, pipeline, bundle_base: dict,
                         events_fn=None) -> tuple[float, int]:
    """Choose the alert threshold on out-of-fold *event replays* of training auctions.

    A live alert fires if a bidder's probability reaches the threshold after
    any bid, so the relevant score is the bidder's maximum probability over the
    whole auction. For each auction-grouped fold, the model is refitted on the
    other folds and the held-out auctions are replayed bid by bid; the
    threshold is then optimised on these maximum scores (F2, precision floor).
    """
    events_fn = events_fn or (lambda ids, seed: build_event_stream(df, ids, seed=seed))
    cv, group_col = get_cv("auction")
    y = train_snap[settings.TARGET]
    lookup = profile_lookup_from(df)
    labels = df.set_index([settings.AUCTION_ID, settings.BIDDER_ID])[settings.TARGET]
    scores, truth = [], []
    for fold, (tr, va) in enumerate(cv.split(train_snap, y, train_snap[group_col])):
        fitted = clone(pipeline).fit(train_snap.iloc[tr], y.iloc[tr])
        detector = LiveDetector({**bundle_base, "pipeline": fitted, "threshold": 2.0},
                                profile_lookup=lookup, explain=False)
        auctions = train_snap.iloc[va][settings.AUCTION_ID].unique()
        for event in events_fn(auctions, settings.SIMULATION_SEED + 10 + fold):
            detector.handle(event)
        peak = pd.DataFrame(detector.history).groupby([settings.AUCTION_ID, settings.BIDDER_ID])[
            "fraud_probability"].max()
        scores.extend(peak.values)
        truth.extend(labels.loc[peak.index].values)
    threshold, _ = ev.optimise_threshold(np.array(truth), np.array(scores))
    return threshold, len(scores)


def _plot_progress(curve: pd.DataFrame, detection: pd.Series, n_shill: int) -> list[str]:
    paths = []
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for metric in ("precision", "recall", "pr_auc"):
        ax.plot(curve["snapshot"] * 100, curve[metric], marker="o", label=metric)
    ax.set_xlabel("Auction progress (%)")
    ax.set_ylabel("Score on test auctions")
    ax.set_ylim(0, 1.02)
    ax.set_title("Live model quality as the auction progresses")
    ax.legend()
    path = settings.FIGURES_DIR / "live_quality_by_progress.png"
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    paths.append(str(path.relative_to(settings.PROJECT_ROOT)))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    grid = np.linspace(0, 1, 101)
    ax.plot(grid * 100, [(detection <= g).sum() / n_shill for g in grid], color="#E45756")
    ax.set_xlabel("Auction progress (%)")
    ax.set_ylabel("Share of shill bidders already flagged")
    ax.set_ylim(0, 1.02)
    ax.set_title("How early are shill bidders flagged? (event replay, test auctions)")
    path = settings.FIGURES_DIR / "live_detection_timing.png"
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    paths.append(str(path.relative_to(settings.PROJECT_ROOT)))
    return paths


def run_live_training(df: pd.DataFrame) -> dict:
    """Train, select, evaluate and save the live model; write its report."""
    settings.ensure_directories()
    train_auctions, test_auctions = _split_auctions(df)
    feats = list(settings.LIVE_FEATURES)
    fidelity = reconstruction_fidelity(df, df[settings.AUCTION_ID].unique())
    logger.info("Bid reconstruction fidelity: %s", fidelity)

    train_snap = snapshot_features(df, train_auctions)
    test_snap = snapshot_features(df, test_auctions, seed=settings.SIMULATION_SEED + 1)
    logger.info("Live snapshots: %d train rows, %d test rows", len(train_snap), len(test_snap))

    cands = {k: v for k, v in get_candidates().items() if k in settings.LIVE_CANDIDATES}
    y_tr = train_snap[settings.TARGET]
    tuned = {}
    for key, spec in cands.items():
        res = tune_candidate(spec, train_snap, feats)
        thr, _ = ev.optimise_threshold(y_tr, res["oof_proba"])
        res["threshold"] = 0.5 if spec.is_baseline else thr
        tuned[key] = res
    cv_table = pd.DataFrame([{
        "key": k, "model": cands[k].display_name, "is_baseline": cands[k].is_baseline,
        "complexity": cands[k].complexity, "cv_pr_auc_mean": r["cv_pr_auc_mean"],
        "cv_pr_auc_std": r["cv_pr_auc_std"], "threshold": r["threshold"],
        "best_params": json.dumps(r["best_params"], default=str),
    } for k, r in tuned.items()])
    best_key = select_best_model(cv_table)
    best = tuned[best_key]
    snapshot_threshold = best["threshold"]
    base = {"features": feats, "model_version": "oof", "background": None, "reference_stats": None}
    best["threshold"], n_oof = oof_stream_threshold(df, train_snap, best["pipeline"], base)
    logger.info("Selected live model: %s (CV PR-AUC %.4f); alert threshold %.2f from %d OOF replays "
                "(snapshot threshold was %.2f)", best_key, best["cv_pr_auc_mean"], best["threshold"],
                n_oof, snapshot_threshold)

    # Snapshot evaluation on test auctions for every candidate
    y_te = test_snap[settings.TARGET]
    rows = []
    for key, res in tuned.items():
        proba = res["pipeline"].predict_proba(test_snap)[:, 1]
        m = ev.compute_metrics(y_te, proba, res["threshold"])
        rows.append({"key": key, "model": cands[key].display_name, **{k: m[k] for k in
                     ("threshold", "precision", "recall", "f1", "pr_auc", "roc_auc", "tp", "fp", "fn", "tn")}})
    comparison = cv_table.drop(columns=["threshold", "model"]).merge(pd.DataFrame(rows), on="key")
    comparison["selected"] = comparison["key"] == best_key
    comparison = comparison.sort_values(["is_baseline", "cv_pr_auc_mean"], ascending=[True, False])

    best_proba = best["pipeline"].predict_proba(test_snap)[:, 1]
    curve = []
    for p in settings.SNAPSHOT_PROGRESS:
        mask = test_snap["snapshot"] == p
        m = ev.compute_metrics(y_te[mask], best_proba[mask], best["threshold"])
        curve.append({"snapshot": p, "rows": int(mask.sum()), **{k: m[k] for k in
                      ("precision", "recall", "f1", "pr_auc", "tp", "fp", "fn")}})
    curve = pd.DataFrame(curve)

    now = datetime.now()
    background = train_snap[feats].sample(min(200, len(train_snap)), random_state=settings.RANDOM_SEED)
    yb = train_snap[settings.TARGET]
    bundle = {
        "pipeline": best["pipeline"], "model_key": best_key, "model_name": cands[best_key].display_name,
        "model_version": f"live-{best_key}-{now:%Y%m%d-%H%M%S}", "features": feats,
        "threshold": best["threshold"], "snapshot_threshold": snapshot_threshold,
        "best_params": best["best_params"],
        "trained_at": now.isoformat(timespec="seconds"), "sklearn_version": sklearn.__version__,
        "background": background,
        "reference_stats": {
            "median": train_snap[feats].median().to_dict(),
            "median_normal": train_snap.loc[yb == 0, feats].median().to_dict(),
            "median_shill": train_snap.loc[yb == 1, feats].median().to_dict(),
        },
    }

    stream_summary, stream_records = stream_evaluation(df, test_auctions, bundle)
    rule_bundle = {**bundle, "pipeline": tuned["rule_so"]["pipeline"], "threshold": 0.5}
    rule_stream, _ = stream_evaluation(df, test_auctions, rule_bundle)
    bundle["stream_metrics"] = stream_summary
    joblib.dump(bundle, settings.LIVE_MODEL_BUNDLE_FILE)

    detection = stream_records.loc[(stream_records[settings.TARGET] == 1) & (stream_records.flagged == 1),
                                   "alert_progress"]
    figures = _plot_progress(curve, detection, int(stream_summary["shill_records"]))
    results = {
        "generated_at": now.isoformat(timespec="seconds"),
        "model_version": bundle["model_version"], "selected_model": best_key,
        "selected_model_name": cands[best_key].display_name, "threshold": best["threshold"],
        "snapshot_threshold": snapshot_threshold, "oof_replay_bidders": n_oof,
        "features": feats, "fidelity": fidelity,
        "train_snapshot_rows": len(train_snap), "test_snapshot_rows": len(test_snap),
        "train_auctions": int(len(train_auctions)), "test_auctions": int(len(test_auctions)),
        "comparison": comparison.to_dict(orient="records"),
        "progress_curve": curve.to_dict(orient="records"),
        "stream": stream_summary, "rule_stream": rule_stream,
        "detection_progress": detection.round(4).tolist(),
        "figures": figures,
    }
    settings.LIVE_RESULTS_FILE.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    write_live_report(results)
    logger.info("Live model %s saved. Stream: %s", bundle["model_version"],
                {k: stream_summary[k] for k in ("precision", "recall", "median_detection_progress")})
    return results


def _table(df: pd.DataFrame) -> str:
    out = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, row in df.iterrows():
        out.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(out)


def write_live_report(r: dict) -> None:
    """Write ``reports/live_detection_report.md`` from measured results."""
    comp = pd.DataFrame(r["comparison"])[["model", "cv_pr_auc_mean", "cv_pr_auc_std", "threshold",
                                          "precision", "recall", "f1", "pr_auc", "fp", "fn"]]
    curve = pd.DataFrame(r["progress_curve"])
    s, rs, f = r["stream"], r["rule_stream"], r["fidelity"]
    by = ", ".join(f"{k}: {v:.1%}" for k, v in s["detected_by"].items())
    text = f"""# Live (Real-Time) Detection Report

*Generated by `src/training/train_live.py` on {r['generated_at']}. All values are measured.*
Live model version: `{r['model_version']}`.

## 1. Why a separate live model?

The retrospective model uses `Last_Bidding`, `Auction_Bids` and `Winning_Ratio`, which are only known
after an auction (or other auctions) has ended. The live model uses only information available while
bidding is in progress: `{', '.join(r['features'])}`.

## 2. Simulated bid stream

The UCI dataset has one aggregated row per bidder per auction, not individual bids. Bid sequences are
reconstructed so that they reproduce the published values (`src/realtime/simulator.py`). Recomputing
the features from the replayed bids at the end of each auction gives (all {f['records']} records):

| Check | Result |
|---|---|
| `Bidding_Ratio` reproduced exactly | {f['bidding_ratio_exact']:.1%} |
| `Successive_Outbidding` reproduced exactly | {f['successive_outbidding_exact']:.1%} |
| Mean absolute error of first-bid time (`Early_Bidding`) | {f['early_bidding_mae']:.4f} |
| Mean absolute error of last-bid time (`Last_Bidding`) | {f['last_bidding_mae']:.4f} |

**This is a simulation.** Mid-auction feature values come from the reconstruction, not from real bid
logs; a production system would consume an auction platform's live bid feed.

## 3. Training and selection

Same auction-grouped split as the retrospective model ({r['train_auctions']} training / {r['test_auctions']}
test auctions). Training rows are snapshots at {', '.join(f'{int(p * 100)}%' for p in settings.SNAPSHOT_PROGRESS)}
of every auction ({r['train_snapshot_rows']} rows); auction-grouped 5-fold CV, PR-AUC, F2 threshold with
precision >= {settings.MIN_PRECISION_FOR_THRESHOLD} on out-of-fold predictions.

Selected: **{r['selected_model_name']}**. A live alert fires when a bidder's probability reaches the
threshold after *any* bid, so the alert threshold (**{r['threshold']:.2f}**) is optimised on each bidder's
maximum probability in out-of-fold event replays of the training auctions ({r['oof_replay_bidders']}
bidders), not on single snapshots (snapshot-optimal threshold: {r['snapshot_threshold']:.2f}).

Test snapshots ({r['test_snapshot_rows']} rows), each model at its own snapshot-optimised threshold:

{_table(comp)}

## 4. Quality as the auction progresses (selected model, test snapshots)

{_table(curve)}

## 5. Event-by-event replay of the test auctions

Every bid of every test auction was streamed through `LiveDetector`; a bidder counts as flagged if an
alert was raised at any point during the auction.

| | Live model | Rule `Successive_Outbidding > 0` |
|---|---|---|
| Shill bidders flagged (recall) | {s['tp']}/{s['shill_records']} ({s['recall']:.1%}) | {rs['tp']}/{rs['shill_records']} ({rs['recall']:.1%}) |
| False alarms | {s['fp']} | {rs['fp']} |
| Precision of alerts | {s['precision']:.1%} | {rs['precision']:.1%} |
| Median auction progress at first alert (shill) | {s['median_detection_progress']:.1%} | {rs['median_detection_progress']:.1%} |

Share of all shill bidders already flagged by: {by}.

Scoring latency per bid: mean {s['latency_ms_mean']:.1f} ms, 95th percentile {s['latency_ms_p95']:.1f} ms
({s['bids']} bids).

## 6. Figures

""" + "\n".join(f"![{p}](../{p.replace(chr(92), '/')})" for p in r["figures"]) + "\n"
    settings.LIVE_REPORT_MD.write_text(text, encoding="utf-8")
