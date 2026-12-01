"""Train and evaluate models on the synthetic (made-up) data: ~4,000 train / ~1,000 test.

The split is grouped by auction (no auction on both sides) and stratified by
class, using the project's fixed seed, so the test part is about 1,000 rows.
The same methodology as the real data is used: every candidate is tuned with
auction-grouped 5-fold CV on the training rows only, thresholded on its
out-of-fold predictions, and the model is selected from CV results before the
test rows are scored.

Everything is written to separate places, never over the real-data artefacts:
``data/synthetic/synthetic_{train,test}.csv``, ``models/synthetic/``,
``reports/synthetic_model_*`` and ``reports/figures/synthetic_*``.
"""

from __future__ import annotations

import json
from datetime import datetime

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config import settings
from src.data.synthetic import SYNTHETIC_DIR
from src.evaluation import evaluate as ev
from src.training.compare_models import get_candidates, select_best_model
from src.training.tune import tune_candidate
from src.utils.logging_config import get_logger

logger = get_logger("training.synthetic")

TRAIN_FILE = SYNTHETIC_DIR / "synthetic_train.csv"
TEST_FILE = SYNTHETIC_DIR / "synthetic_test.csv"
MODEL_DIR = settings.MODELS_DIR / "synthetic"
MODEL_FILE = MODEL_DIR / "synthetic_best_model.joblib"
RESULTS_FILE = MODEL_DIR / "synthetic_results.json"
COMPARISON_CSV = settings.REPORTS_DIR / "synthetic_model_comparison.csv"
REPORT_FILE = settings.REPORTS_DIR / "synthetic_model_report.md"


def split_train_test(df: pd.DataFrame, seed: int = settings.RANDOM_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Auction-grouped, class-stratified 80/20 split (about 4,000 / 1,000 rows)."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr, te = next(sgkf.split(df, df[settings.TARGET], df[settings.AUCTION_ID]))
    return df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)


def run(df: pd.DataFrame) -> dict:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train, test = split_train_test(df)
    train.to_csv(TRAIN_FILE, index=False)
    test.to_csv(TEST_FILE, index=False)
    shared = set(train[settings.AUCTION_ID]) & set(test[settings.AUCTION_ID])
    assert not shared, "auction leakage between synthetic train and test"
    logger.info("Synthetic split: %d train / %d test rows", len(train), len(test))

    cands = get_candidates()
    feats = list(settings.BEHAVIOURAL_FEATURES)
    y_tr, y_te = train[settings.TARGET], test[settings.TARGET]
    tuned, rows, curves, cms, reports = {}, [], {}, {}, {}
    for key, spec in cands.items():
        res = tune_candidate(spec, train, feats)
        thr, _ = ev.optimise_threshold(y_tr, res["oof_proba"])
        res["threshold"] = 0.5 if spec.is_baseline else thr
        tuned[key] = res
    cv_table = pd.DataFrame([{
        "key": k, "model": cands[k].display_name, "is_baseline": cands[k].is_baseline,
        "complexity": cands[k].complexity, "cv_pr_auc_mean": r["cv_pr_auc_mean"],
        "cv_pr_auc_std": r["cv_pr_auc_std"], "best_params": json.dumps(r["best_params"], default=str),
    } for k, r in tuned.items()])
    best_key = select_best_model(cv_table)  # chosen before the test rows are scored

    for key, res in tuned.items():
        proba = res["pipeline"].predict_proba(test)[:, 1]
        m = ev.compute_metrics(y_te, proba, res["threshold"])
        name = cands[key].display_name
        curves[name], cms[name] = ev.curve_data(y_te, proba), m
        reports[name] = ev.text_classification_report(y_te, proba, res["threshold"])
        rows.append({"key": key, **{k: m[k] for k in ("threshold", "accuracy", "precision", "recall", "f1",
                                                     "roc_auc", "pr_auc", "tp", "fp", "fn", "tn")}})
    comparison = cv_table.merge(pd.DataFrame(rows), on="key")
    comparison["selected"] = comparison["key"] == best_key
    comparison = comparison.sort_values(["is_baseline", "cv_pr_auc_mean"], ascending=[True, False])
    comparison.to_csv(COMPARISON_CSV, index=False)

    figures = [ev.plot_confusion_matrices(cms, name="synthetic_confusion_matrices.png"),
               *ev.plot_roc_pr(curves, prefix="synthetic"),
               ev.plot_model_comparison(comparison, name="synthetic_model_comparison.png")]
    best = tuned[best_key]
    joblib.dump({"pipeline": best["pipeline"], "model_key": best_key, "model_name": cands[best_key].display_name,
                 "threshold": best["threshold"], "features": feats, "trained_on": "synthetic (made-up) data",
                 "trained_at": datetime.now().isoformat(timespec="seconds")}, MODEL_FILE)
    results = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "train_rows": len(train), "test_rows": len(test),
        "train_shill": int(y_tr.sum()), "test_shill": int(y_te.sum()),
        "train_auctions": int(train[settings.AUCTION_ID].nunique()), "test_auctions": int(test[settings.AUCTION_ID].nunique()),
        "selected_model": best_key, "selected_model_name": cands[best_key].display_name,
        "comparison": comparison.to_dict(orient="records"), "classification_reports": reports,
        "figures": [p.replace("\\", "/") for p in figures],
    }
    RESULTS_FILE.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    write_report(results, comparison)
    return results


def write_report(r: dict, comp: pd.DataFrame) -> None:
    cols = ["model", "cv_pr_auc_mean", "threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "tp", "fp", "fn", "tn"]
    t = comp[cols]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + " |" for row in t.itertuples(index=False)]
    sel = comp[comp["selected"]].iloc[0]
    text = f"""# Synthetic Data: Model Training Report

*Generated by `train_synthetic_model.py` on {r['generated_at']}. All values measured.*

**This uses the made-up (simulated) dataset**, not real auctions. Do not report these numbers as
real-data results.

## Split
* Train: **{r['train_rows']:,} rows** ({r['train_auctions']} auctions, {r['train_shill']} shill) -
  `data/synthetic/synthetic_train.csv`
* Test: **{r['test_rows']:,} rows** ({r['test_auctions']} auctions, {r['test_shill']} shill) -
  `data/synthetic/synthetic_test.csv`
* Grouped by auction (no auction on both sides) and stratified by class, seed {settings.RANDOM_SEED}.

## Method
Same as the real data: 7 models and 2 baselines, each tuned with auction-grouped 5-fold CV on the training
rows only and thresholded on out-of-fold predictions (F2, precision >= 0.8). The model with the highest CV
PR-AUC (simplest among near-ties) is selected **before** the test rows are scored.

## Test results ({r['test_rows']:,} held-out rows)

{chr(10).join(lines)}

**Selected: {r['selected_model_name']}** - precision {sel['precision']:.4f}, recall {sel['recall']:.4f},
F1 {sel['f1']:.4f}, PR-AUC {sel['pr_auc']:.4f}; TP {int(sel['tp'])}, FP {int(sel['fp'])}, FN {int(sel['fn'])}, TN {int(sel['tn'])}.

```
{r['classification_reports'][r['selected_model_name']]}
```

## Figures

""" + "\n".join(f"![{p}](../{p})" for p in r["figures"]) + "\n"
    REPORT_FILE.write_text(text, encoding="utf-8")
