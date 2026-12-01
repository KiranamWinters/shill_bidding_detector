"""New-bidder robustness study.

The held-out test set showed lower recall for bidders whose (masked) ID never
appeared in training, but on only 11 shill records. This study measures that
weakness properly and tests two remedies, over repeated random splits:

Splits (``REPEATS`` seeds each, 20 % test):
* ``unseen_auctions`` - grouped by Auction ID (the project's main protocol).
* ``unseen_bidders``  - grouped by masked Bidder ID: every test bidder is new.
  Auctions may be shared, because the test bidders take part in ~75 % of all
  auctions; excluding those auctions too would leave ~1,000 training rows and
  measure data loss rather than generalisation.

Model versions (Extra Trees, 300 trees, each tuned and thresholded on its own
training data only):
* ``current``          - the deployed configuration (unlimited depth, all 9
                         features); threshold from auction-grouped OOF.
* ``regularised``      - all 9 features; depth, leaf size and feature share
                         tuned with bidder-grouped CV.
* ``bidder_agnostic``  - drops the bidder-history clues ``Bidder_Tendency``
                         and ``Winning_Ratio``; tuned with bidder-grouped CV.

Decision rule (fixed before running): a version replaces the current model only
if, on the unseen-bidders test, its mean PR-AUC gain is above two standard
errors and positive in at least 7 of 10 splits, AND its mean PR-AUC on the
unseen-auctions test is no more than 0.005 below the current model's.
"""

from __future__ import annotations

import json
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from config import settings
from src.evaluation import evaluate as ev
from src.preprocessing.transformer import build_preprocessor
from src.utils.logging_config import get_logger

logger = get_logger("training.robustness")

REPEATS = 10
BIDDER_HISTORY = ["Bidder_Tendency", "Winning_Ratio"]
AGNOSTIC_FEATURES = [f for f in settings.BEHAVIOURAL_FEATURES if f not in BIDDER_HISTORY]
GRID = {"model__max_depth": [None, 8], "model__min_samples_leaf": [1, 5], "model__max_features": [0.5, "sqrt"]}
CURRENT_PARAMS = {"max_depth": None, "min_samples_leaf": 1, "max_features": 0.5}
RESULTS_FILE = settings.EVALUATION_DIR / "robustness_results.json"
REPORT_FILE = settings.REPORTS_DIR / "robustness_report.md"


def _pipeline(features: list[str], **params) -> Pipeline:
    model = ExtraTreesClassifier(n_estimators=300, class_weight="balanced_subsample",
                                 random_state=settings.RANDOM_SEED, **params)
    return Pipeline([("prep", build_preprocessor(features)), ("model", model)])


def split(df: pd.DataFrame, kind: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_idx, test_idx) for one repeat of a split kind."""
    group = settings.AUCTION_ID if kind == "unseen_auctions" else settings.BIDDER_ID
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return next(sgkf.split(df, df[settings.TARGET], df[group]))


def _fit_version(version: str, train: pd.DataFrame, seed: int) -> tuple[Pipeline, float, dict]:
    """Tune (if applicable), fit and choose a threshold on training data only."""
    y = train[settings.TARGET]
    if version == "current":
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        groups = train[settings.AUCTION_ID]
        pipe = _pipeline(settings.BEHAVIOURAL_FEATURES, **CURRENT_PARAMS)
        params = dict(CURRENT_PARAMS)
    else:
        feats = settings.BEHAVIOURAL_FEATURES if version == "regularised" else AGNOSTIC_FEATURES
        cv = GroupKFold(n_splits=3)
        groups = train[settings.BIDDER_ID]
        search = GridSearchCV(_pipeline(feats), GRID, scoring="average_precision", cv=cv, n_jobs=-1)
        search.fit(train, y, groups=groups)
        pipe = search.best_estimator_
        params = {k.split("__")[-1]: v for k, v in search.best_params_.items()}
    oof = cross_val_predict(clone(pipe), train, y, cv=cv, groups=groups, method="predict_proba", n_jobs=-1)[:, 1]
    threshold, _ = ev.optimise_threshold(y, oof)
    pipe = clone(pipe).fit(train, y)
    return pipe, threshold, params


def run_study(df: pd.DataFrame, repeats: int = REPEATS) -> dict:
    """Run every split kind x seed x version and aggregate the test metrics."""
    rows = []
    start = time.perf_counter()
    for kind in ("unseen_auctions", "unseen_bidders"):
        for seed in range(repeats):
            tr, te = split(df, kind, seed)
            train, test = df.iloc[tr], df.iloc[te]
            overlap = len(set(train[settings.BIDDER_ID]) & set(test[settings.BIDDER_ID]))
            for version in ("current", "regularised", "bidder_agnostic"):
                pipe, thr, params = _fit_version(version, train, seed)
                proba = pipe.predict_proba(test)[:, 1]
                m = ev.compute_metrics(test[settings.TARGET], proba, thr)
                rows.append({"split": kind, "seed": seed, "version": version, "threshold": thr,
                             "params": json.dumps(params, default=str), "test_rows": len(test),
                             "test_shill": int(test[settings.TARGET].sum()), "shared_bidder_ids": overlap,
                             **{k: m[k] for k in ("pr_auc", "roc_auc", "precision", "recall", "f1", "tp", "fp", "fn")}})
            logger.info("%s seed %d done (%.0fs)", kind, seed, time.perf_counter() - start)
    detail = pd.DataFrame(rows)

    summary = (detail.groupby(["split", "version"])[["pr_auc", "recall", "precision", "f1", "fp", "fn"]]
               .agg(["mean", "std"]).round(4))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()

    decision = decide(detail)
    results = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "repeats": repeats, "agnostic_features": AGNOSTIC_FEATURES, "grid": {k: [str(v) for v in vs] for k, vs in GRID.items()},
        "summary": summary.to_dict(orient="records"), "detail": detail.to_dict(orient="records"),
        "decision": decision, "runtime_s": round(time.perf_counter() - start, 1),
    }
    RESULTS_FILE.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    results["figure"] = _plot(detail)
    write_report(results, summary, detail)
    return results


def decide(detail: pd.DataFrame) -> dict:
    """Apply the pre-registered decision rule."""
    piv = detail.pivot_table(index=["split", "seed"], columns="version", values="pr_auc")
    out = {}
    for v in ("regularised", "bidder_agnostic"):
        gain = (piv.loc["unseen_bidders", v] - piv.loc["unseen_bidders", "current"])
        se = gain.std(ddof=1) / np.sqrt(len(gain))
        auction_drop = piv.loc["unseen_auctions", "current"].mean() - piv.loc["unseen_auctions", v].mean()
        clearly_better = bool(gain.mean() > 2 * se and (gain > 0).sum() >= 7)
        out[v] = {
            "new_bidder_pr_auc_gain_mean": round(float(gain.mean()), 4),
            "new_bidder_gain_se": round(float(se), 4),
            "splits_improved": int((gain > 0).sum()),
            "unseen_auction_pr_auc_drop": round(float(auction_drop), 4),
            "clearly_better_on_new_bidders": clearly_better,
            "within_auction_tolerance": bool(auction_drop <= 0.005),
            "adopt": bool(clearly_better and auction_drop <= 0.005),
        }
    adopted = [v for v, d in out.items() if d["adopt"]]
    if len(adopted) > 1:  # prefer the larger new-bidder gain
        adopted = [max(adopted, key=lambda v: out[v]["new_bidder_pr_auc_gain_mean"])]
    out["verdict"] = adopted[0] if adopted else "keep_current"
    return out


def _plot(detail: pd.DataFrame) -> str:
    labels = {"current": "Current", "regularised": "Regularised", "bidder_agnostic": "Bidder-agnostic"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, metric, title in ((axes[0], "pr_auc", "PR-AUC"), (axes[1], "recall", "Recall")):
        data, ticks = [], []
        for kind in ("unseen_auctions", "unseen_bidders"):
            for v in labels:
                data.append(detail[(detail.split == kind) & (detail.version == v)][metric].values)
                ticks.append(f"{labels[v]}\n{'new auctions' if kind == 'unseen_auctions' else 'new bidders'}")
        ax.boxplot(data, tick_labels=ticks)
        ax.set_title(f"{title} over {detail.seed.nunique()} random splits")
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    path = settings.FIGURES_DIR / "robustness_new_bidders.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path.relative_to(settings.PROJECT_ROOT).as_posix()


def write_report(results: dict, summary: pd.DataFrame, detail: pd.DataFrame) -> None:
    d = results["decision"]
    def table(df):
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
        return "\n".join(lines)
    dec_rows = pd.DataFrame([{"version": v, **d[v]} for v in ("regularised", "bidder_agnostic")])
    verdict = {"keep_current": "Keep the current model: neither remedy met the decision rule.",
               "regularised": "Adopt the regularised model.",
               "bidder_agnostic": "Adopt the bidder-agnostic model."}[d["verdict"]]
    text = f"""# New-Bidder Robustness Study

*Generated by `run_robustness_study.py` on {results['generated_at']} ({results['runtime_s']} s). All values measured.*

## Question
Does the model generalise to bidders it has never seen, and do two remedies help?

## Design
* {results['repeats']} random 80/20 splits of each kind: **unseen auctions** (grouped by Auction ID, the main
  protocol) and **unseen bidders** (grouped by masked Bidder ID; every test bidder is new).
* Versions: **current** (deployed settings), **regularised** (depth/leaf/feature share tuned with
  bidder-grouped CV), **bidder-agnostic** (without `{"`, `".join(BIDDER_HISTORY)}`, tuned the same way).
* Each version is tuned and thresholded on its own training data only.
* Decision rule fixed in advance: adopt a version only if its mean PR-AUC gain on unseen bidders exceeds two
  standard errors and is positive in at least 7 of 10 splits, and its unseen-auction PR-AUC is at most
  0.005 below the current model's.

## Results (mean and standard deviation over splits)

{table(summary)}

## Decision

{table(dec_rows)}

**Verdict: {verdict}**

![robustness](../{results['figure']})
"""
    REPORT_FILE.write_text(text, encoding="utf-8")
