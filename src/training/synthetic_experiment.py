"""What does the synthetic (made-up) data add? Three measured experiments.

1. **Within synthetic** - train and test on synthetic auctions (auction-grouped
   split): does the method work on a second, independent dataset whose labels
   are exact by construction?
2. **Augmentation** - real UCI training data plus all synthetic rows, tested on
   real UCI test auctions, over the same 10 auction-grouped splits as the
   robustness study, paired against UCI-only training.
3. **Transfer** - synthetic only, tested on real UCI test auctions: do the
   behaviours learned from made-up data carry over to real auctions?

The real UCI test auctions never contain synthetic rows, and synthetic results
are never reported as real-data results. The model is the deployed Extra Trees
configuration, thresholded on its own training data (auction-grouped OOF).

Decision rule (fixed before running): synthetic rows join the production
training data only if augmentation raises mean real-test PR-AUC by more than two
standard errors and in at least 7 of 10 splits.
"""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config import settings
from src.data.synthetic import SYNTHETIC_FILE
from src.evaluation import evaluate as ev
from src.training.robustness import REPEATS, _fit_version, split

RESULTS_FILE = settings.EVALUATION_DIR / "synthetic_results.json"
REPORT_FILE = settings.REPORTS_DIR / "synthetic_data_report.md"
KEYS = ("pr_auc", "roc_auc", "precision", "recall", "f1", "tp", "fp", "fn")


def _evaluate(train: pd.DataFrame, test: pd.DataFrame, seed: int) -> dict:
    pipe, thr, _ = _fit_version("current", train, seed)
    m = ev.compute_metrics(test[settings.TARGET], pipe.predict_proba(test)[:, 1], thr)
    rule = ev.compute_metrics(test[settings.TARGET], (test["Successive_Outbidding"] > 0).astype(float), 0.5)
    return {**{k: m[k] for k in KEYS}, "threshold": thr, "rule_precision": rule["precision"], "rule_recall": rule["recall"]}


def run(uci: pd.DataFrame, syn: pd.DataFrame, repeats: int = REPEATS) -> dict:
    out: dict = {"generated_at": datetime.now().isoformat(timespec="seconds"),
                 "synthetic_rows": len(syn), "synthetic_shill": int(syn[settings.TARGET].sum())}

    # 1. Within synthetic (one auction-grouped 80/20 split)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=settings.RANDOM_SEED)
    tr, te = next(sgkf.split(syn, syn[settings.TARGET], syn[settings.AUCTION_ID]))
    out["within_synthetic"] = {"test_rows": len(te), "test_shill": int(syn.iloc[te][settings.TARGET].sum()),
                               **_evaluate(syn.iloc[tr], syn.iloc[te], settings.RANDOM_SEED)}

    # 2 + 3. Real test auctions, repeated splits
    rows = []
    for seed in range(repeats):
        tr, te = split(uci, "unseen_auctions", seed)
        train, test = uci.iloc[tr], uci.iloc[te]
        for setup, data in (("uci_only", train), ("uci_plus_synthetic", pd.concat([train, syn], ignore_index=True)),
                            ("synthetic_only", syn)):
            rows.append({"seed": seed, "setup": setup, "test_rows": len(test),
                         "test_shill": int(test[settings.TARGET].sum()), **_evaluate(data, test, seed)})
    detail = pd.DataFrame(rows)
    summary = detail.groupby("setup")[["pr_auc", "recall", "precision", "f1", "fp", "fn"]].agg(["mean", "std"]).round(4)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    out["real_test_summary"] = summary.reset_index().to_dict(orient="records")
    out["real_test_detail"] = detail.to_dict(orient="records")

    piv = detail.pivot(index="seed", columns="setup", values="pr_auc")
    gain = piv["uci_plus_synthetic"] - piv["uci_only"]
    se = gain.std(ddof=1) / np.sqrt(len(gain))
    adopt = bool(gain.mean() > 2 * se and (gain > 0).sum() >= 7)
    out["decision"] = {"augmentation_pr_auc_gain_mean": round(float(gain.mean()), 5), "gain_se": round(float(se), 5),
                       "splits_improved": int((gain > 0).sum()), "add_to_training": adopt}
    RESULTS_FILE.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    write_report(out, uci, syn, summary.reset_index())
    return out


def write_report(r: dict, uci: pd.DataFrame, syn: pd.DataFrame, summary: pd.DataFrame) -> None:
    f = settings.BEHAVIOURAL_FEATURES
    means = pd.concat({"UCI normal": uci[uci.Class == 0][f].mean(), "UCI shill": uci[uci.Class == 1][f].mean(),
                       "Synthetic normal": syn[syn.Class == 0][f].mean(), "Synthetic shill": syn[syn.Class == 1][f].mean()},
                      axis=1).round(3).reset_index().rename(columns={"index": "feature"})

    def table(df):
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + " |"
                  for row in df.itertuples(index=False)]
        return "\n".join(lines)

    w = r["within_synthetic"]
    d = r["decision"]
    so = pd.crosstab(syn["Successive_Outbidding"], syn[settings.TARGET]).reset_index()
    so.columns = ["Successive_Outbidding", "normal", "shill"]
    verdict = ("Synthetic rows are added to the production training data." if d["add_to_training"] else
               "Synthetic rows are NOT added to the production training data: augmentation did not clearly improve "
               "results on real test auctions.")
    text = f"""# Synthetic Data Report

*Generated by `run_synthetic_experiment.py` on {r['generated_at']}. All values measured.*

**The synthetic data is made up** (teacher-approved). It comes from a simulated auction marketplace
(`src/data/synthetic.py`); see `data/synthetic/DATA_CARD.md`. Results on it are never reported as results
on real auctions.

## 1. How it compares with the real UCI data (feature means)

{table(means)}

`Successive_Outbidding` vs class in the synthetic data:

{table(so)}

The synthetic market includes harder cases than UCI: "careful" shills that never outbid themselves and
loyal genuine customers with high `Bidder_Tendency`. Timing features (`Early_Bidding`, `Last_Bidding`) and
`Winning_Ratio` use this project's own formulas because UCI does not publish its formulas, so their
scales differ from UCI.

## 2. Within synthetic (train and test on synthetic auctions)

Test: {w['test_rows']} rows, {w['test_shill']} shill (auctions never seen in training).

| PR-AUC | ROC-AUC | Precision | Recall | F1 | False alarms | Missed | Rule precision | Rule recall |
|---|---|---|---|---|---|---|---|---|
| {w['pr_auc']:.4f} | {w['roc_auc']:.4f} | {w['precision']:.4f} | {w['recall']:.4f} | {w['f1']:.4f} | {w['fp']} | {w['fn']} | {w['rule_precision']:.4f} | {w['rule_recall']:.4f} |

## 3. Effect on real UCI test auctions (10 auction-grouped splits, mean and standard deviation)

{table(summary)}

* `uci_only` - the project's normal training.
* `uci_plus_synthetic` - real training rows plus all {r['synthetic_rows']} synthetic rows.
* `synthetic_only` - trained on made-up data alone, tested on real auctions.

## 4. Decision (rule fixed before running)

Mean PR-AUC change from adding synthetic data: {d['augmentation_pr_auc_gain_mean']:+.5f}
(standard error {d['gain_se']:.5f}); improved in {d['splits_improved']} of 10 splits.

**{verdict}**
"""
    REPORT_FILE.write_text(text, encoding="utf-8")


def load_synthetic() -> pd.DataFrame:
    if not SYNTHETIC_FILE.exists():
        raise FileNotFoundError("Run `python make_synthetic_data.py` first.")
    return pd.read_csv(SYNTHETIC_FILE, dtype={settings.BIDDER_ID: str})
