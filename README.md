# Machine Learning-Based Detection and Analysis of Shill Bidding Activities in Online Auctions

A complete, reproducible Python project that analyses the **UCI Shill Bidding Dataset (ID 562)**,
compares eight classifiers and two baselines under leakage-aware validation, explains individual
predictions, and keeps a persistent **suspicious-activity backlog** for human investigation — all
presented through a Streamlit dashboard. A second, **real-time early-warning model** scores every bid as
it is placed, using only information available while an auction is running.

> A positive prediction marks a **potential shill-bidding case that requires investigation**.
> It is a statistical signal learned from labelled historical data, not proof of fraud or intent.

---

## Contents

1. [Introduction](#1-introduction) · 2. [Problem statement](#2-problem-statement) ·
3. [Background](#3-background-what-is-shill-bidding) · 4. [Objectives](#4-motivation-and-objectives) ·
5. [Dataset](#5-dataset) · 6. [Source & licence](#6-official-source-citation-and-licence) ·
7. [Features](#7-feature-explanations) · 8. [EDA](#8-exploratory-data-analysis) ·
9. [Preprocessing](#9-preprocessing-methodology) · 10. [Algorithms](#10-algorithms-evaluated) ·
11. [Model selection](#11-model-selection) · 12. [Metrics](#12-performance-metrics) ·
13. [Results](#13-results-and-discussion) · 14. [Backlog](#14-fraud-backlog-management) ·
[Real-time detection](#real-time-early-warning-detection) · 15. [Limitations](#15-limitations) · 16. [Installation](#16-installation) · 17. [Execution](#17-execution) ·
[Project structure](#project-structure) · [Testing](#testing)

---

## 1. Introduction

Online auctions rely on honest competition between bidders. Shill bidding undermines that
competition by injecting fake demand. This project builds a machine-learning system that
recognises bidding behaviour resembling labelled shill-bidding cases, explains why a record was
flagged, and supports the follow-up investigation workflow.

## 2. Problem statement

Given behavioural indicators describing one bidder's activity in one auction, classify the record
as **normal** (`Class = 0`) or **potential shill bidding** (`Class = 1`), estimate a fraud
probability, explain the prediction, and record flagged cases for investigation — while measuring
performance honestly on auctions the model has never seen.

## 3. Background: what is shill bidding?

Shill bidding is a fraudulent practice in which a seller, or someone colluding with the seller,
places artificial bids on the seller's own auction to raise the final price:

1. A seller lists a product.
2. A genuine buyer places a bid.
3. A shill bidder outbids them, often with small increments, without any intention to buy.
4. The genuine buyer raises their bid and pays an artificially inflated price.

It is classed as fraud because the bids deliberately misrepresent demand, deceive other
participants and transfer money from buyers to the seller through manipulation. Auction platforms
prohibit it.

## 4. Motivation and objectives

* Understand which behaviours distinguish shill from normal bidding in real auction data.
* Compare linear and non-linear classifiers under a consistent, leakage-aware methodology.
* Select a model on evidence (cross-validation), not on the test set.
* Explain predictions in behavioural terms.
* Provide a persistent backlog that separates **model predictions** from **investigation outcomes**.

## 5. Dataset

| Property | Value (measured) |
|---|---|
| Records | 6,321 (one bidder in one auction) |
| Columns | 13 = 3 identifiers + 9 behavioural features + `Class` |
| Missing values / duplicate rows | 0 / 0 |
| Normal (0) / Shill (1) | 5,646 (89.32%) / 675 (10.68%) — imbalance 8.36 : 1 |
| Auctions / masked bidder IDs | 807 / 1,054 |

The data were scraped by the dataset creators from eBay auctions of a popular product and
preprocessed into normalised behavioural indicators.

**Retrieval.** The recommended `ucimlrepo.fetch_ucirepo(id=562)` call was attempted first, but the
UCI API reports this dataset as *"not available for import"* (its metadata has `target_col: null`).
The loader therefore falls back to UCI's **official ZIP download**
(`archive.ics.uci.edu/static/public/562/...`). No Kaggle copies or third-party mirrors are used.
Retrieval details are saved to `data/raw/uci_metadata.json`.

## 6. Official source, citation and licence

* Dataset page: <https://archive.ics.uci.edu/dataset/562/shill+bidding+dataset>
* DOI: <https://doi.org/10.24432/C5Z611>
* Licence: **Creative Commons Attribution 4.0 International (CC BY 4.0)**

Citation, exactly as registered for the DOI (DataCite lists the author as "Unknown"):

```
Shill Bidding Dataset (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5Z611
```

```bibtex
@misc{shill_bidding_dataset_562,
  title     = {Shill Bidding Dataset},
  year      = {2020},
  publisher = {UCI Machine Learning Repository},
  doi       = {10.24432/C5Z611},
  url       = {https://archive.ics.uci.edu/dataset/562}
}
```

The source code is MIT-licensed (see `LICENSE`); the dataset remains under CC BY 4.0.

## 7. Feature explanations

Descriptions follow UCI's official variable information.

| Column | Role | Meaning (UCI) | Measured at |
|---|---|---|---|
| `Record_ID` | identifier | Unique record ID | – |
| `Auction_ID` | identifier / grouping | Unique auction ID | – |
| `Bidder_ID` | identifier / grouping | Masked bidder ID (e.g. `_***i`) | – |
| `Bidder_Tendency` | predictor | Shill bidders participate exclusively in auctions of few sellers (collusion) | bidder |
| `Bidding_Ratio` | predictor | Shill bidders bid more frequently to raise the price | bidder in auction |
| `Successive_Outbidding` | predictor | Shill bidders outbid themselves while already winning, with small increments | bidder in auction |
| `Last_Bidding` | predictor | Shill bidders become inactive in the last stage (>90% of duration) to avoid winning | bidder in auction |
| `Auction_Bids` | predictor | Auctions with shill bidding have more bids than concurrent auctions | auction |
| `Starting_Price_Average` | predictor | Shill sellers tend to offer a small starting price | auction |
| `Early_Bidding` | predictor | Shill bidders bid early (<25% of duration) to attract attention | bidder in auction |
| `Winning_Ratio` | predictor | Shill bidders compete in many auctions but hardly win | bidder |
| `Auction_Duration` | predictor | How long the auction lasted (days) | auction |
| `Class` | target | 0 = normal, 1 = shill bidding | – |

**Observation on encoding.** Shill records have *higher* `Winning_Ratio`, `Last_Bidding` and
`Starting_Price_Average` than normal records, the opposite of what the raw quantities in the UCI
descriptions would suggest. The indicators therefore appear to be encoded as *suspicion scores*
(higher = more shill-like). UCI does not publish the formulas, so this is an observation from the
data, not a documented fact.

## 8. Exploratory data analysis

Full, auto-generated report: [`reports/dataset_analysis_report.md`](reports/dataset_analysis_report.md);
interactive version in the dashboard's **Dataset Explorer**. Key measured findings:

* **`Successive_Outbidding` is almost deterministic.** It takes only the values 0, 0.5 and 1. Of the
  5,478 records with value 0, only 2 are shill; rank-biserial effect size 0.98.
* Other strong separators: `Bidding_Ratio` (effect 0.84), `Winning_Ratio` (0.65), `Bidder_Tendency` (0.57).
  `Auction_Bids`, `Starting_Price_Average`, `Auction_Duration` differ only weakly (effect < 0.1).
* **Redundancy:** `Last_Bidding`–`Early_Bidding` Spearman 0.95 (identical in 61.4% of records — single-bid
  bidders) and `Bidding_Ratio`–`Winning_Ratio` 0.80.
* **Group structure:** auction-level features are constant within every auction, and 472 of the 478 auctions
  containing shill records also contain normal records. A random row split would put records of the same
  auction in both train and test.
* **Masked bidder IDs are not unique keys:** among masked IDs with several records, `Bidder_Tendency` and
  `Winning_Ratio` (which should be per-bidder) are constant in only 13% and 19% of cases.

![Feature distributions](reports/figures/eda_feature_distributions.png)

## 9. Preprocessing methodology

* **Cleaning** (`src/preprocessing/cleaner.py`): schema validation, dtype enforcement, duplicate removal.
  These steps learn nothing from the data, so they are safe before splitting.
* **Identifiers are never predictors.** `BehaviouralFeatureSelector` (`src/preprocessing/transformer.py`)
  raises an error if an identifier or the target is requested as a feature; a test also checks that
  shuffling identifiers does not change any prediction. Identifiers are kept for grouping, tracking and
  the backlog.
* **Pipelines:** selection → median imputation (defensive; the official data has no gaps) → standard
  scaling (Logistic Regression and SVM only) → model. Everything is fitted on training folds only.
* **Class imbalance:** handled with `class_weight` as a tuned hyper-parameter rather than resampling, so no
  synthetic records are created and nothing can leak across folds.
* **Feature selection** (training split only): dropping the less informative member of each correlated
  pair (`Early_Bidding`, `Winning_Ratio`) lowered mean CV PR-AUC by 0.008, above the 0.005 tolerance, so
  **all nine features are kept**.
* **Leakage / temporal availability:** `Last_Bidding`, `Auction_Bids`, `Winning_Ratio` and final
  `Bidding_Ratio` are only known after an auction ends. The main model is therefore a **retrospective,
  post-auction investigation tool**. Real-time detection uses a separate live model restricted to
  in-auction information (see [Real-time early-warning detection](#real-time-early-warning-detection)).

## 10. Algorithms evaluated

| Model | Why it is a candidate |
|---|---|
| Majority-class dummy | Lower bound; shows why accuracy is misleading |
| Rule: `Successive_Outbidding > 0` | Domain baseline built from the strongest EDA signal |
| Logistic Regression | Interpretable linear baseline (scaled inputs) |
| Decision Tree | Human-readable rules, non-linear thresholds |
| SVM (RBF kernel) | Non-linear margin classifier; needs scaling; calibrated with `CalibratedClassifierCV` |
| Random Forest | Variance-reduced tree ensemble; feature importances |
| Extra Trees | Randomised tree ensemble; often strong on small tabular data |
| Gradient Boosting | Boosted shallow trees for complex interactions |
| HistGradientBoosting | Fast boosting with native class weighting |

XGBoost/LightGBM were not added: scikit-learn's boosting implementations cover the same model family
without extra dependencies.

## 11. Model selection

* **Hold-out test set:** one fold of a shuffled `StratifiedGroupKFold` **grouped by `Auction_ID`**
  (seed 42): 1,268 records / 161 auctions, shill share 10.73% (train 10.67%). **Zero** shared auctions or
  records between train and test.
* **Why auction-grouped?** The intended use is scoring records of *new, completed auctions*. Grouping by
  auction prevents the auction-level context of test records from being seen during training.
  Row-based CV is reported for comparison; bidder-grouped CV is reported as approximate because masked
  IDs are not unique.
* **Tuning:** `GridSearchCV` with 5-fold auction-grouped CV on the training split, scoring
  **average precision (PR-AUC)**.
* **Selection rule (CV only):** highest mean CV PR-AUC; models within 0.005 of the best are tied and the
  simplest tied model wins (then lower fold variance).
* **Threshold:** chosen on **out-of-fold training predictions** by maximising F2 (recall weighted ×2)
  subject to precision ≥ 0.80. The test set is never used for selection or thresholding.

**Selected model: Extra Trees** (`max_features=0.5`, `class_weight='balanced_subsample'`, unlimited depth,
300 trees) — highest CV PR-AUC (0.9985 ± 0.0020). Random Forest, Gradient Boosting and
HistGradientBoosting fell within the tolerance; Extra Trees and Random Forest share the lowest complexity
rank in that group and Extra Trees had the lower fold variance. Optimised threshold: **0.50**.

## 12. Performance metrics

Accuracy alone is misleading here: predicting "normal" for everything already scores 89.3%. The project
reports precision, recall, F1, ROC-AUC, PR-AUC (average precision), Brier score and confusion matrices
for the **shill class**.

* **False positive** – a normal bidder is flagged: costs investigator time and could wrongly cast suspicion
  on a legitimate user. The precision floor keeps the review queue manageable.
* **False negative** – a shill bidder is missed: the manipulation goes unreviewed and buyers keep
  overpaying. Recall is therefore weighted more heavily (F2) when choosing the threshold.

## 13. Results and discussion

All numbers are measured by `run_pipeline.py` (seed 42). Complete tables:
[`reports/model_comparison_report.md`](reports/model_comparison_report.md),
[`reports/model_comparison.csv`](reports/model_comparison.csv).

**Held-out test auctions (each model at its own CV-optimised threshold):**

| Model | CV PR-AUC | Thr. | Precision | Recall | F1 | ROC-AUC | PR-AUC | FP | FN |
|---|---|---|---|---|---|---|---|---|---|
| **Extra Trees (selected)** | 0.9985 | 0.50 | 0.9851 | 0.9706 | 0.9778 | 0.9996 | 0.9973 | 2 | 4 |
| Random Forest | 0.9977 | 0.44 | 0.9851 | 0.9706 | 0.9778 | 0.9996 | 0.9973 | 2 | 4 |
| Gradient Boosting | 0.9975 | 0.23 | 0.9704 | 0.9632 | 0.9668 | 0.9994 | 0.9959 | 4 | 5 |
| HistGradientBoosting | 0.9953 | 0.72 | 0.9851 | 0.9706 | 0.9778 | 0.9993 | 0.9956 | 2 | 4 |
| SVM (RBF) | 0.9890 | 0.33 | 0.9504 | 0.9853 | 0.9675 | 0.9994 | 0.9951 | 7 | 2 |
| Decision Tree | 0.9870 | 0.77 | 1.0000 | 0.9338 | 0.9658 | 0.9920 | 0.9804 | 0 | 9 |
| Logistic Regression | 0.9583 | 0.09 | 0.8701 | 0.9853 | 0.9241 | 0.9936 | 0.9528 | 20 | 2 |
| Rule `Successive_Outbidding > 0` | 0.9033 | 0.50 | 0.7953 | 1.0000 | 0.8860 | 0.9934 | 0.9104 | 35 | 0 |
| Majority class | 0.1067 | 0.50 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1073 | 0 | 136 |

Selected model confusion matrix on the test set: **TP 132, FP 2, FN 4, TN 1,130** (accuracy 0.9953).

**Discussion**

* **What ML adds over the rule.** The single rule already catches every test shill record but produces 35
  false alarms (precision 0.80). The selected model cuts false alarms to 2 (precision 0.985) at the cost
  of 4 missed cases — a far more workable investigation queue.
* **Dependence on one behaviour.** Removing `Successive_Outbidding` drops CV PR-AUC to 0.75–0.76 for all
  three model families tested (from 0.956 for Logistic Regression and 0.995–0.998 for the tree ensembles). Permutation importance (0.76 of 0.997 average precision) and
  mean |SHAP| (0.33, next `Winning_Ratio` 0.12) confirm it dominates.
* **Validation strategy.** For this dataset, row-based, auction-grouped and bidder-grouped CV give similar
  PR-AUCs (e.g. Random Forest 0.9975 / 0.9976 / 0.9973), so row-level leakage inflates estimates only
  slightly here — but auction-grouped evaluation is the methodologically correct choice and is used
  throughout.
* **Unseen bidders.** 1,187 of the 1,268 test records carry a masked bidder ID also present in training.
  On those, recall is 125/125; on the 81 records with unseen IDs it is 7/11, and all four missed shill
  records are in that group. Because 11 cases is too few to judge, a dedicated
  [robustness study](reports/robustness_report.md) (`python run_robustness_study.py`) re-tested this on
  10 random splits in which **every test bidder is unseen** (1,353 shill bidders in total). The current
  model caught **98.4%** of them (PR-AUC 0.998 ± 0.002, about 1 false alarm per split), against 99.3% on
  10 unseen-auction splits (PR-AUC 0.999 ± 0.001). The earlier figure was mostly small-sample noise; a
  real but small gap of about one percentage point remains. Two remedies were tested under a decision
  rule fixed in advance: regularised trees made no difference, and dropping the bidder-history clues
  (`Bidder_Tendency`, `Winning_Ratio`) raised false alarms from 1.1 to 7.7 per split, so the current
  model is kept. The repeated splits also show the results are stable rather than one lucky split.
* **Label provenance.** Scores near 1.0 are unusual for fraud detection. UCI's page does not describe how
  the labels were produced; if they were derived from these same indicators, the model is partly learning
  to reproduce that labelling procedure.

![Model comparison](reports/figures/eval_model_comparison.png)
![SHAP summary](reports/figures/explain_shap_summary.png)

### Interpretability

* **Global:** permutation importance on the test auctions, impurity importance, mean |SHAP| and a SHAP
  summary plot; readable rules from the tuned Decision Tree.
* **Local:** each prediction shows the probability, predicted class, SHAP contributions per feature
  (`TreeExplainer`; linear SHAP for Logistic Regression; occlusion fallback for other models), the
  record's values next to typical normal/shill values, and a plain-language explanation. Attributions
  describe how the model uses each behaviour — **not causation or intent**.

## 14. Fraud backlog management

Implemented in `src/backlog/` with SQLite (`data/backlog/fraud_backlog.db`), persisting across restarts.

| Table | Content |
|---|---|
| `backlog` | Backlog ID, Record/Auction/Bidder ID, fraud probability, predicted class & label, threshold, prediction timestamp, model version, **review status**, investigation notes, top contributing features, feature values, source |
| `status_history` | Audit trail of every status change and note (who, when, old → new) |
| `prediction_log` | Every scored record (flagged or not) for "records analysed" statistics |

Review statuses: *Pending Review → Under Investigation → Confirmed Suspicious / False Positive → Closed*.
Only flagged records enter the backlog, always as *Pending Review*; the model's prediction is never
overwritten — the review status records the investigator's conclusion separately.

Dashboard functions: view all cases, search by bidder/auction/record ID, filter by probability range and
status, open case details, update status, add notes, export filtered or full backlog to CSV, and view
historical statistics (status mix, flags over time, most-flagged bidder IDs, confirmation rate).

## Real-time early-warning detection

The retrospective model needs information that only exists after an auction ends. The project therefore
adds a **live model** that scores a bidder **after every bid** while the auction is still running.

**What the live model may use** (`config/settings.py` → `LIVE_FEATURES`): `Bidder_Tendency` (bidder
history), `Bidding_Ratio` and `Successive_Outbidding` *so far*, `Early_Bidding` (time of first bid),
`Starting_Price_Average` and `Auction_Duration` (listing), plus `Auction_Progress` (how far the auction
has run). `Last_Bidding`, `Auction_Bids` and `Winning_Ratio` are excluded.

**Simulated bid stream.** UCI publishes one aggregated row per bidder per auction, not individual bids,
so `src/realtime/simulator.py` reconstructs bid sequences that reproduce the published values. This relies
on properties verified in the data: `Bidding_Ratio` sums to exactly 1 within every auction (it is each
bidder's share of the bids, so bid counts can be recovered), and `Last_Bidding >= Early_Bidding` in every
record (they behave as last/first bid times). Recomputing the features from the replayed bids reproduces
`Bidding_Ratio` for 100% and `Successive_Outbidding` for 99.6% of the 6,321 records. **The stream is a
simulation**; a production system would plug a platform's live bid feed into the same API.

**Method.** Same auction-grouped train/test split as the main model. Training rows are live-feature
snapshots at 25/50/75/100% of every training auction, computed by the *same* `AuctionState` class the
detector uses (no training/serving skew). Seven candidates are tuned with auction-grouped CV. Because an
alert fires if the score crosses the threshold after *any* bid, the alert threshold is optimised on each
bidder's **maximum** score in out-of-fold, bid-by-bid replays of the training auctions.

**Results** — all 161 held-out test auctions replayed bid by bid
([`reports/live_detection_report.md`](reports/live_detection_report.md)):

| | Live model (Random Forest) | Rule `Successive_Outbidding > 0` |
|---|---|---|
| Shill bidders flagged during the auction | **132 / 136 (97.1%)** | 135 / 136 (99.3%) |
| False alarms | **19** | 36 |
| Alert precision | **87.4%** | 78.9% |
| Median auction progress at first alert | **52%** | 57% |

About half of all shill bidders (47.8%) are flagged before the auction is half over. Score quality grows
with the evidence: test-snapshot PR-AUC is 0.84 at 25%, 0.90 at 50%, 0.96 at 75% and 0.99 at the end of
the auction. Scoring takes about 20–25 ms per bid on a laptop.

![Detection timing](reports/figures/live_detection_timing.png)

**Components**

* `src/realtime/features.py` — `AuctionState`: incremental live features.
* `src/realtime/engine.py` — `LiveDetector`: processes `open` / `bid` / `close` events, re-scores the
  auction after each bid, raises one alert per bidder with SHAP-based reasons, writes alerts to the
  backlog (source `live_alert`) and logs final scores at close.
* `src/realtime/api.py` — HTTP ingestion API (`POST /auctions`, `POST /bids`,
  `POST /auctions/{id}/close`, `GET /auctions/{id}`, `GET /alerts`, `GET /health`).
* `run_live_simulation.py` — replays test auctions in the terminal, in-process or through the API.
* Dashboard **Live Monitor** page — start/pause a replay and watch bids, risk curves and alerts live.
* `src/realtime/scenario.py` + dashboard **Auction Simulator** page — a live auction for demonstrations that
  is **different every time**: each *New auction* draws new bidder names, 3–5 genuine bidders, which one is the
  shill, everyone's habits, the auction length and the starting price. Types: *Mystery* (0, 1 or 2 hidden
  shills), normal, one shill, two colluding shills, or *a random held-out auction from the made-up dataset*
  (replayed from its recorded bids with the matching live model). Over 100 random auctions of each type the
  live model raised **no false alarm in any normal auction**, caught a single shill in **83 / 100** (median
  alert 29 % into the auction) and colluding shills in 140 / 200 (70 %). Shills that happen to barely outbid
  themselves can slip through. Demo bidders are synthetic; measured accuracy comes from the UCI test
  auctions. Demo alerts saved to the backlog are labelled `demo_simulator_alert`.
* **Live vs after-auction tab** (Auction Simulator, `src/realtime/post_auction.py`) — for every bidder it
  compares the live model's probability during the auction (Random Forest on the real data: current,
  peak, and when it alerted) with the after-auction model's verdict once the auction closes (Extra Trees,
  all nine clues). For scripted auctions the three post-auction clues are rebuilt from the finished bid
  log: `Last_Bidding` = time of last bid, `Auction_Bids` = max(0, 1 − 18.68 / bids) (18.68 = mean UCI bid
  count; this reproduces UCI's values with correlation 0.998) and `Winning_Ratio` from the bidder's history.
  On the real UCI test auctions this rebuild gives the same Extra Trees decision as the original values for
  99.8 % of records. Dataset auctions use their recorded clues and the models trained on the made-up data.
  *Skip to end* closes an auction immediately.

  | 100 random auctions per type | Live (Random Forest) | After auction (Extra Trees) | Agreement |
  |---|---|---|---|
  | Normal | 0 false alarms | 0 false alarms | 100 % |
  | One shill | 83 / 100 caught | 86 / 100 caught | 99.4 % |
  | Two colluding shills | 140 / 200 | 148 / 200 | 98.7 % |
  | Made-up dataset test auctions (142) | 80 / 87, 16 false alarms | 87 / 87, 7 false alarms | 97.8 % |

## Synthetic (made-up) data

With the course teacher's permission, the project also includes **made-up data**, kept strictly
separate from the real UCI data (`data/synthetic/`, see its `DATA_CARD.md`). It is never reported as
real-data results.

* **How it is made** (`src/data/synthetic.py`): a simulated marketplace of 150 sellers (30 % fraudulent)
  and ~1,600 bidders. Genuine bidders bid when outbid, some snipe and a few are aggressive or loyal to one
  seller; shill accounts bid early and often, outbid themselves and stop before the end, and a quarter are
  "careful" and never bid while winning. Every auction is simulated bid by bid and converted into the same
  13 columns as UCI. Labels are exact by construction.
* **Size:** 5,002 records, 712 auctions, 1,583 bidders, 439 shill records (8.8 %), plus the full bid log
  (36,806 bids) in `synthetic_bids.csv`. IDs start at 100001 / 50001, so they never collide with UCI.
* **Differences from UCI:** it is harder (38 % of shill records never outbid themselves, against almost
  none in UCI), and timing and winning-ratio features use this project's own formulas because UCI does
  not publish its formulas.

**What it adds** ([`reports/synthetic_data_report.md`](reports/synthetic_data_report.md)):

| Experiment | Result |
|---|---|
| Train and test on synthetic auctions | PR-AUC 0.998; 87 / 87 shill caught, 8 false alarms; the single rule catches only 55 % |
| Real training data + synthetic, tested on real auctions (10 splits) | PR-AUC 0.9993 → 0.9984, false alarms 3.4 → 6.4 per split; better in 0 / 10 splits |
| Synthetic only, tested on real auctions | PR-AUC 0.71 (random = 0.11): behaviours partly transfer |

By a rule fixed in advance, the synthetic rows are **not** added to the production training data. Their
value is as a second, harder test bed with exact labels, where machine learning clearly beats the simple
rule.

**Training on the synthetic data alone** (`python train_synthetic_model.py`,
[`reports/synthetic_model_report.md`](reports/synthetic_model_report.md)): the 5,002 rows are split by auction
into **4,003 training rows** (`data/synthetic/synthetic_train.csv`) and **999 test rows**
(`data/synthetic/synthetic_test.csv`, 87 shill). All 9 candidates are tuned on the training rows only and the
model is chosen from cross-validation before testing. Measured on the 999 held-out rows:

| Model | Shill caught (of 87) | False alarms | Precision | F1 | PR-AUC |
|---|---|---|---|---|---|
| **Extra Trees (selected)** | **87** | **7** | **92.6 %** | **0.961** | **0.998** |
| HistGradientBoosting | 87 | 5 | 94.6 % | 0.972 | 0.999 |
| SVM (RBF) | 85 | 2 | 97.7 % | 0.977 | 0.996 |
| Logistic Regression | 85 | 15 | 85.0 % | 0.909 | 0.992 |
| Rule: `Successive_Outbidding > 0` | 48 | 15 | 76.2 % | 0.640 | 0.502 |

Results and the trained model are stored separately (`models/synthetic/`, `reports/synthetic_model_*`) and
never replace the real-data model.

**Live (real-time) model on the synthetic data.** Because the synthetic data has a full bid log, its auctions
are replayed exactly as they were bid (`src/realtime/bidlog.py`; replaying the log reproduces every row's
features exactly). `train_synthetic_model.py` also trains a separate live model on the 570 training auctions,
with the same method as the real live model, and replays the 142 test auctions bid by bid
([`reports/synthetic_live_report.md`](reports/synthetic_live_report.md)):

| Live detection on synthetic test auctions | Live model trained on synthetic | Real-data live model | Rule |
|---|---|---|---|
| Shill bidders caught | **80 / 87 (92 %)** | 64 / 87 (74 %) | 48 / 87 (55 %) |
| False alarms | **16** | 185 | 15 |
| Alert precision | **83 %** | 26 % | 76 % |
| Median point of first alert | **16 %** of the auction | 31 % | 25 % |

In the dashboard, **Live Monitor → Data source → Simulated auctions** replays these test auctions with
their matching model; alerts saved from it are labelled `simulated_live_alert` in the backlog.

```bash
python make_synthetic_data.py --rows 5000 --seed 2024
```

```bash
python train_synthetic_model.py
```

```bash
python run_synthetic_experiment.py
```

## 15. Limitations

* **Retrospective main model** — several indicators need the auction to have ended; the real-time
  capability comes from the separate live model, whose bid stream is **simulated** from the UCI aggregates
  rather than taken from real bid logs, so its results are an estimate of live performance.
* **Label provenance unknown** — near-perfect scores may partly reflect how labels were created.
* **Single dominant indicator** — performance collapses without `Successive_Outbidding`.
* **Masked, non-unique bidder IDs** — limit bidder-level analysis and bidder-grouped validation; recall on
  unseen bidder IDs is about one percentage point lower (98.4% vs 99.3%, robustness study).
* **Narrow data** — one product category on one platform at one time; behaviour elsewhere may differ.
* **Retraining** — the deployed model is the one trained on the training split and evaluated on the test
  split; it is not silently refitted on all data, so the reported test metrics describe exactly the
  deployed artefact.
* **Predictions are not proof** — every flag requires human review.

## 16. Installation

Requires **Python 3.11+** (developed and tested with Python 3.13 on Windows 11).

### Quick start on Windows: double-click `run_app.bat`

It does everything automatically and then opens the dashboard in your browser:

1. finds Python and, on the first run, creates `.venv` and installs `requirements.txt`;
2. trains the models if they are missing (first run only, about 11 minutes, needs internet for the UCI
   download);
3. starts the dashboard on the first free port from 8501 to 8505 and opens the browser when it is ready.

Close the window to stop the app. `run_app.bat simulator` (or `start_demo.bat`) opens the Auction
Simulator directly; any page name works (`overview`, `dataset`, `performance`, `detection`, `live`,
`simulator`, `backlog`, `about`). After changing `requirements.txt`, delete
`.venv\.requirements_installed` to make it reinstall.

### Manual setup (any operating system)

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## 17. Execution

1. **Run the offline pipeline** (download from UCI → validate → clean → EDA → tune/compare/select →
   evaluate → explain → train the live model → save artefacts and reports; about 10 minutes, or about
   2–3 minutes with `--skip-live`):

```bash
python run_pipeline.py
```

   Options: `--refresh` re-downloads from UCI, `--skip-eda` skips the EDA figures/report,
   `--skip-live` skips the live model.

2. **Start the dashboard:**

```bash
streamlit run app.py
```

3. **Demo flow:** *Fraud Detection → Batch / CSV → "scan all held-out test auctions"* →
   *Save flagged records to backlog* → review cases in *Fraud Backlog*.

4. **Real-time demo:** double-click `start_demo.bat` (Windows) to open the dashboard on the
   *Auction Simulator*, pick a scenario and press **Play**, or switch to *Manual* and place bids yourself.
   *Live Monitor* replays the held-out UCI test auctions bid by bid.
   From a terminal instead:

```bash
python run_live_simulation.py --auctions 10 --speed 20
```

5. **Live ingestion API** (alerts go to the backlog and appear in the dashboard):

```bash
python -m src.realtime.api --port 8000
```

   then, in a second terminal, stream test auctions into it:

```bash
python run_live_simulation.py --api http://127.0.0.1:8000
```

   Set the `SHILL_BACKLOG_DB` environment variable to use a different backlog database (e.g. for demos).

## Project structure

```text
Fraud detection/
├── app.py                         # Streamlit entry point (multi-page navigation)
├── run_pipeline.py                # Offline pipeline: data -> EDA -> models -> reports
├── run_live_simulation.py         # Replay test auctions bid by bid (in-process or via the API)
├── run_app.bat                    # One-click launcher: setup, training if needed, opens the dashboard
├── start_demo.bat                 # One-click live demo (opens the Auction Simulator)
├── run_robustness_study.py        # New-bidder robustness study (10 splits per test type, ~6 min)
├── make_synthetic_data.py         # Generate the made-up dataset (data/synthetic/)
├── run_synthetic_experiment.py    # Measure what the made-up data adds (~5 min)
├── train_synthetic_model.py       # Synthetic: after-auction + live models, ~4,000 train / ~1,000 test (~15 min)
├── Shill Bidding Detection.pptx   # Presentation (editable)
├── config/settings.py             # Paths, column names, seeds, thresholds, statuses
├── src/
│   ├── data/loader.py             # UCI retrieval (ucimlrepo, official ZIP fallback), caching
│   ├── data/validator.py          # Schema / range / prediction-input validation
│   ├── data/synthetic.py          # Simulated marketplace -> synthetic data in UCI format
│   ├── preprocessing/cleaner.py   # Deterministic cleaning
│   ├── preprocessing/transformer.py  # Leakage-safe feature selector + sklearn pipeline
│   ├── analysis/eda.py            # Statistics, figures, dataset analysis report
│   ├── features/feature_selection.py # Correlation, mutual information, leakage table
│   ├── training/splitting.py      # Grouped hold-out and CV strategies, overlap checks
│   ├── training/compare_models.py # Candidates, baselines, validation & feature studies, selection
│   ├── training/tune.py           # Grouped grid search + out-of-fold predictions
│   ├── training/train.py          # Experiment orchestration and artefact saving
│   ├── training/train_live.py     # Live model: snapshots, tuning, replay threshold, evaluation
│   ├── training/robustness.py     # Repeated unseen-auction / unseen-bidder splits, remedies, decision rule
│   ├── training/synthetic_experiment.py # Within-synthetic, augmentation and transfer experiments
│   ├── training/train_synthetic.py # 4,000 / 1,000 synthetic split and full model comparison
│   ├── training/train_live_synthetic.py # Live model on synthetic bid logs, bid-by-bid test replay
│   ├── evaluation/evaluate.py     # Metrics, threshold optimisation, plots
│   ├── evaluation/report.py       # Model comparison report
│   ├── prediction/predict.py      # Load bundle, score records
│   ├── explainability/explain.py  # SHAP / occlusion / permutation importance
│   ├── backlog/database.py        # SQLite schema
│   ├── backlog/manager.py         # Backlog CRUD, search, export, statistics
│   ├── realtime/features.py       # Incremental live features (AuctionState)
│   ├── realtime/simulator.py      # Bid-stream reconstruction from the UCI aggregates
│   ├── realtime/engine.py         # LiveDetector: per-bid scoring and alerts
│   ├── realtime/api.py            # HTTP ingestion API (Starlette)
│   ├── realtime/scenario.py       # Scripted demo auctions for the Auction Simulator
│   ├── realtime/bidlog.py         # Events and snapshots from a recorded bid log (synthetic data)
│   ├── realtime/post_auction.py   # After-auction clues for a finished live auction; live vs after comparison
│   └── utils/logging_config.py    # Console + file logging (logs/project.log)
├── dashboard/                     # overview, dataset, performance, detection, live, simulator, backlog, about
├── data/raw | processed | backlog # UCI download, cleaned data & split, SQLite DB
├── data/synthetic/                # Made-up data, bid log and data card
├── models/trained | evaluation    # Model bundle(s), results JSON, curves
├── models/synthetic/              # Model trained on made-up data (kept separate)
├── reports/                       # Markdown reports, model_comparison.csv, figures/
└── tests/                         # pytest suite
```

## Testing

```bash
python -m pytest
```

108 tests cover: UCI schema and source, validation errors, cleaning, identifier/target exclusion,
training-only fitting, identifier-invariance of predictions, grouped split and CV (no shared auctions),
reproducibility of the saved split, model bundle contents, probability validity and consistency with the
pipeline, proof that the target label is ignored at prediction time, reproduction of stored test metrics,
explanations, every SQLite backlog operation including persistence, every dashboard page rendering, and
an end-to-end "analyse a record → save to backlog" flow. The real-time tests cover live feature
computation, exclusion of post-auction features, faithful bid reconstruction, label-free event streams,
one-alert-per-bidder behaviour with backlog writes, reproduction of the stored replay results, the
HTTP API end to end, the robustness study's splits and decision rule, and the demo simulator (reproducible scenarios, the shill caught, no alarm in normal auctions).
