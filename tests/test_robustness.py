"""New-bidder robustness study: splits and the pre-registered decision rule."""

from __future__ import annotations

import pandas as pd
import pytest

from config import settings
from src.training.robustness import AGNOSTIC_FEATURES, BIDDER_HISTORY, decide, split


@pytest.mark.parametrize("seed", range(3))
def test_unseen_bidder_split_shares_no_bidder(real_df, seed):
    tr, te = split(real_df, "unseen_bidders", seed)
    train, test = real_df.iloc[tr], real_df.iloc[te]
    assert not set(train[settings.BIDDER_ID]) & set(test[settings.BIDDER_ID])
    assert abs(train[settings.TARGET].mean() - test[settings.TARGET].mean()) < 0.03


@pytest.mark.parametrize("seed", range(3))
def test_unseen_auction_split_shares_no_auction(real_df, seed):
    tr, te = split(real_df, "unseen_auctions", seed)
    assert not set(real_df.iloc[tr][settings.AUCTION_ID]) & set(real_df.iloc[te][settings.AUCTION_ID])


def test_bidder_agnostic_features_drop_history_only():
    assert not set(BIDDER_HISTORY) & set(AGNOSTIC_FEATURES)
    assert set(AGNOSTIC_FEATURES) | set(BIDDER_HISTORY) == set(settings.BEHAVIOURAL_FEATURES)


def _detail(gain_bidders: float, drop_auctions: float, n: int = 10) -> pd.DataFrame:
    rows = []
    for seed in range(n):
        noise = 0.001 * (seed % 3 - 1)
        for kind in ("unseen_auctions", "unseen_bidders"):
            base = 0.95 + noise
            rows.append({"split": kind, "seed": seed, "version": "current", "pr_auc": base})
            better = base + (gain_bidders if kind == "unseen_bidders" else -drop_auctions)
            rows.append({"split": kind, "seed": seed, "version": "regularised", "pr_auc": better})
            rows.append({"split": kind, "seed": seed, "version": "bidder_agnostic", "pr_auc": base - 0.01})
    return pd.DataFrame(rows)


def test_decision_adopts_clear_improvement():
    d = decide(_detail(gain_bidders=0.02, drop_auctions=0.0))
    assert d["regularised"]["adopt"] and d["verdict"] == "regularised"
    assert not d["bidder_agnostic"]["adopt"]


def test_decision_rejects_improvement_that_costs_unseen_auctions():
    d = decide(_detail(gain_bidders=0.02, drop_auctions=0.02))
    assert not d["regularised"]["adopt"] and d["verdict"] == "keep_current"


def test_decision_rejects_no_gain():
    assert decide(_detail(gain_bidders=0.0, drop_auctions=0.0))["verdict"] == "keep_current"
