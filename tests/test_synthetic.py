"""Synthetic (made-up) data generator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import settings
from src.data.synthetic import AUCTION_ID_START, RECORD_ID_START, generate
from src.data.validator import validate_dataset


@pytest.fixture(scope="module")
def small():
    return generate(n_rows=600, seed=11)


def test_schema_matches_uci(small):
    records, _ = small
    assert list(records.columns) == settings.EXPECTED_COLUMNS
    assert validate_dataset(records).is_valid
    assert 600 <= len(records) < 650


def test_reproducible_with_seed(small):
    again, _ = generate(n_rows=600, seed=11)
    pd.testing.assert_frame_equal(small[0], again)


def test_ids_cannot_collide_with_uci(small, real_df):
    records, _ = small
    assert records[settings.RECORD_ID].min() >= RECORD_ID_START > real_df[settings.RECORD_ID].max()
    assert records[settings.AUCTION_ID].min() >= AUCTION_ID_START > real_df[settings.AUCTION_ID].max()
    assert records[settings.RECORD_ID].is_unique


def test_both_classes_and_plausible_balance(small):
    share = small[0][settings.TARGET].mean()
    assert 0.03 < share < 0.2


def test_train_test_split_is_grouped_and_about_80_20(small):
    from src.training.train_synthetic import split_train_test

    records, _ = small
    train, test = split_train_test(records)
    assert len(train) + len(test) == len(records)
    assert not set(train[settings.AUCTION_ID]) & set(test[settings.AUCTION_ID])
    assert 0.15 < len(test) / len(records) < 0.25
    assert test[settings.TARGET].sum() > 0


def test_features_agree_with_bid_log(small):
    records, bids = small
    sums = records.groupby(settings.AUCTION_ID)["Bidding_Ratio"].sum()
    assert np.allclose(sums, 1.0, atol=1e-4)
    a = records[settings.AUCTION_ID].iloc[0]
    log = bids[bids[settings.AUCTION_ID] == a][settings.BIDDER_ID].tolist()
    for _, r in records[records[settings.AUCTION_ID] == a].iterrows():
        self_out = sum(1 for i in range(1, len(log)) if log[i] == log[i - 1] == r[settings.BIDDER_ID])
        assert r["Successive_Outbidding"] == min(self_out, 2) / 2
        assert r["Bidding_Ratio"] == pytest.approx(log.count(r[settings.BIDDER_ID]) / len(log), abs=1e-6)
    assert (bids.groupby(settings.AUCTION_ID).size() >= 5).all()
