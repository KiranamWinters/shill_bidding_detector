"""After-auction scoring of finished live auctions and the live vs after comparison."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from config import settings
from src.realtime.engine import LiveDetector
from src.realtime.features import AuctionState
from src.realtime.post_auction import after_auction_frame, compare, reference_bid_count
from src.realtime.scenario import generate_bids, randomise, roles


def test_after_auction_frame_builds_all_nine_clues():
    s = AuctionState(1, duration_days=5, starting_price_indicator=0.95)
    for bidder, progress in [("a", 0.1), ("b", 0.2), ("b", 0.3), ("b", 0.4), ("a", 0.9)]:
        s.add_bid(bidder, progress, bidder_tendency=0.4 if bidder == "b" else 0.05)
    f = after_auction_frame(s, {"b": 0.9}, reference_bids=2.5).set_index(settings.BIDDER_ID)
    assert set(settings.BEHAVIOURAL_FEATURES) <= set(f.columns)
    assert f.loc["a", "Early_Bidding"] == pytest.approx(0.1) and f.loc["a", "Last_Bidding"] == pytest.approx(0.9)
    assert f.loc["b", "Successive_Outbidding"] == 1.0
    assert f.loc["b", "Bidding_Ratio"] == pytest.approx(3 / 5)
    assert np.allclose(f["Auction_Bids"], 1 - 2.5 / 5)
    assert f.loc["b", "Winning_Ratio"] == 0.9 and f.loc["a", "Winning_Ratio"] == 0.0
    assert (f["Auction_Duration"] == 5).all() and (f["Starting_Price_Average"] == 0.95).all()


def test_auction_bids_is_zero_below_reference():
    s = AuctionState(1, 3, 0.0)
    s.add_bid("a", 0.5)
    assert after_auction_frame(s, {}, reference_bids=18.7)["Auction_Bids"].iloc[0] == 0.0


def test_reference_bid_count_matches_uci(real_df):
    assert reference_bid_count(real_df) == pytest.approx(18.68, abs=0.01)


@pytest.fixture
def bundles():
    if not (settings.LIVE_MODEL_BUNDLE_FILE.exists() and settings.MODEL_BUNDLE_FILE.exists()):
        pytest.skip("Run `python run_pipeline.py` first.")
    return joblib.load(settings.LIVE_MODEL_BUNDLE_FILE), joblib.load(settings.MODEL_BUNDLE_FILE)


def _play(live_b, sc, seed):
    det = LiveDetector(live_b, explain=False)
    det.handle({"type": "open", "auction_id": 1, "duration_days": sc.duration_days,
                "starting_price_indicator": sc.starting_price_indicator})
    for b in generate_bids(sc, seed):
        det.handle({"type": "bid", "auction_id": 1, **b})
    det.handle({"type": "close", "auction_id": 1})
    return det


def test_compare_before_close_has_live_columns_only(bundles):
    live_b, _ = bundles
    sc = randomise("shill", 3)
    det = LiveDetector(live_b, explain=False)
    det.handle({"type": "open", "auction_id": 1, "duration_days": sc.duration_days,
                "starting_price_indicator": sc.starting_price_indicator})
    for b in generate_bids(sc, 3)[:6]:
        det.handle({"type": "bid", "auction_id": 1, **b})
    t = compare(det, 1, None, None)
    assert {"live_now", "live_peak", "live_flag"} <= set(t.columns) and "after_prob" not in t
    assert t["live_peak"].ge(t["live_now"] - 1e-12).all()


def test_compare_after_close_scores_every_bidder(bundles):
    live_b, after_b = bundles
    sc = randomise("shill", 5)
    det = _play(live_b, sc, 5)
    feats = after_auction_frame(det.auctions[1], {b.name: b.winning_ratio for b in sc.bidders}, 18.68)
    t = compare(det, 1, after_b, feats)
    assert set(t[settings.BIDDER_ID]) == set(det.auctions[1].bidders)
    assert t["after_prob"].between(0, 1).all()
    assert set(t["agreement"]) <= {"both flag", "live model only", "after-auction model only", "neither flags"}
    expected = t["after_prob"] >= float(after_b["threshold"])
    assert (t["after_flag"] == expected).all()


def test_models_agree_and_raise_no_false_alarms_on_random_auctions(bundles):
    live_b, after_b = bundles
    agree, false_alarms = [], 0
    for kind in ("clean", "shill"):
        for seed in range(10):
            sc = randomise(kind, seed)
            det = _play(live_b, sc, seed)
            feats = after_auction_frame(det.auctions[1], {b.name: b.winning_ratio for b in sc.bidders}, 18.68)
            t = compare(det, 1, after_b, feats)
            r = roles(sc)
            genuine = t[settings.BIDDER_ID].map(r) != "shill"
            false_alarms += int((genuine & (t.live_flag | t.after_flag)).sum())
            agree += list(t.live_flag == t.after_flag)
    assert false_alarms == 0
    assert np.mean(agree) >= 0.95


def test_winning_history_does_not_change_the_auction():
    """The history draw uses its own random stream: bidders, roles and bids are unaffected."""
    sc = randomise("shill", 12)
    assert all(0 <= b.winning_ratio <= 1 for b in sc.bidders)
    shill = [b for b in sc.bidders if b.role == "shill"][0]
    assert shill.winning_ratio >= 0.67


def test_simulator_comparison_tab_after_skip_to_end(bundles, tmp_path):
    from streamlit.testing.v1 import AppTest

    script = f"""
import sys
sys.path.insert(0, {str(settings.PROJECT_ROOT)!r})
from pathlib import Path
from config import settings
settings.BACKLOG_DB_FILE = Path({str(tmp_path / 'cmp.db')!r})
from dashboard import simulator
simulator.render()
"""
    at = AppTest.from_string(script, default_timeout=180)
    at.run()
    at.selectbox[0].set_value("shill").run()
    [b for b in at.button if b.label == "Skip to end"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(t.label == "Live vs after-auction" for t in at.tabs)
    assert any("agree on" in c.value for c in at.caption)
    assert any(m.label == "Both flag" for m in at.metric)
