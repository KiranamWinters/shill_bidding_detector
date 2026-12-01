"""Real-time detection tests: live features, bid simulator, detector and API."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import settings
from src.realtime.engine import LiveDetector
from src.realtime.features import AuctionState
from src.realtime.simulator import (
    bid_count_scale,
    build_event_stream,
    profile_lookup_from,
    simulate_auction,
    snapshot_features,
)


# ----------------------------------------------------------------- features
def test_auction_state_live_features():
    s = AuctionState(1, duration_days=7, starting_price_indicator=0.9)
    s.add_bid("a", 0.10, bidder_tendency=0.3)
    s.add_bid("b", 0.20)
    s.add_bid("b", 0.30)  # b outbids itself
    s.add_bid("b", 0.40)  # and again
    s.add_bid("a", 0.50)
    f = s.feature_frame().set_index(settings.BIDDER_ID)
    assert f.loc["a", "Bidding_Ratio"] == pytest.approx(2 / 5)
    assert f.loc["b", "Bidding_Ratio"] == pytest.approx(3 / 5)
    assert f.loc["a", "Successive_Outbidding"] == 0
    assert f.loc["b", "Successive_Outbidding"] == 1.0
    assert f.loc["b", "Early_Bidding"] == pytest.approx(0.2)
    assert f.loc["a", "Bidder_Tendency"] == pytest.approx(0.3)
    assert (f["Auction_Progress"] == 0.5).all()
    assert (f["Auction_Duration"] == 7).all()


def test_live_features_exclude_post_auction_information():
    post_auction = {"Last_Bidding", "Auction_Bids", "Winning_Ratio"}
    assert not post_auction & set(settings.LIVE_FEATURES)
    assert not (set(settings.IDENTIFIER_COLUMNS) | {settings.TARGET}) & set(settings.LIVE_FEATURES)


def test_closed_auction_rejects_bids():
    s = AuctionState(1, 3, 0.5)
    s.closed = True
    with pytest.raises(ValueError):
        s.add_bid("a", 0.1)


# ---------------------------------------------------------------- simulator
def test_bid_count_scale():
    assert bid_count_scale(np.array([0.4, 0.2, 0.2, 0.2])) == 5
    assert bid_count_scale(np.array([1 / 3, 2 / 3])) == 3


def test_simulated_auction_reproduces_aggregates(real_df):
    rng = np.random.default_rng(0)
    for auction_id in real_df[settings.AUCTION_ID].drop_duplicates().sample(25, random_state=0):
        rows = real_df[real_df[settings.AUCTION_ID] == auction_id]
        bids = simulate_auction(rows, rng)
        times = [b["progress"] for b in bids]
        assert times == sorted(times) and 0 <= times[0] and times[-1] <= 1
        counts = pd.Series([b["record_id"] for b in bids]).value_counts(normalize=True)
        expected = rows.set_index(settings.RECORD_ID)["Bidding_Ratio"]
        assert np.allclose(counts.reindex(expected.index).values, expected.values, atol=1e-6)


def test_event_stream_has_no_labels_and_is_ordered(real_df):
    auctions = real_df[settings.AUCTION_ID].unique()[:4]
    events = build_event_stream(real_df, auctions)
    assert all(settings.TARGET not in e and "label" not in e for e in events)
    assert [e["time"] for e in events] == sorted(e["time"] for e in events)
    for a in auctions:
        kinds = [e["type"] for e in events if e["auction_id"] == a]
        assert kinds[0] == "open" and kinds[-1] == "close"


def test_snapshots_only_contain_bidders_who_have_bid(real_df):
    auctions = real_df[settings.AUCTION_ID].unique()[:30]
    snap = snapshot_features(real_df, auctions)
    counts = snap.groupby("snapshot").size()
    assert counts.is_monotonic_increasing
    final = snap[snap.snapshot == 1.0]
    assert len(final) == real_df[real_df[settings.AUCTION_ID].isin(auctions)].shape[0]


# ----------------------------------------------------------------- detector
@pytest.fixture
def live_bundle():
    import joblib

    if not settings.LIVE_MODEL_BUNDLE_FILE.exists():
        pytest.skip("Run `python run_pipeline.py` to train the live model.")
    return joblib.load(settings.LIVE_MODEL_BUNDLE_FILE)


def test_live_bundle_uses_live_features_only(live_bundle):
    assert list(live_bundle["features"]) == settings.LIVE_FEATURES
    assert 0 < live_bundle["threshold"] < 1


def test_detector_alerts_once_and_saves_to_backlog(live_bundle, tmp_path):
    from src.backlog.manager import BacklogManager

    manager = BacklogManager(tmp_path / "live.db")
    det = LiveDetector(live_bundle, manager=manager)
    det.handle({"type": "open", "auction_id": 1, "duration_days": 7, "starting_price_indicator": 0.99})
    alerts = []
    # A bidder who keeps outbidding themselves and dominates the auction.
    seq = ["n1", "shill", "shill", "shill", "n2", "shill", "shill", "shill"]
    for i, b in enumerate(seq):
        alerts += det.handle({"type": "bid", "auction_id": 1, "bidder_id": b, "progress": (i + 1) / 10,
                              "bidder_tendency": 0.5 if b == "shill" else 0.05})
    alerts += det.handle({"type": "close", "auction_id": 1})
    shill_alerts = [a for a in alerts if a.bidder_id == "shill"]
    assert len(shill_alerts) == 1, "a bidder is alerted at most once"
    assert shill_alerts[0].fraud_probability >= det.threshold
    assert shill_alerts[0].reasons
    entries = manager.all_entries()
    assert "shill" in set(entries["bidder_id"])
    assert set(entries["source"]) == {"live_alert"}
    assert (entries["review_status"] == "Pending Review").all()
    assert manager.statistics()["records_analysed"] == len(set(seq))  # final scores logged at close


def test_detector_rejects_unknown_auction(live_bundle):
    det = LiveDetector(live_bundle, explain=False)
    with pytest.raises(KeyError):
        det.handle({"type": "bid", "auction_id": 42, "bidder_id": "x", "progress": 0.1})
    with pytest.raises(ValueError):
        det.handle({"type": "unknown"})


def test_replay_matches_reported_stream_metrics(live_bundle, real_df):
    """Re-running the stored evaluation reproduces the saved numbers."""
    import json

    from src.training.train_live import stream_evaluation

    results = json.loads(settings.LIVE_RESULTS_FILE.read_text(encoding="utf-8"))
    split = pd.read_csv(settings.SPLIT_FILE)
    test_ids = set(split.loc[split.partition == "test", settings.RECORD_ID])
    auctions = real_df[real_df[settings.RECORD_ID].isin(test_ids)][settings.AUCTION_ID].unique()
    summary, _ = stream_evaluation(real_df, auctions, live_bundle)
    for key in ("tp", "fp", "fn"):
        assert summary[key] == results["stream"][key]


# ---------------------------------------------------------------------- API
def test_api_end_to_end(live_bundle, tmp_path):
    pytest.importorskip("httpx")
    from starlette.testclient import TestClient

    from src.backlog.manager import BacklogManager
    from src.realtime.api import create_app

    det = LiveDetector(live_bundle, manager=BacklogManager(tmp_path / "api.db"), explain=False)
    client = TestClient(create_app(det))
    assert client.get("/health").json()["status"] == "ok"
    assert client.post("/bids", json={"auction_id": 5, "bidder_id": "x", "progress": 0.1}).status_code == 404
    assert client.post("/auctions", json={"auction_id": 5, "duration_days": 3,
                                          "starting_price_indicator": 0.9}).status_code == 201
    r = client.post("/bids", json={"auction_id": 5, "bidder_id": "x", "elapsed_days": 0.3, "bidder_tendency": 0.1})
    assert r.status_code == 200 and 0 <= r.json()["risk"]["x"] <= 1
    assert client.post("/bids", json={"auction_id": 5}).status_code == 400
    assert client.get("/auctions/5").json()["bidders"][0]["bids"] == 1
    assert client.post("/auctions/5/close").status_code == 200
    assert "alerts" in client.get("/alerts").json()
