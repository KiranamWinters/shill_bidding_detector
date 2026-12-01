"""Bid-log replay and the live model trained on the synthetic (made-up) data."""

from __future__ import annotations

import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
import pytest

from config import settings
from src.data.synthetic import generate
from src.realtime.bidlog import events_from_bid_log, snapshots_from_bid_log


@pytest.fixture(scope="module")
def small():
    return generate(n_rows=400, seed=5)


def test_final_snapshot_reproduces_records_exactly(small):
    records, bids = small
    snap = snapshots_from_bid_log(records, bids, records[settings.AUCTION_ID].unique(), progress_points=[1.0])
    merged = snap.merge(records, on=settings.RECORD_ID, suffixes=("_live", ""))
    assert len(merged) == len(records)
    for col in ("Bidding_Ratio", "Successive_Outbidding", "Early_Bidding"):
        assert np.allclose(merged[f"{col}_live"], merged[col], atol=1e-5), col
    assert (merged[f"{settings.TARGET}_live"] == merged[settings.TARGET]).all()


def test_events_are_ordered_label_free_and_restaggered(small):
    records, bids = small
    auctions = records[settings.AUCTION_ID].unique()[:4]
    events = events_from_bid_log(records, bids, auctions, restagger_days=0.5)
    assert [e["time"] for e in events] == sorted(e["time"] for e in events)
    assert all(settings.TARGET not in e for e in events)
    opens = sorted(e["time"] for e in events if e["type"] == "open")
    assert opens == [0.0, 0.5, 1.0, 1.5]
    assert sum(e["type"] == "bid" for e in events) == bids[bids[settings.AUCTION_ID].isin(auctions)].shape[0]


@pytest.fixture
def sim_live():
    from src.training.train_live_synthetic import LIVE_MODEL_FILE, LIVE_RESULTS_FILE

    if not LIVE_MODEL_FILE.exists():
        pytest.skip("Run `python train_synthetic_model.py` to train the simulated live model.")
    return joblib.load(LIVE_MODEL_FILE), json.loads(LIVE_RESULTS_FILE.read_text(encoding="utf-8"))


def test_simulated_live_model_is_separate_and_live_only(sim_live):
    bundle, _ = sim_live
    assert bundle["model_version"].startswith("live-sim-")
    assert list(bundle["features"]) == settings.LIVE_FEATURES
    assert bundle["trained_on"].startswith("synthetic")
    real = joblib.load(settings.LIVE_MODEL_BUNDLE_FILE)
    assert real["model_version"] != bundle["model_version"]


def test_simulated_replay_reproduces_reported_numbers(sim_live):
    from src.training.synthetic_experiment import load_synthetic
    from src.training.train_live import stream_evaluation
    from src.training.train_live_synthetic import load_split_and_bids

    bundle, results = sim_live
    records = load_synthetic()
    _, test, bids = load_split_and_bids(records)
    summary, _ = stream_evaluation(records, test[settings.AUCTION_ID].unique(), bundle,
                                   events_fn=lambda ids, seed: events_from_bid_log(records, bids, ids))
    for key in ("tp", "fp", "fn"):
        assert summary[key] == results["stream"][key]


def test_simulated_alerts_are_labelled_in_backlog(sim_live, small, tmp_path):
    from src.backlog.manager import BacklogManager
    from src.realtime.engine import LiveDetector
    from src.realtime.simulator import profile_lookup_from

    bundle, _ = sim_live
    records, bids = small
    shill_auctions = records.loc[records[settings.TARGET] == 1, settings.AUCTION_ID].unique()[:5]
    manager = BacklogManager(tmp_path / "sim.db")
    det = LiveDetector(bundle, profile_lookup=profile_lookup_from(records), manager=manager,
                       explain=False, source_tag="simulated_live")
    for e in events_from_bid_log(records, bids, shill_auctions, restagger_days=0.3):
        det.handle(e)
    assert set(manager.all_entries()["source"]) <= {"simulated_live_alert"}
    with sqlite3.connect(tmp_path / "sim.db") as conn:
        log_sources = set(pd.read_sql_query("SELECT DISTINCT source FROM prediction_log", conn)["source"])
    assert log_sources == {"simulated_live_final"}


def test_live_page_renders_with_simulated_source(sim_live, tmp_path):
    from streamlit.testing.v1 import AppTest

    script = f"""
import sys
sys.path.insert(0, {str(settings.PROJECT_ROOT)!r})
from pathlib import Path
from config import settings
settings.BACKLOG_DB_FILE = Path({str(tmp_path / 'page.db')!r})
from dashboard import live
live.render()
"""
    at = AppTest.from_string(script, default_timeout=180)
    at.session_state["live_source"] = "simulated"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Made-up data" in w.value for w in at.warning)
    [b for b in at.button if b.label == "Step"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]


def test_simulator_page_dataset_auction(sim_live, tmp_path):
    from streamlit.testing.v1 import AppTest

    script = f"""
import sys
sys.path.insert(0, {str(settings.PROJECT_ROOT)!r})
from pathlib import Path
from config import settings
settings.BACKLOG_DB_FILE = Path({str(tmp_path / 'sim.db')!r})
from dashboard import simulator
simulator.render()
"""
    at = AppTest.from_string(script, default_timeout=180)
    at.run()
    at.selectbox[0].set_value("dataset").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("made-up dataset" in c.value for c in at.caption)
    [b for b in at.button if b.label == "Next bid"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]


def test_simulator_comparison_with_dataset_auction(sim_live, tmp_path):
    from streamlit.testing.v1 import AppTest

    script = f"""
import sys
sys.path.insert(0, {str(settings.PROJECT_ROOT)!r})
from pathlib import Path
from config import settings
settings.BACKLOG_DB_FILE = Path({str(tmp_path / 'ds.db')!r})
from dashboard import simulator
simulator.render()
"""
    at = AppTest.from_string(script, default_timeout=180)
    at.run()
    at.selectbox[0].set_value("dataset").run()
    [b for b in at.button if b.label == "Skip to end"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("agree on" in c.value for c in at.caption)
