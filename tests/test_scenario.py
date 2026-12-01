"""Demo auction scenarios: generation and detector behaviour."""

from __future__ import annotations

import pytest

from config import settings
from src.realtime.engine import LiveDetector
from src.realtime.scenario import SCENARIOS, generate_bids, roles


def test_bids_are_ordered_and_prices_rise():
    for sc in SCENARIOS.values():
        bids = generate_bids(sc, seed=3)
        assert bids, sc.key
        assert [b["progress"] for b in bids] == sorted(b["progress"] for b in bids)
        amounts = [b["amount"] for b in bids]
        assert amounts == sorted(amounts) and amounts[0] > sc.starting_price
        assert {b["bidder_id"] for b in bids} <= set(roles(sc))


def test_generation_is_reproducible():
    sc = SCENARIOS["shill"]
    assert generate_bids(sc, seed=5) == generate_bids(sc, seed=5)


def test_genuine_bidders_never_outbid_themselves():
    sc = SCENARIOS["clean"]
    bids = generate_bids(sc, seed=1)
    for prev, cur in zip(bids, bids[1:]):
        assert prev["bidder_id"] != cur["bidder_id"]


@pytest.fixture
def live_bundle():
    import joblib

    if not settings.LIVE_MODEL_BUNDLE_FILE.exists():
        pytest.skip("Run `python run_pipeline.py` to train the live model.")
    return joblib.load(settings.LIVE_MODEL_BUNDLE_FILE)


def _run(bundle, sc, seed):
    det = LiveDetector(bundle, explain=False)
    det.handle({"type": "open", "auction_id": 1, "duration_days": sc.duration_days,
                "starting_price_indicator": sc.starting_price_indicator})
    for b in generate_bids(sc, seed):
        det.handle({"type": "bid", "auction_id": 1, **b})
    det.handle({"type": "close", "auction_id": 1})
    return {a.bidder_id for a in det.alerts}


@pytest.mark.parametrize("seed", range(5))
def test_demo_detects_shill_without_false_alarms(live_bundle, seed):
    sc = SCENARIOS["shill"]
    flagged = _run(live_bundle, sc, seed)
    assert flagged == {b for b, r in roles(sc).items() if r == "shill"}


@pytest.mark.parametrize("seed", range(5))
def test_clean_auction_raises_no_alert(live_bundle, seed):
    assert _run(live_bundle, SCENARIOS["clean"], seed) == set()


# ------------------------------------------------------------ randomised auctions
from src.realtime.scenario import SHILL_COUNTS, randomise  # noqa: E402


@pytest.mark.parametrize("kind", list(SHILL_COUNTS))
def test_random_auctions_have_the_right_cast(kind):
    for seed in range(10):
        sc = randomise(kind, seed)
        r = roles(sc)
        assert sum(v == "shill" for v in r.values()) == SHILL_COUNTS[kind]
        assert 3 <= sum(v != "shill" for v in r.values()) <= 5
        assert len(set(r)) == len(r)


def test_random_auctions_differ_each_time():
    names = [tuple(roles(randomise("shill", seed))) for seed in range(20)]
    shills = {next(b for b, v in roles(randomise("shill", seed)).items() if v == "shill") for seed in range(20)}
    positions = {[b.role for b in randomise("shill", seed).bidders].index("shill") for seed in range(20)}
    assert len(set(names)) == 20 and len(shills) == 20
    assert len(positions) >= 3, "the shill should not always sit in the same place"
    assert randomise("shill", 4) == randomise("shill", 4)


def test_random_clean_auctions_raise_no_alarm(live_bundle):
    for seed in range(15):
        sc = randomise("clean", seed)
        det = LiveDetector(live_bundle, explain=False)
        det.handle({"type": "open", "auction_id": 1, "duration_days": sc.duration_days,
                    "starting_price_indicator": sc.starting_price_indicator})
        for b in generate_bids(sc, seed):
            det.handle({"type": "bid", "auction_id": 1, **b})
        assert not det.alerts, seed


def test_random_shill_auctions_are_mostly_caught(live_bundle):
    caught = 0
    for seed in range(20):
        sc = randomise("shill", seed)
        det = LiveDetector(live_bundle, explain=False)
        det.handle({"type": "open", "auction_id": 1, "duration_days": sc.duration_days,
                    "starting_price_indicator": sc.starting_price_indicator})
        for b in generate_bids(sc, seed):
            det.handle({"type": "bid", "auction_id": 1, **b})
        flagged = {a.bidder_id for a in det.alerts}
        r = roles(sc)
        assert all(r[b] == "shill" for b in flagged), "no genuine bidder should be flagged"
        caught += any(r[b] == "shill" for b in flagged)
    assert caught >= 14
