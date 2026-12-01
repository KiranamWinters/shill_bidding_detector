"""Replay UCI auctions as streams of individual bids.

The UCI dataset stores one aggregated row per bidder per auction, not the
individual bids. This module reconstructs a plausible bid sequence for each
auction that reproduces the published aggregates. The reconstruction rests on
properties verified in the data:

* ``Bidding_Ratio`` sums to exactly 1 within every auction, i.e. it is the
  bidder's share of the auction's bids. The smallest N for which every ratio
  times N is an integer gives the auction's bid count and each bidder's bids.
* ``Last_Bidding >= Early_Bidding`` in every record, and they are equal for
  almost all single-bid bidders, so they are treated as the times of the
  bidder's last and first bid (as a share of the auction duration).
* ``Successive_Outbidding`` in {0, 0.5, 1} is reproduced as 0, 1 or 2
  self-outbids (consecutive bids by the same bidder).

The sequence is built greedily from the desired bid times while avoiding
unintended consecutive bids by the same bidder, then made monotone in time
with isotonic regression. :func:`reconstruction_fidelity` measures how closely
the replayed stream reproduces the original values.

The stream is a **simulation** for demonstrating and evaluating real-time
detection; a production system would consume a platform's live bid feed.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from config import settings
from src.realtime.features import AuctionState

SO_TO_SELF_OUTBIDS = {0.0: 0, 0.5: 1, 1.0: 2}


def bid_count_scale(ratios: np.ndarray, max_n: int = 500) -> int:
    """Smallest N such that every ratio * N is (close to) an integer."""
    for n in range(1, max_n + 1):
        if np.allclose(ratios * n, np.round(ratios * n), atol=1e-3):
            return n
    return int(round(1 / ratios.min()))


def simulate_auction(rows: pd.DataFrame, rng: np.random.Generator) -> list[dict]:
    """Reconstruct the ordered bids of one auction.

    Args:
        rows: all dataset records of a single auction.
        rng: random generator (controls tie-breaking and bid amounts).

    Returns:
        Bids ordered in time: ``{record_id, bidder_id, progress, bid_no, amount}``.
        Labels are deliberately not included.
    """
    n_total = bid_count_scale(rows["Bidding_Ratio"].to_numpy())
    blocks = []  # (desired_time, bidder_key, [desired times of the block's bids])
    for r in rows.itertuples(index=False):
        n_bids = max(1, int(round(r.Bidding_Ratio * n_total)))
        desired = (np.full(1, r.Early_Bidding) if n_bids == 1
                   else np.linspace(r.Early_Bidding, r.Last_Bidding, n_bids))
        k = min(SO_TO_SELF_OUTBIDS.get(float(r.Successive_Outbidding), 0), n_bids - 1)
        start = int(rng.integers(0, n_bids - k)) if k else -1
        j = 0
        key = (r.Record_ID, r.Bidder_ID)
        while j < n_bids:
            size = k + 1 if j == start else 1
            blocks.append((float(desired[j]), key, desired[j:j + size].tolist()))
            j += size

    # Greedy ordering by desired time; avoid placing two blocks of the same
    # bidder next to each other (which would create unintended self-outbids).
    # A bidder holding more than half of the remaining blocks must be placed
    # now, otherwise back-to-back blocks become unavoidable later.
    blocks.sort(key=lambda b: (b[0], rng.random()))
    sequence, last = [], None
    while blocks:
        counts = Counter(b[1] for b in blocks)
        forced = [k for k, c in counts.items() if k != last and c > len(blocks) - c]
        if forced:
            idx = next(i for i, b in enumerate(blocks) if b[1] == forced[0])
        else:
            idx = next((i for i, b in enumerate(blocks) if b[1] != last), 0)
        _, key, times = blocks.pop(idx)
        sequence.extend((key, t) for t in times)
        last = key

    desired_times = np.array([t for _, t in sequence])
    times = IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(np.arange(len(sequence)), desired_times)
    for i in range(1, len(times)):  # strictly increasing timestamps
        times[i] = max(times[i], times[i - 1] + 1e-6)

    price = 100.0
    bids = []
    for i, ((record_id, bidder_id), t) in enumerate(zip([k for k, _ in sequence], times)):
        price *= 1 + rng.uniform(0.01, 0.05)
        bids.append({"record_id": int(record_id), "bidder_id": str(bidder_id),
                     "progress": float(min(t, 1.0)), "bid_no": i + 1, "amount": round(price, 2)})
    return bids


def build_event_stream(df: pd.DataFrame, auction_ids, seed: int = settings.SIMULATION_SEED,
                       stagger_days: float = 0.35) -> list[dict]:
    """Interleave several auctions on one simulated clock.

    Auctions start ``stagger_days`` apart so several run concurrently. Each
    auction yields an ``open`` event, its ``bid`` events and a ``close`` event,
    all with an absolute simulated time in days. Labels are not included.
    """
    rng = np.random.default_rng(seed)
    events = []
    for i, auction_id in enumerate(auction_ids):
        rows = df[df[settings.AUCTION_ID] == auction_id]
        start = i * stagger_days
        duration = float(rows["Auction_Duration"].iloc[0])
        events.append({"type": "open", "time": start, "auction_id": int(auction_id),
                       "duration_days": duration,
                       "starting_price_indicator": float(rows["Starting_Price_Average"].iloc[0])})
        for bid in simulate_auction(rows, rng):
            events.append({"type": "bid", "time": start + bid["progress"] * duration,
                           "auction_id": int(auction_id), **bid})
        events.append({"type": "close", "time": start + duration, "auction_id": int(auction_id)})
    order = {"open": 0, "bid": 1, "close": 2}
    events.sort(key=lambda e: (e["time"], order[e["type"]]))
    return events


def profile_lookup_from(df: pd.DataFrame):
    """Bidder-history lookup used by the simulation.

    Masked bidder IDs are not unique across the dataset, so the bidder's
    historical ``Bidder_Tendency`` is looked up per (auction, bidder) pair.
    A production system would query a bidder-history store instead.
    """
    table = {(int(a), str(b)): float(t) for a, b, t in
             df[[settings.AUCTION_ID, settings.BIDDER_ID, "Bidder_Tendency"]].itertuples(index=False)}
    return lambda auction_id, bidder_id: table.get((int(auction_id), str(bidder_id)), 0.0)


def snapshot_features(df: pd.DataFrame, auction_ids, progress_points=settings.SNAPSHOT_PROGRESS,
                      seed: int = settings.SIMULATION_SEED) -> pd.DataFrame:
    """Live features of every bidder at several points of each auction.

    Used to train and evaluate the live model. Rows carry the target label of
    the bidder's record (joined from ``df``) and the snapshot progress.
    """
    rng = np.random.default_rng(seed)
    lookup = profile_lookup_from(df)
    labels = df.set_index(settings.RECORD_ID)[settings.TARGET]
    frames = []
    for auction_id in auction_ids:
        rows = df[df[settings.AUCTION_ID] == auction_id]
        bids = simulate_auction(rows, rng)
        state = AuctionState(int(auction_id), float(rows["Auction_Duration"].iloc[0]),
                             float(rows["Starting_Price_Average"].iloc[0]))
        i = 0
        for p in progress_points:
            while i < len(bids) and bids[i]["progress"] <= p + 1e-12:
                b = bids[i]
                state.add_bid(b["bidder_id"], b["progress"], lookup(auction_id, b["bidder_id"]), b["record_id"])
                i += 1
            state.advance(p)
            if state.bidders:
                snap = state.feature_frame()
                snap["snapshot"] = p
                frames.append(snap)
    out = pd.concat(frames, ignore_index=True)
    out[settings.TARGET] = out[settings.RECORD_ID].map(labels).astype(int)
    return out


def reconstruction_fidelity(df: pd.DataFrame, auction_ids, seed: int = settings.SIMULATION_SEED) -> dict:
    """Compare end-of-auction replayed features with the original UCI values."""
    snaps = snapshot_features(df, auction_ids, progress_points=[1.0], seed=seed)
    merged = snaps.merge(df[[settings.RECORD_ID, "Bidding_Ratio", "Successive_Outbidding",
                             "Early_Bidding", "Last_Bidding"]],
                         on=settings.RECORD_ID, suffixes=("_live", "_uci"))
    return {
        "records": int(len(merged)),
        "bidding_ratio_exact": float(np.isclose(merged.Bidding_Ratio_live, merged.Bidding_Ratio_uci, atol=1e-6).mean()),
        "successive_outbidding_exact": float(np.isclose(merged.Successive_Outbidding_live,
                                                        merged.Successive_Outbidding_uci).mean()),
        "early_bidding_mae": float(np.abs(merged.Early_Bidding_live - merged.Early_Bidding_uci).mean()),
        "last_bidding_mae": float(np.abs(merged.last_bid_progress - merged.Last_Bidding).mean()),
    }
