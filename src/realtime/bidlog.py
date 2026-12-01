"""Live events and training snapshots from a recorded bid log.

The UCI data has no individual bids, so its live streams are reconstructed
(:mod:`src.realtime.simulator`). The synthetic (made-up) dataset ships with its
full bid log (``data/synthetic/synthetic_bids.csv``), so its auctions can be
replayed exactly as they were bid. Features are computed by the same
:class:`AuctionState` the real-time detector uses.
"""

from __future__ import annotations

import pandas as pd

from config import settings
from src.realtime.features import AuctionState


def _listing(records: pd.DataFrame) -> pd.DataFrame:
    return records.groupby(settings.AUCTION_ID)[["Auction_Duration", "Starting_Price_Average"]].first()


def events_from_bid_log(records: pd.DataFrame, bids: pd.DataFrame, auction_ids,
                        restagger_days: float | None = None) -> list[dict]:
    """Open/bid/close events for the given auctions, in time order.

    Args:
        records: bidder-in-auction rows (listing attributes per auction).
        bids: bid log with ``Auction_ID``, ``Bidder_ID``, ``progress``, ``time_days``, ``amount``.
        restagger_days: if set, auction *i* starts at ``i * restagger_days``
            (for demos); otherwise the recorded times are used.
    Labels are not included.
    """
    listing = _listing(records)
    events = []
    for i, auction_id in enumerate(auction_ids):
        log = bids[bids[settings.AUCTION_ID] == auction_id].sort_values("progress")
        duration = float(listing.loc[auction_id, "Auction_Duration"])
        start = i * restagger_days if restagger_days is not None else float(
            log["time_days"].iloc[0] - log["progress"].iloc[0] * duration)
        events.append({"type": "open", "time": start, "auction_id": int(auction_id), "duration_days": duration,
                       "starting_price_indicator": float(listing.loc[auction_id, "Starting_Price_Average"])})
        for n, b in enumerate(log.itertuples(index=False), 1):
            events.append({"type": "bid", "time": start + b.progress * duration, "auction_id": int(auction_id),
                           "bidder_id": str(getattr(b, settings.BIDDER_ID)), "progress": float(b.progress),
                           "bid_no": n, "amount": float(b.amount)})
        events.append({"type": "close", "time": start + duration, "auction_id": int(auction_id)})
    order = {"open": 0, "bid": 1, "close": 2}
    events.sort(key=lambda e: (e["time"], order[e["type"]]))
    return events


def snapshots_from_bid_log(records: pd.DataFrame, bids: pd.DataFrame, auction_ids,
                           progress_points=settings.SNAPSHOT_PROGRESS) -> pd.DataFrame:
    """Live features of every bidder at several points of each recorded auction."""
    listing = _listing(records)
    tendency = records.set_index([settings.AUCTION_ID, settings.BIDDER_ID])["Bidder_Tendency"]
    labels = records.set_index([settings.AUCTION_ID, settings.BIDDER_ID])[settings.TARGET]
    record_ids = records.set_index([settings.AUCTION_ID, settings.BIDDER_ID])[settings.RECORD_ID]
    frames = []
    for auction_id in auction_ids:
        log = bids[bids[settings.AUCTION_ID] == auction_id].sort_values("progress")
        state = AuctionState(int(auction_id), float(listing.loc[auction_id, "Auction_Duration"]),
                             float(listing.loc[auction_id, "Starting_Price_Average"]))
        rows = list(log.itertuples(index=False))
        i = 0
        for p in progress_points:
            while i < len(rows) and rows[i].progress <= p + 1e-12:
                bidder = str(getattr(rows[i], settings.BIDDER_ID))
                state.add_bid(bidder, float(rows[i].progress), float(tendency[(auction_id, bidder)]),
                              int(record_ids[(auction_id, bidder)]))
                i += 1
            state.advance(p)
            if state.bidders:
                snap = state.feature_frame()
                snap["snapshot"] = p
                frames.append(snap)
    out = pd.concat(frames, ignore_index=True)
    out[settings.TARGET] = [int(labels[(a, b)]) for a, b in zip(out[settings.AUCTION_ID], out[settings.BIDDER_ID])]
    return out
