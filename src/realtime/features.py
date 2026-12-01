"""Incremental (live) feature computation for auctions in progress.

:class:`AuctionState` is the single place where live features are computed.
It is used both to build the live model's training snapshots and by the
real-time detector, so the model is trained on exactly the values it will
see in production (no training/serving skew).

Feature definitions (consistent with the UCI data, see ``simulator.py``):

* ``Bidding_Ratio``         bidder's bids / all bids in the auction so far
* ``Successive_Outbidding`` self-outbids so far (bidding while already the
                            highest bidder): 0 -> 0, 1 -> 0.5, 2 or more -> 1
* ``Early_Bidding``         time of the bidder's first bid as a share of the
                            auction duration
* ``Bidder_Tendency``       from the bidder's history (profile lookup)
* ``Starting_Price_Average``, ``Auction_Duration``  listing attributes
* ``Auction_Progress``      elapsed share of the auction duration
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from config import settings


@dataclass
class BidderActivity:
    """Running statistics for one bidder in one auction."""

    bidder_id: str
    record_id: int | None = None
    bids: int = 0
    self_outbids: int = 0
    first_bid_progress: float | None = None
    last_bid_progress: float | None = None
    bidder_tendency: float = 0.0


@dataclass
class AuctionState:
    """Live state of one auction, updated bid by bid."""

    auction_id: int
    duration_days: float
    starting_price_indicator: float
    total_bids: int = 0
    current_leader: str | None = None
    progress: float = 0.0
    closed: bool = False
    bidders: dict[str, BidderActivity] = field(default_factory=dict)

    def add_bid(self, bidder_id: str, progress: float, bidder_tendency: float = 0.0,
                record_id: int | None = None) -> None:
        """Register a bid placed at ``progress`` (0-1 share of the duration)."""
        if self.closed:
            raise ValueError(f"Auction {self.auction_id} is closed")
        progress = float(min(max(progress, 0.0), 1.0))
        act = self.bidders.get(bidder_id)
        if act is None:
            act = BidderActivity(bidder_id=bidder_id, record_id=record_id,
                                 first_bid_progress=progress, bidder_tendency=float(bidder_tendency))
            self.bidders[bidder_id] = act
        if self.current_leader == bidder_id:
            act.self_outbids += 1
        act.bids += 1
        act.last_bid_progress = progress
        self.total_bids += 1
        self.current_leader = bidder_id
        self.progress = max(self.progress, progress)

    def advance(self, progress: float) -> None:
        """Move the auction clock forward without a bid."""
        self.progress = max(self.progress, float(min(max(progress, 0.0), 1.0)))

    def feature_frame(self) -> pd.DataFrame:
        """Current live features for every bidder who has bid so far."""
        rows = []
        for act in self.bidders.values():
            rows.append({
                settings.AUCTION_ID: self.auction_id,
                settings.BIDDER_ID: act.bidder_id,
                settings.RECORD_ID: act.record_id,
                "Bidder_Tendency": act.bidder_tendency,
                "Bidding_Ratio": act.bids / self.total_bids,
                "Successive_Outbidding": min(act.self_outbids, 2) / 2,
                "Early_Bidding": act.first_bid_progress,
                "Starting_Price_Average": self.starting_price_indicator,
                "Auction_Duration": self.duration_days,
                "Auction_Progress": self.progress,
                "bids": act.bids,
                "self_outbids": act.self_outbids,
                "last_bid_progress": act.last_bid_progress,
            })
        return pd.DataFrame(rows)
