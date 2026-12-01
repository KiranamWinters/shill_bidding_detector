"""After-auction scoring of a finished live auction, and comparison with live scores.

The live model scores bidders *during* an auction from in-auction clues only.
When the auction ends, all nine UCI clues exist, so the after-auction model can
give its verdict. This module builds those nine clues from the finished
auction's :class:`AuctionState` and lines the two models up per bidder.

How the post-auction clues are computed:

* ``Bidding_Ratio``, ``Successive_Outbidding``, ``Early_Bidding``,
  ``Bidder_Tendency``, ``Starting_Price_Average``, ``Auction_Duration`` - as in
  the live features, at the end of the auction;
* ``Last_Bidding`` - time of the bidder's last bid / duration (consistent with
  the UCI data, where Last_Bidding >= Early_Bidding for every record);
* ``Auction_Bids`` - ``max(0, 1 - reference / bids)``, where ``reference`` is
  the mean bid count of the UCI auctions; this reproduces the UCI values with a
  correlation of 0.998;
* ``Winning_Ratio`` - from the bidder's history (a profile value, like
  ``Bidder_Tendency``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import settings
from src.realtime.features import AuctionState
from src.realtime.simulator import bid_count_scale


def reference_bid_count(df: pd.DataFrame) -> float:
    """Mean number of bids per auction in the UCI data (recovered from Bidding_Ratio)."""
    counts = df.groupby(settings.AUCTION_ID)["Bidding_Ratio"].apply(lambda r: bid_count_scale(r.to_numpy()))
    return float(counts.mean())


def after_auction_frame(state: AuctionState, winning_ratio: dict[str, float], reference_bids: float) -> pd.DataFrame:
    """The nine UCI behavioural clues for every bidder of a finished auction."""
    auction_bids = max(0.0, 1 - reference_bids / state.total_bids) if state.total_bids else 0.0
    rows = []
    for act in state.bidders.values():
        rows.append({
            settings.BIDDER_ID: act.bidder_id,
            "Bidder_Tendency": act.bidder_tendency,
            "Bidding_Ratio": act.bids / state.total_bids,
            "Successive_Outbidding": min(act.self_outbids, 2) / 2,
            "Last_Bidding": act.last_bid_progress,
            "Auction_Bids": auction_bids,
            "Starting_Price_Average": state.starting_price_indicator,
            "Early_Bidding": act.first_bid_progress,
            "Winning_Ratio": float(winning_ratio.get(act.bidder_id, 0.0)),
            "Auction_Duration": state.duration_days,
        })
    return pd.DataFrame(rows)


def compare(live_detector, auction_id: int, after_bundle: dict | None, after_features: pd.DataFrame | None) -> pd.DataFrame:
    """Per-bidder table of live (during) vs after-auction probabilities.

    ``after_features`` holds one row per bidder with the after-auction model's
    features (``None`` while the auction is still running).
    """
    hist = pd.DataFrame(live_detector.history)
    hist = hist[hist[settings.AUCTION_ID] == auction_id] if not hist.empty else hist
    alerts = {a.bidder_id: a for a in live_detector.alerts if a.auction_id == auction_id}
    state = live_detector.auctions[auction_id]
    rows = []
    for bidder in state.bidders:
        h = hist[hist[settings.BIDDER_ID] == bidder] if not hist.empty else hist
        a = alerts.get(bidder)
        rows.append({
            settings.BIDDER_ID: bidder,
            "live_now": float(live_detector.risk.get((auction_id, bidder), 0.0)),
            "live_peak": float(h["fraud_probability"].max()) if len(h) else 0.0,
            "live_flag": a is not None,
            "live_alert_at": float(a.auction_progress) if a else np.nan,
        })
    out = pd.DataFrame(rows)
    if after_bundle is not None and after_features is not None and len(after_features):
        feats = list(after_bundle["features"])
        probs = after_bundle["pipeline"].predict_proba(after_features[feats])[:, 1]
        after = pd.DataFrame({settings.BIDDER_ID: after_features[settings.BIDDER_ID].values, "after_prob": probs})
        out = out.merge(after, on=settings.BIDDER_ID, how="left")
        out["after_flag"] = out["after_prob"] >= float(after_bundle["threshold"])
        out["agreement"] = np.select(
            [out.live_flag & out.after_flag, out.live_flag & ~out.after_flag, ~out.live_flag & out.after_flag],
            ["both flag", "live model only", "after-auction model only"], "neither flags")
    return out.sort_values("live_peak", ascending=False).reset_index(drop=True)
