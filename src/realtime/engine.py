"""Real-time shill-bidding detector.

:class:`LiveDetector` consumes auction events one at a time (``open``,
``bid``, ``close``), keeps per-auction state, re-scores every bidder of an
auction after each bid with the live model and raises an :class:`Alert` the
first time a bidder's fraud probability reaches the decision threshold.
Alerts can be written straight to the fraud backlog for investigation.

The detector never sees labels: events contain only what an auction platform
would know at that moment.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from config import settings
from src.explainability.explain import ModelExplainer
from src.realtime.features import AuctionState
from src.utils.logging_config import get_logger

logger = get_logger("realtime.engine")


@dataclass
class Alert:
    """A bidder whose live fraud probability crossed the threshold."""

    auction_id: int
    bidder_id: str
    record_id: int | None
    fraud_probability: float
    auction_progress: float
    sim_time: float
    bid_count: int
    reasons: list[str] = field(default_factory=list)
    backlog_id: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class LiveDetector:
    """Stateful event processor for live early-warning detection.

    Args:
        bundle: live model bundle (see ``src/training/train_live.py``).
        profile_lookup: ``f(auction_id, bidder_id) -> Bidder_Tendency`` from
            bidder history; a ``bidder_tendency`` field in a bid event takes
            precedence.
        manager: optional :class:`~src.backlog.manager.BacklogManager`; alerts
            and final scores are saved to it when given.
        explain: attach the top contributing behaviours to each alert.
        source_tag: prefix for the backlog ``source`` of alerts (``<tag>_alert``)
            and final scores (``<tag>_final``), e.g. to keep simulated auctions
            apart from real ones.
    """

    def __init__(self, bundle: dict, profile_lookup=None, manager=None, explain: bool = True,
                 source_tag: str = "live"):
        self.bundle = bundle
        self.pipeline = bundle["pipeline"]
        self.features = list(bundle["features"])
        self.threshold = float(bundle["threshold"])
        self.profile_lookup = profile_lookup
        self.manager = manager
        self.explainer = ModelExplainer(bundle) if explain else None
        self.source_tag = source_tag
        self.auctions: dict[int, AuctionState] = {}
        self.risk: dict[tuple[int, str], float] = {}
        self.history: list[dict] = []
        self.alerts: list[Alert] = []
        self._alerted: set[tuple[int, str]] = set()
        self.latencies_ms: list[float] = []
        self.events_processed = 0
        self.last_bid: dict | None = None
        self._last_probs = np.array([])

    # ------------------------------------------------------------------ events
    def handle(self, event: dict) -> list[Alert]:
        """Process one event and return any new alerts."""
        kind = event.get("type")
        self.events_processed += 1
        if kind == "open":
            self._open(event)
            return []
        if kind == "bid":
            start = time.perf_counter()
            alerts = self._bid(event)
            self.latencies_ms.append((time.perf_counter() - start) * 1000)
            return alerts
        if kind == "close":
            return self._close(event)
        raise ValueError(f"Unknown event type: {kind!r}")

    def _open(self, e: dict) -> None:
        auction_id = int(e["auction_id"])
        if auction_id in self.auctions:
            raise ValueError(f"Auction {auction_id} is already open")
        self.auctions[auction_id] = AuctionState(
            auction_id, float(e["duration_days"]), float(e["starting_price_indicator"]))

    def _state(self, auction_id: int) -> AuctionState:
        try:
            return self.auctions[int(auction_id)]
        except KeyError:
            raise KeyError(f"Auction {auction_id} has not been opened") from None

    def _bid(self, e: dict) -> list[Alert]:
        state = self._state(e["auction_id"])
        bidder = str(e["bidder_id"])
        tendency = e.get("bidder_tendency")
        if tendency is None:
            tendency = self.profile_lookup(state.auction_id, bidder) if self.profile_lookup else 0.0
        state.add_bid(bidder, float(e["progress"]), float(tendency), e.get("record_id"))
        self.last_bid = {**e, "bidder_id": bidder}
        return self._score(state, float(e.get("time", state.progress)))

    def _close(self, e: dict) -> list[Alert]:
        state = self._state(e["auction_id"])
        state.advance(1.0)
        alerts = self._score(state, float(e.get("time", 1.0))) if state.bidders else []
        state.closed = True
        if self.manager is not None and state.bidders:
            self.manager.log_predictions(self._prediction_frame(state.feature_frame(), self._last_probs),
                                         source=f"{self.source_tag}_final")
        return alerts

    # ----------------------------------------------------------------- scoring
    def _score(self, state: AuctionState, sim_time: float) -> list[Alert]:
        frame = state.feature_frame()
        probs = self.pipeline.predict_proba(frame[self.features])[:, 1]
        self._last_probs = probs
        new_alerts = []
        for i, row in frame.iterrows():
            key = (state.auction_id, row[settings.BIDDER_ID])
            self.risk[key] = float(probs[i])
            self.history.append({"sim_time": sim_time, settings.AUCTION_ID: state.auction_id,
                                 settings.BIDDER_ID: row[settings.BIDDER_ID],
                                 "progress": state.progress, "fraud_probability": float(probs[i])})
            if probs[i] >= self.threshold and key not in self._alerted:
                self._alerted.add(key)
                new_alerts.append(self._raise_alert(frame.loc[[i]], float(probs[i]), state, sim_time))
        return new_alerts

    def _raise_alert(self, row: pd.DataFrame, prob: float, state: AuctionState, sim_time: float) -> Alert:
        r = row.iloc[0]
        reasons, top = [], []
        if self.explainer is not None:
            exp = self.explainer.explain_record(row)
            top = exp["contributions"].query("contribution > 0").head(3)["feature"].tolist()
            reasons = exp["narrative"][: max(1, len(top))]
        record_id = None if pd.isna(r[settings.RECORD_ID]) else int(r[settings.RECORD_ID])
        alert = Alert(state.auction_id, r[settings.BIDDER_ID], record_id, prob,
                      float(state.progress), sim_time, int(r["bids"]), reasons)
        if self.manager is not None:
            pred = self._prediction_frame(row, np.array([prob]))
            ids = self.manager.add_flagged(pred, features=row[self.features],
                                           explanations={row.index[0]: top}, source=f"{self.source_tag}_alert")
            alert.backlog_id = ids[0] if ids else None
        self.alerts.append(alert)
        logger.info("ALERT auction=%s bidder=%s p=%.3f at %.0f%% of auction",
                    state.auction_id, alert.bidder_id, prob, state.progress * 100)
        return alert

    def _prediction_frame(self, frame: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
        pred = (probs >= self.threshold).astype(int)
        return pd.DataFrame({
            settings.RECORD_ID: frame[settings.RECORD_ID].values,
            settings.AUCTION_ID: frame[settings.AUCTION_ID].values,
            settings.BIDDER_ID: frame[settings.BIDDER_ID].values,
            "fraud_probability": np.round(probs, 6),
            "predicted_class": pred,
            "prediction": np.where(pred == 1, settings.CLASS_NAMES[1], settings.CLASS_NAMES[0]),
            "threshold": self.threshold,
            "model_version": self.bundle["model_version"],
        }, index=frame.index)

    # ----------------------------------------------------------------- queries
    def live_table(self) -> pd.DataFrame:
        """Current risk of every bidder in every auction seen so far."""
        rows = []
        for state in self.auctions.values():
            for act in state.bidders.values():
                key = (state.auction_id, act.bidder_id)
                rows.append({
                    settings.AUCTION_ID: state.auction_id, settings.BIDDER_ID: act.bidder_id,
                    "status": "closed" if state.closed else "live",
                    "progress": state.progress, "bids": act.bids, "self_outbids": act.self_outbids,
                    "fraud_probability": self.risk.get(key, 0.0), "alerted": key in self._alerted,
                })
        return pd.DataFrame(rows)

    def stats(self) -> dict:
        lat = np.array(self.latencies_ms) if self.latencies_ms else np.array([0.0])
        return {
            "events": self.events_processed,
            "bids": len(self.latencies_ms),
            "auctions_open": sum(not s.closed for s in self.auctions.values()),
            "auctions_closed": sum(s.closed for s in self.auctions.values()),
            "alerts": len(self.alerts),
            "latency_ms_mean": float(lat.mean()),
            "latency_ms_p95": float(np.percentile(lat, 95)),
        }
