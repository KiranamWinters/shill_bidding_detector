"""Scripted auction scenarios for live demonstrations.

Unlike :mod:`src.realtime.simulator`, which replays reconstructed UCI
auctions, this module generates *new* auctions from simple behaviour models so
a presenter can show the detector on a story the audience can follow:

* ``genuine`` - bids only when outbid, raises the price by a normal step,
  active through most of the auction;
* ``sniper``  - a genuine buyer who bids once, right before the end;
* ``shill``   - starts early, bids often in small steps, keeps outbidding
  itself while already winning, and goes quiet near the end to avoid winning
  (the behaviours described for shill bidders in the UCI documentation).

Roles are known to the scenario only; the detector never sees them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class BidderSpec:
    """A participant in a demo auction."""

    name: str
    role: str                 # "genuine", "sniper" or "shill" (hidden from the detector)
    tendency: float           # Bidder_Tendency from the bidder's history
    active_from: float = 0.1  # share of the auction when the bidder starts
    active_to: float = 0.95   # share of the auction after which the bidder stops
    eagerness: float = 0.35   # chance of acting at each tick while active
    self_outbid: float = 0.45  # shills: chance of bidding again while already winning
    winning_ratio: float = 0.0  # Winning_Ratio from history (UCI encoding: high for shills, who rarely win)


@dataclass
class Scenario:
    """A demo auction: listing details plus its participants."""

    key: str
    title: str
    description: str
    item: str
    duration_days: float
    starting_price: float
    starting_price_indicator: float  # UCI-style Starting_Price_Average value
    bidders: list[BidderSpec] = field(default_factory=list)


SCENARIOS: dict[str, Scenario] = {
    "shill": Scenario(
        "shill", "Auction with a shill bidder",
        "Three genuine buyers compete for a phone. One extra account, run by the seller, "
        "keeps bidding in small steps and outbidding itself.",
        "Smartphone (demo listing)", 7, 100.0, 0.99,
        [
            BidderSpec("anna_k", "genuine", 0.05, 0.01, 0.95, 0.45),
            BidderSpec("ben_92", "genuine", 0.08, 0.03, 0.95, 0.40),
            BidderSpec("chris.t", "sniper", 0.04, 0.96, 0.99, 1.0),
            BidderSpec("deal_hunter7", "shill", 0.55, 0.12, 0.82, 0.60, winning_ratio=0.9),
        ],
    ),
    "clean": Scenario(
        "clean", "Normal auction (no shill)",
        "Four genuine buyers compete fairly. A good detector should stay quiet.",
        "Smartphone (demo listing)", 7, 100.0, 0.99,
        [
            BidderSpec("anna_k", "genuine", 0.05, 0.10, 0.95, 0.30),
            BidderSpec("ben_92", "genuine", 0.08, 0.20, 0.95, 0.30),
            BidderSpec("dana_r", "genuine", 0.06, 0.35, 0.95, 0.25),
            BidderSpec("chris.t", "sniper", 0.04, 0.96, 0.99, 1.0),
        ],
    ),
    "two_shills": Scenario(
        "two_shills", "Two colluding shill bidders",
        "The seller uses two fake accounts that take turns pushing the price up.",
        "Smartphone (demo listing)", 5, 100.0, 0.99,
        [
            BidderSpec("anna_k", "genuine", 0.05, 0.01, 0.95, 0.45),
            BidderSpec("ben_92", "genuine", 0.08, 0.04, 0.95, 0.40),
            BidderSpec("fan_of_tech", "shill", 0.50, 0.10, 0.80, 0.55, winning_ratio=0.88),
            BidderSpec("quickbuy_22", "shill", 0.45, 0.18, 0.85, 0.55, winning_ratio=0.92),
        ],
    ),
}


def generate_bids(scenario: Scenario, seed: int = 0, ticks: int = 60) -> list[dict]:
    """Simulate the auction and return its bids in time order.

    Each bid is ``{"bidder_id", "progress", "amount", "bidder_tendency"}``.
    The auction clock is divided into ``ticks`` steps; at each step every
    active bidder may act according to its role.
    """
    rng = np.random.default_rng(seed)
    price, leader = scenario.starting_price, None
    bids: list[dict] = []
    times = np.sort(np.clip(np.linspace(0, 1, ticks) + rng.uniform(-0.004, 0.004, ticks), 0.001, 0.999))
    for t in times:
        acted_this_tick = False
        for spec in rng.permutation(scenario.bidders):
            if acted_this_tick or not (spec.active_from <= t <= spec.active_to):
                continue
            if spec.role == "sniper":
                if any(b["bidder_id"] == spec.name for b in bids):
                    continue
                step = rng.uniform(0.04, 0.08)
            elif spec.role == "shill":
                # Bids even while winning (self-outbidding) in small increments.
                if rng.random() > spec.eagerness:
                    continue
                if leader == spec.name and rng.random() > spec.self_outbid:
                    continue
                step = rng.uniform(0.01, 0.02)
            else:  # genuine: only reacts when someone else is winning
                if leader == spec.name or rng.random() > spec.eagerness:
                    continue
                step = rng.uniform(0.02, 0.06)
            price = round(price * (1 + step), 2)
            leader = spec.name
            bids.append({"bidder_id": spec.name, "progress": float(t), "amount": price,
                         "bidder_tendency": spec.tendency})
            acted_this_tick = True
    return bids


def roles(scenario: Scenario) -> dict[str, str]:
    """Ground-truth role of each bidder (for revealing after the demo)."""
    return {b.name: b.role for b in scenario.bidders}


_NAME_A = ["sunny", "quick", "lucky", "silver", "urban", "happy", "smart", "blue", "retro", "pixel", "cosy",
           "brave", "zen", "noble", "swift", "honest", "golden", "tiny", "mega", "bright"]
_NAME_B = ["fox", "buyer", "deals", "panda", "shopper", "tiger", "collector", "falcon", "hunter", "otter",
           "gadget", "owl", "bargain", "koala", "trader", "comet", "maple", "river", "pebble", "lynx"]
SHILL_COUNTS = {"clean": 0, "shill": 1, "two_shills": 2}


def _names(rng: np.random.Generator, n: int) -> list[str]:
    names: set[str] = set()
    while len(names) < n:
        sep = rng.choice(["_", ".", ""])
        names.add(f"{rng.choice(_NAME_A)}{sep}{rng.choice(_NAME_B)}{int(rng.integers(1, 100))}")
    return list(names)


def randomise(kind: str, seed: int) -> Scenario:
    """A fresh auction of the given kind with new bidders every time.

    ``kind`` is ``"clean"``, ``"shill"`` or ``"two_shills"``. Bidder names, the
    number of genuine bidders, which participant is the shill, every bidder's
    habits, the auction length and the starting price are all drawn at random
    (reproducible for a given ``seed``). The listing order is shuffled, so the
    shill's position gives nothing away.
    """
    rng = np.random.default_rng(seed)
    # Winning history comes from its own random stream, so adding it does not
    # change any other random choice of the auction.
    history_rng = np.random.default_rng([seed, 1])
    n_shills = SHILL_COUNTS[kind]
    n_genuine = int(rng.integers(3, 6))
    names = _names(rng, n_genuine + n_shills)
    bidders = []
    for i in range(n_genuine):
        early = i < 2  # at least two genuine buyers are active from the start
        sniper = i == n_genuine - 1 and rng.random() < 0.5
        bidders.append(BidderSpec(
            names[i], "sniper" if sniper else "genuine", round(float(rng.uniform(0.02, 0.12)), 3),
            active_from=float(rng.uniform(0.95, 0.97)) if sniper else float(rng.uniform(0.0, 0.05) if early else rng.uniform(0.05, 0.45)),
            active_to=0.99 if sniper else float(rng.uniform(0.88, 0.97)),
            eagerness=1.0 if sniper else float(rng.uniform(0.3, 0.5)),
            # UCI genuine bidders: 64 % have 0, the rest are mostly high (median 0.88)
            winning_ratio=0.0 if history_rng.random() < 0.64 else round(float(history_rng.uniform(0.6, 1.0)), 3),
        ))
    for j in range(n_shills):
        bidders.append(BidderSpec(
            names[n_genuine + j], "shill", round(float(rng.uniform(0.35, 0.65)), 3),
            active_from=float(rng.uniform(0.08, 0.22)), active_to=float(rng.uniform(0.75, 0.88)),
            eagerness=float(rng.uniform(0.5, 0.7)), self_outbid=float(rng.uniform(0.55, 0.8)),
            winning_ratio=round(float(history_rng.uniform(0.67, 1.0)), 3),  # UCI shills: mean 0.87, 10th percentile 0.67
        ))
    order = rng.permutation(len(bidders))
    low_start = bool(rng.random() < 0.5)
    template = SCENARIOS[kind]
    return Scenario(
        kind, template.title, template.description, template.item,
        duration_days=float(rng.choice([3, 5, 7])),
        starting_price=round(float(rng.uniform(5, 15) if low_start else rng.uniform(60, 120)), 2),
        starting_price_indicator=round(float(rng.uniform(0.9, 0.99)), 3) if low_start else 0.0,
        bidders=[bidders[i] for i in order],
    )
