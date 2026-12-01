"""Synthetic (made-up) shill-bidding data from a simulated auction marketplace.

Use of made-up data was approved by the course teacher. It is generated, not
collected, and is kept apart from the real UCI data: separate folder, ID
ranges that cannot collide (Record_ID from 100001, Auction_ID from 50001),
and it is never part of the reported real-data results.

How it is made
--------------
1. **Marketplace.** Sellers (30 % fraudulent, and listing about twice as often)
   run auctions over a 90-day window. Genuine bidders come from a shared pool;
   about 12 % are loyal customers of one seller (hard negatives). Each
   fraudulent seller controls one to three shill accounts, whose history also
   includes other sellers' auctions as camouflage.
2. **Bidding.** Every auction is simulated tick by tick with behaviour traits:

   * genuine bidders bid when outbid, join at varied times; some snipe at the
     end; a few are *aggressive* and occasionally raise their own winning bid;
   * shill bidders join early, bid often in small steps, outbid themselves and
     stop before the end; about a quarter are *careful* and never bid while
     already winning (hard cases).

3. **Features.** The full bid log is turned into the nine UCI behaviour
   features with the formulas below (UCI does not publish its exact formulas,
   so these follow its documented meaning and the "higher = more suspicious"
   direction observed in the UCI data):

   * ``Bidding_Ratio``          bidder's bids / auction's bids (as in UCI)
   * ``Successive_Outbidding``  self-outbids: 0 -> 0, 1 -> 0.5, 2+ -> 1
   * ``Early_Bidding``          time of first bid / duration
   * ``Last_Bidding``           time of last bid / duration
   * ``Auction_Bids``           max(0, 1 - mean bids of concurrent auctions / bids)
   * ``Starting_Price_Average`` 1 - start / reference price when the start is
                                below half the reference price, else 0
   * ``Bidder_Tendency``        share of the bidder's auctions (incl. history)
                                held by this auction's seller
   * ``Winning_Ratio``          share of the bidder's auctions lost (0 if fewer
                                than 2 auctions)
   * ``Auction_Duration``       days

4. **Labels** come from the simulation itself (``Class`` = 1 for shill
   accounts), so they are exact by construction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import settings

SYNTHETIC_DIR = settings.DATA_DIR / "synthetic"
SYNTHETIC_FILE = SYNTHETIC_DIR / "synthetic_shill_bidding.csv"
SYNTHETIC_BIDS_FILE = SYNTHETIC_DIR / "synthetic_bids.csv"
SYNTHETIC_CARD = SYNTHETIC_DIR / "DATA_CARD.md"

RECORD_ID_START = 100001
AUCTION_ID_START = 50001
DURATIONS = np.array([1, 3, 5, 7, 10])
DURATION_P = np.array([0.20, 0.22, 0.17, 0.38, 0.03])  # similar mix to UCI
REFERENCE_PRICE = 100.0
LETTERS = "abcdefghijklmnopqrstuvwxyz0123456789_"


@dataclass
class Bidder:
    bidder_id: str
    role: str                 # "genuine" or "shill"
    seller: int | None        # controlling seller for shills
    eagerness: float
    sniper: bool = False
    aggressive: bool = False  # genuine bidder who sometimes raises own bid
    careful: bool = False     # shill who never bids while winning
    self_outbid_p: float = 0.0
    history_auctions: int = 0  # auctions outside the simulated window
    history_wins: int = 0
    history_same_seller: int = 0
    favourite_seller: int | None = None  # loyal genuine customer of one seller


def _masked_id(rng: np.random.Generator, used: set) -> str:
    """Masked ID in the UCI style (first and last character), kept unique here."""
    while True:
        core = "".join(rng.choice(list(LETTERS), 6))
        bid = f"{core[0]}***{core[-1]}{core[1:4]}"
        if bid not in used:
            used.add(bid)
            return bid


def _make_market(rng: np.random.Generator, n_sellers: int, n_genuine: int):
    fraud_sellers = set(rng.choice(n_sellers, size=max(1, int(0.3 * n_sellers)), replace=False).tolist())
    used: set = set()
    genuine = []
    for _ in range(n_genuine):
        hist = int(rng.poisson(9))
        loyal = rng.random() < 0.12
        fav = int(rng.integers(n_sellers)) if loyal else None
        genuine.append(Bidder(
            _masked_id(rng, used), "genuine", None,
            eagerness=float(rng.uniform(0.12, 0.45)),
            sniper=bool(rng.random() < 0.15),
            aggressive=bool(rng.random() < 0.08),
            self_outbid_p=float(rng.uniform(0.1, 0.35)),
            history_auctions=hist,
            history_wins=int(rng.binomial(hist, rng.uniform(0.15, 0.55))),
            history_same_seller=int(rng.binomial(hist, rng.uniform(0.5, 0.9))) if loyal else 0,
            favourite_seller=fav,
        ))
    shills = {}
    for s in fraud_sellers:
        accounts = []
        for _ in range(int(rng.integers(1, 4))):
            hist = int(rng.poisson(4))
            careful = bool(rng.random() < 0.25)
            accounts.append(Bidder(
                _masked_id(rng, used), "shill", s,
                eagerness=float(rng.uniform(0.35, 0.8)),
                careful=careful,
                self_outbid_p=0.0 if careful else float(rng.uniform(0.3, 0.7)),
                history_auctions=hist, history_wins=int(rng.binomial(hist, 0.1)),
                history_same_seller=int(rng.binomial(hist, rng.uniform(0.2, 0.7))),
            ))
        shills[s] = accounts
    return fraud_sellers, genuine, shills


def _simulate_bids(rng: np.random.Generator, participants: list[Bidder], start_price: float,
                   ticks: int = 60) -> list[dict]:
    """Tick-by-tick bidding; returns bids in time order (progress in 0-1)."""
    windows = {}
    for b in participants:
        if b.role == "shill":
            windows[b.bidder_id] = (rng.uniform(0.0, 0.25), rng.uniform(0.7, 0.9))
        elif b.sniper:
            windows[b.bidder_id] = (rng.uniform(0.95, 0.985), 0.995)
        else:
            windows[b.bidder_id] = (rng.uniform(0.0, 0.6), rng.uniform(0.85, 0.99))
    price, leader, bids = start_price, None, []
    times = np.sort(np.clip(np.linspace(0, 1, ticks) + rng.uniform(-0.006, 0.006, ticks), 0.001, 0.999))
    for t in times:
        n_this_tick = 0
        for b in rng.permutation(participants):
            lo, hi = windows[b.bidder_id]
            if n_this_tick >= 2 or not (lo <= t <= hi):
                continue
            if b.sniper:
                if any(x["bidder_id"] == b.bidder_id for x in bids):
                    continue
            else:
                if rng.random() > b.eagerness:
                    continue
                if leader == b.bidder_id:
                    allowed = (b.role == "shill" and not b.careful) or (b.role == "genuine" and b.aggressive)
                    if not allowed or rng.random() > b.self_outbid_p:
                        continue
            step = rng.uniform(0.005, 0.02) if b.role == "shill" else rng.uniform(0.01, 0.06)
            price = round(price * (1 + step) + 0.5, 2)
            leader = b.bidder_id
            bids.append({"bidder_id": b.bidder_id, "progress": float(t), "amount": price})
            n_this_tick += 1
    return bids


def generate(n_rows: int = 5000, seed: int = 2024, n_sellers: int = 150, n_genuine: int = 1600) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate auctions until about ``n_rows`` bidder-in-auction records exist.

    Returns (records in the UCI 13-column format, bid-level log).
    """
    rng = np.random.default_rng(seed)
    fraud_sellers, genuine, shills = _make_market(rng, n_sellers, n_genuine)
    auctions, bid_rows, n_records = [], [], 0
    auction_id = AUCTION_ID_START
    weights = np.array([2.0 if s in fraud_sellers else 1.0 for s in range(n_sellers)])
    weights /= weights.sum()
    loyal_by_seller: dict[int, list[Bidder]] = {}
    for g in genuine:
        if g.favourite_seller is not None:
            loyal_by_seller.setdefault(g.favourite_seller, []).append(g)
    while n_records < n_rows:
        seller = int(rng.choice(n_sellers, p=weights))
        duration = int(rng.choice(DURATIONS, p=DURATION_P))
        fraud = seller in fraud_sellers
        low_start = rng.random() < (0.75 if fraud else 0.45)
        start_price = REFERENCE_PRICE * (rng.uniform(0.01, 0.1) if low_start else rng.uniform(0.5, 1.0))
        k = int(np.clip(rng.poisson(6), 2, 14))
        participants = list(rng.choice(genuine, size=k, replace=False))
        for g in loyal_by_seller.get(seller, []):
            if g not in participants and rng.random() < 0.5:
                participants.append(g)
        if fraud and rng.random() < 0.85:
            accounts = shills[seller]
            participants += list(rng.choice(accounts, size=int(rng.integers(1, len(accounts) + 1)), replace=False))
        bids = _simulate_bids(rng, participants, start_price)
        if len(bids) < 5:  # UCI also dropped auctions with fewer than 5 bids
            continue
        start_day = float(rng.uniform(0, 90))
        winner = bids[-1]["bidder_id"]
        auctions.append({"auction_id": auction_id, "seller": seller, "duration": duration, "start_day": start_day,
                         "end_day": start_day + duration, "start_price": start_price, "n_bids": len(bids),
                         "winner": winner, "bidders": sorted({b["bidder_id"] for b in bids})})
        for b in bids:
            bid_rows.append({settings.AUCTION_ID: auction_id, "seller_id": seller, settings.BIDDER_ID: b["bidder_id"],
                             "time_days": round(start_day + b["progress"] * duration, 5),
                             "progress": round(b["progress"], 5), "amount": b["amount"]})
        n_records += len(auctions[-1]["bidders"])
        auction_id += 1

    bids_df = pd.DataFrame(bid_rows)
    by_id = {b.bidder_id: b for b in genuine + [a for acc in shills.values() for a in acc]}
    auc_df = pd.DataFrame(auctions)

    # Bidder history over the simulated window plus their prior (external) history
    part = bids_df.groupby([settings.BIDDER_ID, settings.AUCTION_ID]).size().reset_index()[[settings.BIDDER_ID, settings.AUCTION_ID]]
    part = part.merge(auc_df[["auction_id", "seller", "winner"]], left_on=settings.AUCTION_ID, right_on="auction_id")
    n_auctions = part.groupby(settings.BIDDER_ID).size()
    n_wins = part.assign(won=part["winner"] == part[settings.BIDDER_ID]).groupby(settings.BIDDER_ID)["won"].sum()
    same_seller = part.groupby([settings.BIDDER_ID, "seller"]).size()

    records = []
    rid = RECORD_ID_START
    for a in auctions:
        concurrent = auc_df[(auc_df.auction_id != a["auction_id"]) & (auc_df.start_day < a["end_day"]) & (auc_df.end_day > a["start_day"])]
        mean_conc = concurrent["n_bids"].mean() if len(concurrent) else a["n_bids"]
        auction_bids = max(0.0, 1 - mean_conc / a["n_bids"])
        start_ratio = a["start_price"] / REFERENCE_PRICE
        spa = (1 - start_ratio) if start_ratio < 0.5 else 0.0
        ab = bids_df[bids_df[settings.AUCTION_ID] == a["auction_id"]]
        for bidder_id in a["bidders"]:
            mine = ab[ab[settings.BIDDER_ID] == bidder_id]
            seq = ab[settings.BIDDER_ID].tolist()
            self_outbids = sum(1 for i in range(1, len(seq)) if seq[i] == bidder_id and seq[i - 1] == bidder_id)
            b = by_id[bidder_id]
            total = n_auctions[bidder_id] + b.history_auctions
            tied_to = b.seller if b.role == "shill" else b.favourite_seller
            with_seller = same_seller[(bidder_id, a["seller"])] + (b.history_same_seller if tied_to == a["seller"] else 0)
            losses = total - (n_wins[bidder_id] + b.history_wins)
            records.append({
                settings.RECORD_ID: rid, settings.AUCTION_ID: a["auction_id"], settings.BIDDER_ID: bidder_id,
                "Bidder_Tendency": round(with_seller / total, 6),
                "Bidding_Ratio": round(len(mine) / len(ab), 6),
                "Successive_Outbidding": min(self_outbids, 2) / 2,
                "Last_Bidding": round(float(mine["progress"].max()), 6),
                "Auction_Bids": round(auction_bids, 6),
                "Starting_Price_Average": round(spa, 6),
                "Early_Bidding": round(float(mine["progress"].min()), 6),
                "Winning_Ratio": round(losses / total, 6) if total >= 2 else 0.0,
                "Auction_Duration": a["duration"],
                settings.TARGET: int(b.role == "shill"),
            })
            rid += 1
    return pd.DataFrame(records)[settings.EXPECTED_COLUMNS], bids_df


def write_dataset(n_rows: int = 5000, seed: int = 2024) -> dict:
    """Generate and save the dataset, bid log and data card; return a summary."""
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    records, bids = generate(n_rows=n_rows, seed=seed)
    records.to_csv(SYNTHETIC_FILE, index=False)
    bids.to_csv(SYNTHETIC_BIDS_FILE, index=False)
    summary = {
        "rows": int(len(records)), "auctions": int(records[settings.AUCTION_ID].nunique()),
        "bidders": int(records[settings.BIDDER_ID].nunique()), "bids": int(len(bids)),
        "shill_rows": int(records[settings.TARGET].sum()),
        "shill_share": round(float(records[settings.TARGET].mean()), 4), "seed": seed,
    }
    SYNTHETIC_CARD.write_text(f"""# Data card: synthetic shill-bidding data

**This data is made up.** It was generated by a simulation (`src/data/synthetic.py`, seed {seed}) with the
course teacher's permission. It does not describe real people, auctions or fraud.

| | |
|---|---|
| Records (bidder-in-auction rows) | {summary['rows']:,} |
| Auctions | {summary['auctions']:,} |
| Bidders | {summary['bidders']:,} |
| Individual bids (in `synthetic_bids.csv`) | {summary['bids']:,} |
| Labelled shill | {summary['shill_rows']:,} ({summary['shill_share']:.1%}) |

* Same 13 columns as the UCI Shill Bidding Dataset, so the project's code reads it unchanged.
* `Record_ID` starts at {RECORD_ID_START} and `Auction_ID` at {AUCTION_ID_START}, so IDs never collide with UCI.
* Labels are exact by construction (the simulator knows who is a shill).
* Feature formulas follow UCI's descriptions but are this project's own; UCI does not publish its formulas.
* Never report results on this data as results on real auctions.

Regenerate: `python make_synthetic_data.py --rows {n_rows} --seed {seed}`
""", encoding="utf-8")
    (SYNTHETIC_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
