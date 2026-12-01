"""Replay held-out test auctions bid by bid through the live detector.

Usage:
    python run_live_simulation.py                     # 10 test auctions, in-process
    python run_live_simulation.py --auctions 25 --speed 20
    python run_live_simulation.py --save              # also write alerts to the backlog
    python run_live_simulation.py --api http://127.0.0.1:8000   # post events to the API

``--speed`` is events per second (0 = as fast as possible). Alerts are printed
as they happen; labels are only used afterwards for the summary.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request

import joblib
import pandas as pd

from config import settings
from src.backlog.manager import BacklogManager
from src.realtime.engine import LiveDetector
from src.realtime.simulator import build_event_stream, profile_lookup_from


def _post(base: str, path: str, payload: dict) -> dict:
    req = urllib.request.Request(base.rstrip("/") + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--auctions", type=int, default=10, help="number of held-out test auctions to replay")
    parser.add_argument("--speed", type=float, default=0, help="events per second (0 = no delay)")
    parser.add_argument("--save", action="store_true", help="save alerts to the fraud backlog")
    parser.add_argument("--api", help="base URL of the live API instead of in-process detection")
    parser.add_argument("--seed", type=int, default=settings.SIMULATION_SEED)
    args = parser.parse_args(argv)

    df = pd.read_csv(settings.CLEAN_DATA_FILE, dtype={settings.BIDDER_ID: str})
    split = pd.read_csv(settings.SPLIT_FILE)
    test = df[df[settings.RECORD_ID].isin(split.loc[split.partition == "test", settings.RECORD_ID])]
    auctions = test[settings.AUCTION_ID].drop_duplicates().sample(
        min(args.auctions, test[settings.AUCTION_ID].nunique()), random_state=args.seed).tolist()
    events = build_event_stream(df, auctions, seed=args.seed)
    lookup = profile_lookup_from(df)

    detector = None
    if not args.api:
        bundle = joblib.load(settings.LIVE_MODEL_BUNDLE_FILE)
        detector = LiveDetector(bundle, profile_lookup=lookup,
                                manager=BacklogManager(settings.BACKLOG_DB_FILE) if args.save else None)
        print(f"Live model {bundle['model_version']} (threshold {bundle['threshold']:.2f})")
    print(f"Replaying {len(auctions)} test auctions: {len(events)} events\n")

    alerts = []
    for e in events:
        if args.api:
            if e["type"] == "open":
                _post(args.api, "/auctions", {k: e[k] for k in ("auction_id", "duration_days", "starting_price_indicator")})
                new = []
            elif e["type"] == "bid":
                payload = {"auction_id": e["auction_id"], "bidder_id": e["bidder_id"], "progress": e["progress"],
                           "time": e["time"], "record_id": e["record_id"],
                           "bidder_tendency": lookup(e["auction_id"], e["bidder_id"])}
                new = _post(args.api, "/bids", payload)["alerts"]
            else:
                new = _post(args.api, f"/auctions/{e['auction_id']}/close", {})["alerts"]
        else:
            new = [a.to_dict() for a in detector.handle(e)]
        for a in new:
            alerts.append(a)
            print(f"[day {e['time']:6.2f}] ALERT auction {a['auction_id']} bidder {a['bidder_id']} "
                  f"p={a['fraud_probability']:.2f} at {a['auction_progress']:.0%} of auction "
                  f"after {a['bid_count']} bids")
        if args.speed:
            time.sleep(1 / args.speed)

    labels = test.set_index([settings.AUCTION_ID, settings.BIDDER_ID])[settings.TARGET]
    flagged = {(a["auction_id"], a["bidder_id"]) for a in alerts}
    shill = {k for k, v in labels.items() if v == 1 and k[0] in auctions}
    tp = len(flagged & shill)
    print(f"\nSummary: {len(alerts)} alerts | shill bidders caught {tp}/{len(shill)} | "
          f"false alarms {len(flagged) - tp}  (labels used only for this summary)")
    if detector:
        s = detector.stats()
        print(f"Scoring latency: mean {s['latency_ms_mean']:.1f} ms, p95 {s['latency_ms_p95']:.1f} ms per bid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
