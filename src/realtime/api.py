"""HTTP ingestion API for live bid events.

An auction platform (or ``run_live_simulation.py --api``) posts events here;
each bid is scored immediately and alerts are written to the fraud backlog,
where they appear in the dashboard.

Endpoints
---------
``GET  /health``                      model version and threshold
``POST /auctions``                    open an auction
    ``{"auction_id": 1, "duration_days": 7, "starting_price_indicator": 0.9}``
``POST /bids``                        score a bid
    ``{"auction_id": 1, "bidder_id": "a***z", "progress": 0.31,
       "bidder_tendency": 0.2}``  (``bidder_tendency`` from bidder history;
       ``progress`` = elapsed share of the auction, or give ``elapsed_days``)
``POST /auctions/{auction_id}/close`` close an auction
``GET  /auctions/{auction_id}``       current risk of every bidder
``GET  /alerts``                      alerts raised so far

Run:  ``python -m src.realtime.api --port 8000``
"""

from __future__ import annotations

import argparse

import joblib
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from config import settings
from src.backlog.manager import BacklogManager
from src.realtime.engine import LiveDetector
from src.utils.logging_config import get_logger

logger = get_logger("realtime.api")


def create_app(detector: LiveDetector | None = None) -> Starlette:
    """Build the API around a detector (loads the saved live model by default)."""
    if detector is None:
        bundle = joblib.load(settings.LIVE_MODEL_BUNDLE_FILE)
        detector = LiveDetector(bundle, manager=BacklogManager(settings.BACKLOG_DB_FILE))

    def error(message: str, status: int = 400) -> JSONResponse:
        return JSONResponse({"error": message}, status_code=status)

    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "model_version": detector.bundle["model_version"],
                             "threshold": detector.threshold, **detector.stats()})

    async def open_auction(request: Request) -> JSONResponse:
        body = await request.json()
        try:
            detector.handle({"type": "open", "auction_id": int(body["auction_id"]),
                             "duration_days": float(body["duration_days"]),
                             "starting_price_indicator": float(body["starting_price_indicator"])})
        except (KeyError, TypeError, ValueError) as exc:
            return error(f"Invalid auction: {exc}")
        return JSONResponse({"opened": int(body["auction_id"])}, status_code=201)

    async def bid(request: Request) -> JSONResponse:
        body = await request.json()
        try:
            auction_id = int(body["auction_id"])
            state = detector.auctions.get(auction_id)
            if state is None:
                return error(f"Auction {auction_id} has not been opened", 404)
            progress = body.get("progress")
            if progress is None:
                progress = float(body["elapsed_days"]) / state.duration_days
            event = {"type": "bid", "auction_id": auction_id, "bidder_id": str(body["bidder_id"]),
                     "progress": float(progress), "time": float(body.get("time", progress)),
                     "bidder_tendency": body.get("bidder_tendency"),
                     "record_id": body.get("record_id")}
            alerts = detector.handle(event)
        except (KeyError, TypeError, ValueError) as exc:
            return error(f"Invalid bid: {exc}")
        risk = {b: round(detector.risk[(auction_id, b)], 4) for b in state.bidders}
        return JSONResponse({"auction_id": auction_id, "risk": risk,
                             "alerts": [a.to_dict() for a in alerts]})

    async def close_auction(request: Request) -> JSONResponse:
        auction_id = int(request.path_params["auction_id"])
        try:
            alerts = detector.handle({"type": "close", "auction_id": auction_id})
        except KeyError as exc:
            return error(str(exc), 404)
        return JSONResponse({"closed": auction_id, "alerts": [a.to_dict() for a in alerts]})

    async def auction_status(request: Request) -> JSONResponse:
        auction_id = int(request.path_params["auction_id"])
        if auction_id not in detector.auctions:
            return error(f"Auction {auction_id} not found", 404)
        table = detector.live_table()
        table = table[table[settings.AUCTION_ID] == auction_id]
        return JSONResponse({"auction_id": auction_id, "bidders": table.to_dict(orient="records")})

    async def alerts(request: Request) -> JSONResponse:
        return JSONResponse({"alerts": [a.to_dict() for a in detector.alerts]})

    app = Starlette(routes=[
        Route("/health", health),
        Route("/auctions", open_auction, methods=["POST"]),
        Route("/bids", bid, methods=["POST"]),
        Route("/auctions/{auction_id:int}/close", close_auction, methods=["POST"]),
        Route("/auctions/{auction_id:int}", auction_status),
        Route("/alerts", alerts),
    ])
    app.state.detector = detector
    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Live shill-bidding detection API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
