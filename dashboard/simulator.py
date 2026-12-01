"""Auction Simulator page: a live auction for presentations, different every time.

Each "New auction" builds a fresh auction: new bidder names, a random number of
bidders, a randomly chosen shill (if any), new habits, length and price. A
"Mystery auction" also hides whether there is a shill at all. "Random auction
from the made-up dataset" replays a different held-out auction of the
synthetic dataset from its recorded bids, scored by the live model trained on
that data. Roles stay hidden until "Reveal who is who" is ticked.

The "Live vs after-auction" tab compares, for every bidder, the live model's
probability during the auction with the after-auction model's verdict once
the auction has closed.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import settings
from dashboard.common import get_bundle, get_clean_data, get_manager, page_header
from dashboard.live import get_live_bundle, get_simulated_data
from src.realtime.engine import LiveDetector
from src.realtime.post_auction import after_auction_frame, compare, reference_bid_count
from src.realtime.scenario import generate_bids, randomise, roles

AUCTION_ID = 900001
ROLE_LABELS = {"genuine": "Genuine buyer", "sniper": "Genuine buyer (last-minute)",
               "shill": "Shill (seller’s fake account)"}
KINDS = {
    "mystery": "Mystery auction (0, 1 or 2 shills - hidden)",
    "shill": "Auction with a shill bidder",
    "clean": "Normal auction (no shill)",
    "two_shills": "Two colluding shill bidders",
    "dataset": "Random auction from the made-up dataset",
}


@st.cache_resource(show_spinner=False)
def get_synthetic_after_bundle() -> dict | None:
    import joblib

    from src.training.train_synthetic import MODEL_FILE

    return joblib.load(MODEL_FILE) if MODEL_FILE.exists() else None


@st.cache_data(show_spinner=False)
def get_reference_bids() -> float:
    df = get_clean_data()
    return reference_bid_count(df) if df is not None else 18.68


def _scripted_run(kind: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    actual = str(rng.choice(["clean", "shill", "two_shills"])) if kind == "mystery" else kind
    sc = randomise(actual, seed)
    description = ("This auction may contain no shill, one shill or two colluding shills. "
                   "Watch the detector, then reveal who is who." if kind == "mystery" else sc.description)
    return {"kind": kind, "actual": actual, "roles": roles(sc), "bids": generate_bids(sc, seed),
            "tendency": {b.name: b.tendency for b in sc.bidders}, "duration": sc.duration_days,
            "spa": sc.starting_price_indicator, "start_price": sc.starting_price,
            "description": description, "bundle": get_live_bundle("uci"), "source_tag": "demo_simulator",
            "after_bundle": get_bundle(), "winning_ratio": {b.name: b.winning_ratio for b in sc.bidders},
            "record_features": None,
            "model_note": "Scored by the live model trained on the real UCI data.", "manual_ok": True}


def _dataset_run(seed: int) -> dict | None:
    data = get_simulated_data()
    bundle = get_live_bundle("simulated")
    if data is None or bundle is None:
        return None
    records, bids, test_auctions = data
    auction_id = int(np.random.default_rng(seed).choice(test_auctions))
    rows = records[records[settings.AUCTION_ID] == auction_id]
    log = bids[bids[settings.AUCTION_ID] == auction_id].sort_values("progress")
    tendency = dict(zip(rows[settings.BIDDER_ID], rows["Bidder_Tendency"]))
    labels = dict(zip(rows[settings.BIDDER_ID], rows[settings.TARGET]))
    first = float(log["amount"].iloc[0])
    return {"kind": "dataset", "actual": "dataset", "roles": {b: "shill" if labels[b] else "genuine" for b in labels},
            "bids": [{"bidder_id": r[settings.BIDDER_ID], "progress": float(r["progress"]), "amount": float(r["amount"]),
                      "bidder_tendency": float(tendency[r[settings.BIDDER_ID]])} for _, r in log.iterrows()],
            "tendency": tendency, "duration": float(rows["Auction_Duration"].iloc[0]),
            "spa": float(rows["Starting_Price_Average"].iloc[0]), "start_price": round(first / 1.03, 2),
            "description": f"Held-out auction {auction_id} from the made-up dataset ({len(rows)} bidders, "
                           f"{len(log)} recorded bids), replayed exactly as it was bid.",
            "bundle": bundle, "source_tag": "simulated_live",
            "after_bundle": get_synthetic_after_bundle(), "winning_ratio": dict(zip(rows[settings.BIDDER_ID], rows["Winning_Ratio"])),
            "record_features": rows[[settings.BIDDER_ID] + list(settings.BEHAVIOURAL_FEATURES)].reset_index(drop=True),
            "model_note": "Made-up data, scored by the models trained on the made-up data.", "manual_ok": False}


def _new_run(kind: str, save: bool, number: int) -> dict | None:
    seed = int(time.time() * 1000) % 2_000_000_000
    run = _dataset_run(seed) if kind == "dataset" else _scripted_run(kind, seed)
    if run is None:
        return None
    det = LiveDetector(run["bundle"], manager=get_manager() if save else None, source_tag=run["source_tag"])
    det.handle({"type": "open", "auction_id": AUCTION_ID, "duration_days": run["duration"],
                "starting_price_indicator": run["spa"]})
    run.update({"seed": seed, "number": number, "detector": det, "idx": 0, "price": run["start_price"],
                "leader": None, "progress": 0.0, "feed": [], "prices": [], "playing": False, "closed": False})
    return run


def _place_bid(run: dict, bidder: str, progress: float, amount: float) -> None:
    run["price"], run["leader"], run["progress"] = amount, bidder, progress
    alerts = run["detector"].handle({"type": "bid", "auction_id": AUCTION_ID, "bidder_id": bidder,
                                     "progress": progress, "time": progress * run["duration"],
                                     "bidder_tendency": run["tendency"].get(bidder, 0.05)})
    run["prices"].append({"progress": progress, "price": amount, "bidder": bidder})
    run["feed"].append({"time": f"{progress:.0%}", "bidder": bidder, "bid": f"${amount:,.2f}",
                        "risk": f"{run['detector'].risk[(AUCTION_ID, bidder)]:.0%}", "alert": "ALERT" if alerts else ""})


def _close(run: dict) -> None:
    if not run["closed"]:
        run["detector"].handle({"type": "close", "auction_id": AUCTION_ID})
        run["closed"], run["playing"], run["progress"] = True, False, 1.0
        state = run["detector"].auctions[AUCTION_ID]
        if not state.bidders:
            run["after_features"] = None
        elif run["record_features"] is not None:  # made-up dataset: its exact recorded clues
            run["after_features"] = run["record_features"]
        else:  # scripted auction: rebuild the nine clues from the finished bid log
            run["after_features"] = after_auction_frame(state, run["winning_ratio"], get_reference_bids())


def _auto_step(run: dict, n: int) -> None:
    for _ in range(n):
        if run["idx"] >= len(run["bids"]):
            _close(run)
            return
        b = run["bids"][run["idx"]]
        run["idx"] += 1
        _place_bid(run, b["bidder_id"], b["progress"], b["amount"])


def _bidder_table(run: dict, reveal: bool) -> pd.DataFrame:
    det: LiveDetector = run["detector"]
    state = det.auctions[AUCTION_ID]
    alerted = {a.bidder_id for a in det.alerts}
    rows = []
    for name, role in run["roles"].items():
        act = state.bidders.get(name)
        rows.append({
            "bidder": name, "bids": act.bids if act else 0,
            "share of bids": (act.bids / state.total_bids) if act and state.total_bids else 0.0,
            "outbid themselves": act.self_outbids if act else 0,
            "fraud risk": det.risk.get((AUCTION_ID, name), 0.0),
            "status": "ALERT: potential shill" if name in alerted else ("bidding" if act else "not bid yet"),
            **({"true role": ROLE_LABELS[role]} if reveal else {}),
        })
    return pd.DataFrame(rows).sort_values("fraud risk", ascending=False)


def _charts(run: dict) -> None:
    det: LiveDetector = run["detector"]
    c1, c2 = st.columns(2)
    if run["prices"]:
        p = pd.DataFrame(run["prices"])
        fig = go.Figure(go.Scatter(x=p["progress"], y=p["price"], mode="lines+markers",
                                   line=dict(color="#E07A2F", shape="hv"), text=p["bidder"],
                                   hovertemplate="%{text}: $%{y:,.2f}<extra></extra>"))
        fig.update_layout(title="Price over the auction", height=330, margin=dict(t=40, b=10))
        fig.update_xaxes(tickformat=".0%", range=[0, 1], title="auction progress")
        fig.update_yaxes(title="current price ($)")
        c1.plotly_chart(fig, width="stretch")
    hist = pd.DataFrame(det.history)
    if not hist.empty:
        fig = go.Figure()
        for name, h in hist.groupby(settings.BIDDER_ID):
            fig.add_trace(go.Scatter(x=h["progress"], y=h["fraud_probability"], mode="lines", name=name))
        fig.add_hline(y=det.threshold, line_dash="dash", annotation_text=f"alert threshold {det.threshold:.2f}")
        fig.update_layout(title="Each bidder’s fraud risk, updated after every bid", height=330, margin=dict(t=40, b=10))
        fig.update_xaxes(tickformat=".0%", range=[0, 1], title="auction progress")
        fig.update_yaxes(range=[0, 1.02], title="fraud probability")
        c2.plotly_chart(fig, width="stretch")


AGREEMENT_COLORS = {"both flag": "#B5530F", "live model only": "#E07A2F",
                    "after-auction model only": "#3A6EA5", "neither flags": "#5A6372"}


def _comparison_tab(run: dict, reveal: bool) -> None:
    det: LiveDetector = run["detector"]
    live_b, after_b = run["bundle"], run["after_bundle"]
    st.markdown(
        f"**During the auction:** {live_b['model_name']} (live model, 7 in-auction clues, re-scores every bidder after "
        f"each bid, alert threshold {det.threshold:.2f})  \n"
        + (f"**After the auction:** {after_b['model_name']} (after-auction model, all 9 clues, scores once the auction "
           f"has ended, threshold {float(after_b['threshold']):.2f})" if after_b else
           "**After the auction:** model not found (train it first)."))
    if not det.auctions[AUCTION_ID].bidders:
        st.caption("No bids yet.")
        return
    after_features = run.get("after_features") if run["closed"] else None
    table = compare(det, AUCTION_ID, after_b if run["closed"] else None, after_features)
    if not run["closed"]:
        st.info("The after-auction model gives its verdict once the auction ends: keep playing or press "
                "**Skip to end**. Live scores update as bids arrive.", icon=":material/hourglass_top:")
    if reveal:
        table["true role"] = table[settings.BIDDER_ID].map(lambda b: ROLE_LABELS[run["roles"][b]])
    if "agreement" in table:
        counts = table["agreement"].value_counts()
        k = st.columns(4)
        for col, label in zip(k, ["both flag", "live model only", "after-auction model only", "neither flags"]):
            col.metric(label.capitalize(), int(counts.get(label, 0)))
        agree = int((table["live_flag"] == table["after_flag"]).sum())
        st.caption(f"The two models agree on **{agree} of {len(table)}** bidders.")
    show = table.rename(columns={settings.BIDDER_ID: "bidder", "live_now": "live now", "live_peak": "live peak",
                                 "live_alert_at": "live alert at", "after_prob": "after-auction probability"})
    show["live alert at"] = show["live alert at"].map(lambda v: "-" if pd.isna(v) else f"{v:.0%}")
    keep = [c for c in ["bidder", "live now", "live peak", "live alert at", "after-auction probability", "agreement", "true role"]
            if c in show]
    st.dataframe(show[keep], hide_index=True, width="stretch", column_config={
        "live now": st.column_config.ProgressColumn("live now", min_value=0.0, max_value=1.0, format="percent"),
        "live peak": st.column_config.ProgressColumn("live peak", min_value=0.0, max_value=1.0, format="percent"),
        "after-auction probability": st.column_config.ProgressColumn("after-auction probability", min_value=0.0,
                                                                     max_value=1.0, format="percent"),
    })
    fig = go.Figure()
    fig.add_trace(go.Bar(name=f"Live peak ({live_b['model_name']})", x=table[settings.BIDDER_ID], y=table["live_peak"],
                         marker_color="#E07A2F"))
    if "after_prob" in table:
        fig.add_trace(go.Bar(name=f"After auction ({after_b['model_name']})", x=table[settings.BIDDER_ID],
                             y=table["after_prob"], marker_color="#3A6EA5"))
        fig.add_hline(y=float(after_b["threshold"]), line_dash="dot", line_color="#3A6EA5",
                      annotation_text=f"after-auction threshold {float(after_b['threshold']):.2f}", annotation_position="bottom right")
    fig.add_hline(y=det.threshold, line_dash="dash", line_color="#E07A2F",
                  annotation_text=f"live threshold {det.threshold:.2f}", annotation_position="top right")
    fig.update_layout(barmode="group", height=380, margin=dict(t=40, b=10),
                      title="Fraud probability per bidder: during vs after the auction")
    fig.update_yaxes(range=[0, 1.05], title="fraud probability")
    st.plotly_chart(fig, width="stretch")
    st.caption("Why they can differ: the live model only sees what is known during bidding, and its evidence builds bid "
               "by bid. The after-auction model also uses the time of the last bid, the number of bids compared with a "
               "typical auction, and the bidder's winning history. For scripted auctions these are rebuilt from the "
               "finished bid log (on real UCI test auctions this rebuild gives the same decision as the original values "
               "99.8% of the time); dataset auctions use their recorded values. Over 100 random auctions of each type the "
               "two models agreed on about 99% of bidders: single shills were caught in 83/100 live and 86/100 after "
               "the auction, colluding shills in 140/200 and 148/200, and neither model flagged a genuine bidder.")


def _live_tab(run: dict, reveal: bool, det: LiveDetector) -> None:
    k = st.columns(4)
    k[0].metric("Auction progress", "Closed" if run["closed"] else f"{run['progress']:.0%}")
    k[1].metric("Current price", f"${run['price']:,.2f}")
    k[2].metric("Leading bidder", run["leader"] or "-")
    k[3].metric("Alerts", len(det.alerts))
    if reveal and run["kind"] == "mystery":
        n = sum(r == "shill" for r in run["roles"].values())
        st.info(f"This mystery auction had **{n} shill bidder{'s' if n != 1 else ''}**.")
    for a in det.alerts:
        st.error(f"**Potential shill bidding: `{a.bidder_id}`**, fraud probability {a.fraud_probability:.0%}, "
                 f"flagged at {a.auction_progress:.0%} of the auction after {a.bid_count} bids.",
                 icon=":material/warning:")
        for reason in a.reasons[:2]:
            st.caption(reason)
    if run["closed"] and not det.alerts:
        st.success("Auction closed with no alerts: no bidder looked like a shill.")
    st.dataframe(_bidder_table(run, reveal), hide_index=True, width="stretch", column_config={
        "share of bids": st.column_config.ProgressColumn("share of bids", min_value=0.0, max_value=1.0, format="percent"),
        "fraud risk": st.column_config.ProgressColumn("fraud risk", min_value=0.0, max_value=1.0, format="percent"),
    })
    _charts(run)
    if run["feed"]:
        st.markdown("**Bid feed (newest first)**")
        st.dataframe(pd.DataFrame(run["feed"][::-1]), hide_index=True, width="stretch", height=240)


def render() -> None:
    page_header("Auction Simulator",
                "A live auction for demonstrations, different every time: watch the detector score every bid, "
                "or place bids yourself.")
    if get_live_bundle("uci") is None:
        st.warning("No live model found. Run `python run_pipeline.py` first.")
        return

    with st.container(border=True):
        c = st.columns([2.2, 1.2, 1, 1])
        kind = c[0].selectbox("Auction type", list(KINDS), format_func=KINDS.get)
        mode = c[1].segmented_control("Mode", ["Auto play", "Manual"], default="Auto play")
        speed = c[2].slider("Bids per tick", 1, 5, 1, help="Bids played every ~0.8 s in auto play.")
        save = c[3].toggle("Save alerts to backlog", value=False,
                           help="Saved with source 'demo_simulator_alert' (or 'simulated_live_alert').")
        b = st.columns([1, 1, 1, 1, 2.2])
        run = st.session_state.get("sim_run")
        if b[0].button("New auction", icon=":material/restart_alt:", width="stretch") or run is None or run["kind"] != kind:
            new = _new_run(kind, save, (run["number"] + 1) if run else 1)
            if new is None:
                st.warning("The made-up dataset or its live model is missing. Run:\n\n"
                           "```\npython make_synthetic_data.py\npython train_synthetic_model.py\n```")
                return
            run = st.session_state["sim_run"] = new
        st.caption(f"Auction #{run['number']} · {run['description']} {run['model_note']}")
        if mode == "Manual" and not run["manual_ok"]:
            st.info("Manual bidding is available for scripted auctions; dataset auctions replay their recorded bids.")
            mode = "Auto play"
        if mode == "Auto play":
            if b[1].button("Pause" if run["playing"] else "Play", type="primary", width="stretch",
                           icon=":material/pause:" if run["playing"] else ":material/play_arrow:", disabled=run["closed"]):
                run["playing"] = not run["playing"]
                st.rerun()
            if b[2].button("Next bid", icon=":material/skip_next:", width="stretch",
                           disabled=run["playing"] or run["closed"]):
                _auto_step(run, 1)
            if b[3].button("Skip to end", icon=":material/fast_forward:", width="stretch", disabled=run["closed"]):
                _auto_step(run, len(run["bids"]) + 1)
                st.rerun()  # redraw the buttons as "auction closed"
        else:
            run["playing"] = False
            with b[4]:
                m = st.columns([1.4, 1, 1])
                who = m[0].selectbox("Bidder", list(run["roles"]), label_visibility="collapsed")
                step = m[1].selectbox("Raise", [0.01, 0.03, 0.06], format_func=lambda v: f"+{v:.0%}",
                                      label_visibility="collapsed")
                if m[2].button("Place bid", type="primary", width="stretch", disabled=run["closed"]):
                    _place_bid(run, who, min(run["progress"] + 0.03, 0.99), round(run["price"] * (1 + step), 2))
            if b[1].button("End auction", width="stretch", disabled=run["closed"]):
                _close(run)
        reveal = b[2 if mode == "Manual" else 4].toggle("Reveal who is who", value=False)

    @st.fragment(run_every=0.8 if run["playing"] else None)
    def live():
        if run["playing"]:
            _auto_step(run, speed)
            if not run["playing"]:
                st.rerun()
        det: LiveDetector = run["detector"]
        tab_live, tab_compare = st.tabs(["Live auction", "Live vs after-auction"])
        with tab_compare:
            _comparison_tab(run, reveal)
        with tab_live:
            _live_tab(run, reveal, det)

    live()
    st.caption("Scripted bidders follow simple behaviour models: over 100 random auctions of each type, the detector "
               "caught a single shill 83% of the time and raised no false alarm in any normal auction; colluding shills "
               "are harder (70%). The detector only sees the bids, never the roles.")
