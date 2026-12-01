"""Live Monitor page: replay test auctions bid by bid through the live detector.

Two data sources, each with the live model trained on that data:

* **Real UCI auctions** - held-out UCI test auctions, bid streams reconstructed
  from the UCI aggregates; real-data live model.
* **Simulated auctions** - held-out auctions of the made-up dataset, replayed
  from their recorded bid logs; live model trained on the made-up data.
"""

from __future__ import annotations

import json

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from config import settings
from dashboard.common import get_clean_data, get_manager, page_header
from src.realtime.engine import LiveDetector
from src.realtime.simulator import build_event_stream, profile_lookup_from

SOURCES = {
    "uci": {"label": "Real UCI auctions", "tag": "live"},
    "simulated": {"label": "Simulated auctions (made-up data)", "tag": "simulated_live"},
}


def _paths(source: str):
    if source == "simulated":
        from src.training.train_live_synthetic import LIVE_MODEL_FILE, LIVE_RESULTS_FILE
        return LIVE_MODEL_FILE, LIVE_RESULTS_FILE
    return settings.LIVE_MODEL_BUNDLE_FILE, settings.LIVE_RESULTS_FILE


@st.cache_resource(show_spinner=False)
def get_live_bundle(source: str = "uci") -> dict | None:
    model_file, _ = _paths(source)
    return joblib.load(model_file) if model_file.exists() else None


@st.cache_data(show_spinner=False)
def get_live_results(source: str = "uci") -> dict | None:
    _, results_file = _paths(source)
    return json.loads(results_file.read_text(encoding="utf-8")) if results_file.exists() else None


@st.cache_data(show_spinner=False)
def get_simulated_data() -> tuple[pd.DataFrame, pd.DataFrame, list] | None:
    from src.data.synthetic import SYNTHETIC_BIDS_FILE, SYNTHETIC_FILE
    from src.training.train_synthetic import TEST_FILE

    if not (SYNTHETIC_FILE.exists() and SYNTHETIC_BIDS_FILE.exists() and TEST_FILE.exists()):
        return None
    records = pd.read_csv(SYNTHETIC_FILE, dtype={settings.BIDDER_ID: str})
    bids = pd.read_csv(SYNTHETIC_BIDS_FILE, dtype={settings.BIDDER_ID: str})
    test_auctions = pd.read_csv(TEST_FILE)[settings.AUCTION_ID].drop_duplicates().tolist()
    return records, bids, test_auctions


def _new_session(source: str, n_auctions: int, seed: int, save: bool) -> dict:
    if source == "simulated":
        from src.realtime.bidlog import events_from_bid_log

        records, bids, test_auctions = get_simulated_data()
        auctions = pd.Series(test_auctions).sample(min(n_auctions, len(test_auctions)), random_state=seed).tolist()
        events = events_from_bid_log(records, bids, auctions, restagger_days=0.35)
        lookup_df = records
    else:
        df = get_clean_data()
        test = df[df["partition"] == "test"]
        auctions = (test[settings.AUCTION_ID].drop_duplicates()
                    .sample(min(n_auctions, test[settings.AUCTION_ID].nunique()), random_state=seed).tolist())
        events = build_event_stream(df, auctions, seed=seed)
        lookup_df = df
    detector = LiveDetector(get_live_bundle(source), profile_lookup=profile_lookup_from(lookup_df),
                            manager=get_manager() if save else None, source_tag=SOURCES[source]["tag"])
    return {"source": source, "detector": detector, "events": events,
            "idx": 0, "running": False, "feed": [], "sim_time": 0.0}


def _step(sess: dict, n_events: int) -> None:
    det = sess["detector"]
    for _ in range(n_events):
        if sess["idx"] >= len(sess["events"]):
            sess["running"] = False
            return
        e = sess["events"][sess["idx"]]
        sess["idx"] += 1
        sess["sim_time"] = e["time"]
        det.handle(e)
        if e["type"] == "bid":
            sess["feed"].append({"day": round(e["time"], 2), "auction": e["auction_id"],
                                 "bidder": e["bidder_id"], "bid #": e["bid_no"], "amount": e["amount"],
                                 "risk": round(det.risk[(e["auction_id"], e["bidder_id"])], 3)})
        elif e["type"] in ("open", "close"):
            sess["feed"].append({"day": round(e["time"], 2), "auction": e["auction_id"],
                                 "bidder": f"-- auction {e['type']}ed --", "bid #": None, "amount": None, "risk": None})


def _render_state(sess: dict) -> None:
    det: LiveDetector = sess["detector"]
    stats = det.stats()
    done = sess["idx"] >= len(sess["events"])
    c = st.columns(6)
    c[0].metric("Simulated time", f"day {sess['sim_time']:.2f}")
    c[1].metric("Auctions live", stats["auctions_open"])
    c[2].metric("Auctions closed", stats["auctions_closed"])
    c[3].metric("Bids scored", stats["bids"])
    c[4].metric("Alerts", stats["alerts"])
    c[5].metric("Latency / bid", f"{stats['latency_ms_mean']:.0f} ms")
    st.progress(sess["idx"] / max(1, len(sess["events"])),
                text="Replay finished" if done else f"Event {sess['idx']} of {len(sess['events'])}")

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("#### Alerts")
        if det.alerts:
            for a in reversed(det.alerts[-8:]):
                with st.container(border=True):
                    st.markdown(f":red[**Potential shill bidding**] - auction **{a.auction_id}**, bidder "
                                f"`{a.bidder_id}` - p = **{a.fraud_probability:.2f}** at "
                                f"**{a.auction_progress:.0%}** of the auction (after {a.bid_count} bids)"
                                + (f" - backlog #{a.backlog_id}" if a.backlog_id else ""))
                    for reason in a.reasons[:2]:
                        st.caption(reason)
        else:
            st.caption("No alerts yet.")
    with right:
        st.markdown("#### Live bid feed")
        feed = pd.DataFrame(sess["feed"][-12:][::-1])
        st.dataframe(feed, hide_index=True, width="stretch", height=330)

    table = det.live_table()
    if not table.empty:
        st.markdown("#### Auctions")
        summary = (table.groupby(settings.AUCTION_ID)
                   .agg(status=("status", "first"), progress=("progress", "max"), bidders=("bids", "size"),
                        bids=("bids", "sum"), max_risk=("fraud_probability", "max"), alerts=("alerted", "sum"))
                   .reset_index().sort_values(["status", "max_risk"], ascending=[False, False]))
        st.dataframe(summary, hide_index=True, width="stretch", column_config={
            "progress": st.column_config.ProgressColumn("progress", min_value=0.0, max_value=1.0, format="percent"),
            "max_risk": st.column_config.ProgressColumn("highest risk", min_value=0.0, max_value=1.0, format="%.2f"),
        })
        hist = pd.DataFrame(det.history)
        choices = summary[settings.AUCTION_ID].tolist()
        default = sess.get("chart_auction") if sess.get("chart_auction") in choices else choices[0]
        chosen = st.selectbox("Risk over time for auction", choices, index=choices.index(default), key="live_chart_pick")
        sess["chart_auction"] = chosen
        h = hist[hist[settings.AUCTION_ID] == chosen]
        fig = px.line(h, x="progress", y="fraud_probability", color=settings.BIDDER_ID, markers=True,
                      title=f"Bidder risk during auction {chosen}")
        fig.add_hline(y=det.threshold, line_dash="dash", annotation_text=f"alert threshold {det.threshold:.2f}")
        fig.update_xaxes(tickformat=".0%", title="auction progress", range=[0, 1])
        fig.update_yaxes(range=[0, 1.02], title="fraud probability")
        st.plotly_chart(fig, width="stretch")


def _evaluation_section(source: str) -> None:
    r = get_live_results(source)
    if not r:
        return
    s, rs = r["stream"], r["rule_stream"]
    with st.expander("How good is this live model? (measured on held-out test auctions)"):
        st.markdown(
            f"**{r['selected_model_name']}** using only in-auction clues "
            f"(`{', '.join(r['features'])}`), alert threshold **{r['threshold']:.2f}**.")
        st.dataframe(pd.DataFrame({
            "": ["Shill bidders caught", "False alarms", "Alert precision", "Median progress at first alert"],
            "Live model": [f"{s['tp']}/{s['shill_records']} ({s['recall']:.1%})", str(s["fp"]),
                           f"{s['precision']:.1%}", f"{s['median_detection_progress']:.0%}"],
            "Rule: Successive_Outbidding > 0": [f"{rs['tp']}/{rs['shill_records']} ({rs['recall']:.1%})", str(rs["fp"]),
                                                f"{rs['precision']:.1%}", f"{rs['median_detection_progress']:.0%}"],
        }), hide_index=True, width="stretch")
        curve = pd.DataFrame(r["progress_curve"])
        st.plotly_chart(px.line(curve.melt(id_vars="snapshot", value_vars=["precision", "recall", "pr_auc"]),
                                x="snapshot", y="value", color="variable", markers=True,
                                title="Live model quality by auction progress (test snapshots)")
                        .update_xaxes(tickformat=".0%").update_yaxes(range=[0, 1.02]), width="stretch")
        if source == "simulated":
            st.caption("Made-up data replayed from its recorded bid logs. Do not report as real-data results. "
                       "Full details: reports/synthetic_live_report.md.")
        else:
            f = r["fidelity"]
            st.caption(
                f"Bid streams are reconstructed from the UCI aggregates (Bidding_Ratio reproduced "
                f"{f['bidding_ratio_exact']:.0%}, Successive_Outbidding {f['successive_outbidding_exact']:.1%}). "
                "Full details: reports/live_detection_report.md.")


def render() -> None:
    page_header("Live Monitor",
                "Real-time early warning: every bid is scored the moment it is placed, using only "
                "information available while the auction is running.")
    source = st.segmented_control("Data source", list(SOURCES), default="uci", key="live_source",
                                  format_func=lambda k: SOURCES[k]["label"]) or "uci"
    if source == "uci" and (get_live_bundle("uci") is None or get_clean_data() is None):
        st.warning("No live model found. Run the pipeline first:\n\n```\npython run_pipeline.py\n```")
        return
    if source == "simulated" and (get_live_bundle("simulated") is None or get_simulated_data() is None):
        st.warning("No simulated live model found. Create the made-up data and train on it first:\n\n"
                   "```\npython make_synthetic_data.py\npython train_synthetic_model.py\n```")
        return
    if source == "simulated":
        st.warning("**Made-up data.** These auctions come from the simulated marketplace and are replayed from their "
                   "recorded bid logs, scored by a live model trained on the made-up data. They are not real auctions.",
                   icon=":material/science:")
    else:
        st.info("Bids are a **simulated replay** of held-out UCI test auctions reconstructed from the UCI data. "
                "In production the detector would receive a platform's live bid feed (see `src/realtime/api.py`).",
                icon=":material/sensors:")

    with st.container(border=True):
        c = st.columns([1.2, 1.2, 1, 1, 1, 1])
        n_auctions = c[0].slider("Auctions to replay", 3, 30, 8)
        speed = c[1].slider("Events per tick", 1, 25, 6, help="Events processed every ~0.7 s while running.")
        save = c[2].toggle("Save alerts to backlog", value=(source == "uci"), key=f"live_save_{source}",
                           help="Simulated alerts are saved with source 'simulated_live_alert'.")
        sess = st.session_state.get("live_session")
        new = c[3].button("New replay", icon=":material/restart_alt:", width="stretch")
        if new or sess is None or sess.get("source") != source:
            sess = st.session_state["live_session"] = _new_session(
                source, n_auctions, int(pd.Timestamp.now().timestamp()) % 10_000, save)
        running = sess["running"]
        if c[4].button("Pause" if running else "Start", type="primary", width="stretch",
                       icon=":material/pause:" if running else ":material/play_arrow:"):
            sess["running"] = not running
            st.rerun()
        if c[5].button("Step", icon=":material/skip_next:", width="stretch", disabled=sess["running"]):
            _step(sess, speed)

    @st.fragment(run_every=0.7 if sess["running"] else None)
    def live_view():
        if sess["running"]:
            _step(sess, speed)
            if not sess["running"]:
                st.rerun()  # replay finished: refresh the Start/Pause button
        _render_state(sess)

    live_view()
    _evaluation_section(source)
