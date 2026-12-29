"""Dark-themed Streamlit dashboard for the Drone Security Analyst Agent."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from engine import (
    DEFAULT_DB_PATH,
    DEFAULT_FRAMES_PATH,
    DroneSecurityEngine,
    answer_followup_question,
    generate_one_sentence_summary,
)

st.set_page_config(
    page_title="Drone Security Analyst Agent",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Dark SOC-inspired theme CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b0f17;
        color: #e2e8f0;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #111827 0%, #162235 60%, #0f1d2e 100%);
        border: 1px solid #24344d;
        border-left: 4px solid #38bdf8;
        border-radius: 12px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.1rem;
    }
    .hero-label {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #38bdf8;
        margin-bottom: 0.35rem;
    }
    .hero-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0 0 0.45rem 0;
    }
    .hero-summary {
        font-size: 0.98rem;
        line-height: 1.5;
        color: #cbd5e1;
        margin: 0;
    }
    .kpi-card {
        background: #131a26;
        border: 1px solid #233044;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.85rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.1;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 0.25rem;
    }
    .kpi-high { color: #f87171; }
    .kpi-active { color: #fbbf24; }
    .kpi-latency { color: #38bdf8; }
    .alert-card {
        background: #131a26;
        border: 1px solid #233044;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.65rem;
    }
    .alert-HIGH { border-left: 4px solid #ef4444; }
    .alert-MEDIUM { border-left: 4px solid #f59e0b; }
    .alert-WARNING { border-left: 4px solid #38bdf8; }
    .alert-FP {
        border-left: 4px solid #64748b;
        opacity: 0.65;
    }
    .badge {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        margin-right: 0.45rem;
    }
    .badge-HIGH { background: rgba(239,68,68,0.18); color: #f87171; border: 1px solid rgba(239,68,68,0.45); }
    .badge-MEDIUM { background: rgba(245,158,11,0.18); color: #fbbf24; border: 1px solid rgba(245,158,11,0.45); }
    .badge-WARNING { background: rgba(56,189,248,0.16); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.45); }
    .badge-FP { background: rgba(100,116,139,0.22); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.4); }
    .meta-pill {
        display: inline-block;
        background: #0f1621;
        border: 1px solid #263449;
        color: #94a3b8;
        border-radius: 6px;
        padding: 0.12rem 0.45rem;
        font-size: 0.76rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        margin-right: 0.35rem;
        margin-top: 0.3rem;
    }
    .search-card {
        background: #131a26;
        border: 1px solid #233044;
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.6rem;
    }
    .answer-box {
        background: #111b29;
        border: 1px solid #29415e;
        border-left: 4px solid #22c55e;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.75rem 0 1rem 0;
        color: #e2e8f0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid #1f2a3c;
    }
    .stTabs [data-baseweb="tab"] {
        background: #111824;
        border: 1px solid #223045;
        border-bottom: none;
        border-radius: 8px 8px 0 0;
        color: #94a3b8;
        padding: 0.5rem 1rem;
    }
    .stTabs [aria-selected="true"] {
        background: #182334 !important;
        color: #f8fafc !important;
        border-color: #38bdf8 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_engine() -> DroneSecurityEngine:
    engine = DroneSecurityEngine(
        db_path=DEFAULT_DB_PATH,
        frames_path=DEFAULT_FRAMES_PATH,
        auto_ingest=True,
    )
    return engine


engine = get_engine()

# Ensure summary is generated once per session and refreshed when alerts change
if "summary_text" not in st.session_state:
    st.session_state["summary_text"] = generate_one_sentence_summary(engine)
if "last_search" not in st.session_state:
    st.session_state["last_search"] = None
if "last_qa" not in st.session_state:
    st.session_state["last_qa"] = None

kpis = engine.get_kpis()

# ---------------------------------------------------------------------------
# Top Banner & KPI Cards
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-label">Edge Drone Security Analyst • Fixed-Property Docked Patrol</div>
        <h1 class="hero-title">Autonomous Patrol Intelligence Console</h1>
        <p class="hero-summary"><strong>AI Summary:</strong> {st.session_state["summary_text"]}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Total Frames</div>
            <div class="kpi-value">{kpis["total_frames"]}</div>
            <div class="kpi-sub">Indexed in SQLite + {engine.search_index.backend}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Active Alerts</div>
            <div class="kpi-value kpi-active">{kpis["active_alerts"]}</div>
            <div class="kpi-sub">HIGH, MEDIUM &amp; WARNING</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">High Alerts</div>
            <div class="kpi-value kpi-high">{kpis["high_alerts"]}</div>
            <div class="kpi-sub">Restricted night detections</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    avg_lat = kpis["avg_search_latency_ms"]
    lat_sub = (
        f"Across {len(engine.search_index.latencies_ms)} query(s)"
        if engine.search_index.latencies_ms
        else "Run a forensic search"
    )
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Avg Search Latency</div>
            <div class="kpi-value kpi-latency">{avg_lat:.1f} ms</div>
            <div class="kpi-sub">{lat_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Alert Feed & Telemetry",
        "Forensic Search",
        "Follow-Up Q&A",
        "Full Frame Log",
    ]
)

# --- Tab 1: Alert Feed & Telemetry ---
with tab1:
    f_col1, f_col2, f_col3 = st.columns([2, 2, 1])
    with f_col1:
        sev_filter = st.multiselect(
            "Filter by Severity",
            options=["HIGH", "MEDIUM", "WARNING"],
            default=["HIGH", "MEDIUM", "WARNING"],
        )
    with f_col2:
        status_filter = st.selectbox(
            "Status View",
            options=["All", "Active Only", "False Positives Only"],
            index=0,
        )
    with f_col3:
        st.write("")
        if st.button("Refresh Summary", use_container_width=True):
            st.session_state["summary_text"] = generate_one_sentence_summary(engine)
            st.rerun()

    status_arg = None
    if status_filter == "Active Only":
        status_arg = "active"
    elif status_filter == "False Positives Only":
        status_arg = "false_positive"

    alerts = [
        a
        for a in engine.logger.get_alerts(status=status_arg)
        if a["severity"] in sev_filter
    ]

    if not alerts:
        st.info("No alerts match the current filters.")
    else:
        for alert in alerts:
            is_fp = alert["status"] == "false_positive"
            card_cls = "alert-FP" if is_fp else f"alert-{alert['severity']}"
            badge_cls = "badge-FP" if is_fp else f"badge-{alert['severity']}"
            badge_text = "FALSE POSITIVE" if is_fp else alert["severity"]
            perc_label = (
                f"⚠ Warning ({', '.join(alert['perception_reasons'])})"
                if alert["perception_warning"]
                else "✓ Reliable"
            )

            c_info, c_btn = st.columns([5, 1.35])
            with c_info:
                st.markdown(
                    f"""
                    <div class="alert-card {card_cls}">
                        <div>
                            <span class="badge {badge_cls}">{badge_text}</span>
                            <strong style="color:#f1f5f9;">{alert["message"]}</strong>
                        </div>
                        <div>
                            <span class="meta-pill">Frame #{alert["frame_id"]}</span>
                            <span class="meta-pill">🕒 {alert["timestamp"]}</span>
                            <span class="meta-pill">📍 {alert["zone"]}</span>
                            <span class="meta-pill">🛫 {alert["altitude_m"]:.1f}m</span>
                            <span class="meta-pill">💡 {alert["lighting"]}</span>
                            <span class="meta-pill">Conf {alert["confidence"]:.2f}</span>
                            <span class="meta-pill">{perc_label}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_btn:
                st.write("")
                if not is_fp:
                    if st.button(
                        "Mark False Positive",
                        key=f"fp_btn_{alert['alert_id']}",
                        use_container_width=True,
                    ):
                        engine.mark_false_positive(alert["alert_id"])
                        st.session_state["summary_text"] = generate_one_sentence_summary(
                            engine
                        )
                        st.toast(
                            f"Suppressed future '{alert['object_label']}' alerts in {alert['zone']}.",
                            icon="✅",
                        )
                        st.rerun()
                else:
                    st.caption("Suppressed in SQLite")

    fp_rows = engine.logger.get_false_positive_feedback()
    if fp_rows:
        with st.expander(f"Recorded False-Positive Feedback ({len(fp_rows)})"):
            st.dataframe(pd.DataFrame(fp_rows), use_container_width=True, hide_index=True)

# --- Tab 2: Forensic Search ---
with tab2:
    st.caption(
        f"Semantic index backend: `{engine.search_index.backend}` "
        "(primary: FAISS + sentence-transformers/all-MiniLM-L6-v2)."
    )
    sc1, sc2, sc3 = st.columns([5, 1.2, 1.2])
    with sc1:
        query_text = st.text_input(
            "Natural-language forensic search",
            placeholder='Try "blue truck", "person at midnight", "high altitude deer"...',
            label_visibility="collapsed",
        )
    with sc2:
        top_k = st.number_input("Top K", min_value=1, max_value=20, value=5, label_visibility="collapsed")
    with sc3:
        run_search = st.button("Search Frames", type="primary", use_container_width=True)

    if run_search and query_text.strip():
        st.session_state["last_search"] = engine.search_frames(
            query_text.strip(), top_k=int(top_k)
        )
        st.rerun()

    search_out = st.session_state["last_search"]
    if search_out:
        st.markdown(
            f"**Query:** `{search_out['query']}` &nbsp;|&nbsp; "
            f"**Search Latency:** `{search_out['latency_ms']:.2f} ms` &nbsp;|&nbsp; "
            f"**Matches:** `{len(search_out['results'])}`"
        )
        for item in search_out["results"]:
            objs = ", ".join(item["objects"]) if item["objects"] else "none"
            perc_tag = "⚠ Perception Warning" if item["perception_warning"] else "✓ Reliable"
            st.markdown(
                f"""
                <div class="search-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <strong style="color:#f8fafc;">Frame #{item["frame_id"]} — {item["zone"]} ({item["timestamp"]})</strong>
                        <span class="badge badge-WARNING">Score {item["score"]:.3f}</span>
                    </div>
                    <p style="margin:0.35rem 0 0.25rem 0; color:#cbd5e1;">{item["description"]}</p>
                    <div>
                        <span class="meta-pill">Objects: {objs}</span>
                        <span class="meta-pill">Alt {item["altitude_m"]:.1f}m</span>
                        <span class="meta-pill">Light {item["lighting"]}</span>
                        <span class="meta-pill">Conf {item["confidence"]:.2f}</span>
                        <span class="meta-pill">{perc_tag}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info('Enter a search query above (for example, "blue truck" or "person at midnight").')

# --- Tab 3: Follow-Up Q&A ---
with tab3:
    st.caption(
        "Grounded Q&A retrieves evidence frames from SQLite/FAISS and calls Gemini "
        "when `GEMINI_API_KEY` is configured (with a deterministic offline fallback)."
    )
    qc1, qc2 = st.columns([5, 1.3])
    with qc1:
        question_text = st.text_input(
            "Ask a follow-up question",
            placeholder='Try "What objects entered twice today?" or "When did loitering happen?"',
            label_visibility="collapsed",
        )
    with qc2:
        ask_btn = st.button("Ask Analyst", type="primary", use_container_width=True)

    if ask_btn and question_text.strip():
        st.session_state["last_qa"] = answer_followup_question(
            question_text.strip(), engine=engine
        )
        st.rerun()

    qa_out = st.session_state["last_qa"]
    if qa_out:
        id_pills = " ".join(
            f'<span class="meta-pill">Frame #{fid}</span>'
            for fid in qa_out["evidence_frame_ids"]
        )
        st.markdown(
            f"""
            <div class="answer-box">
                <div style="font-size:0.74rem; text-transform:uppercase; letter-spacing:0.08em; color:#4ade80; margin-bottom:0.35rem;">
                    Grounded Answer • Source: {qa_out["source"]} • {qa_out["latency_ms"]:.1f} ms
                </div>
                <div style="font-size:0.98rem; line-height:1.55;">{qa_out["answer"]}</div>
                <div style="margin-top:0.55rem;">
                    <span style="font-size:0.78rem; color:#94a3b8; margin-right:0.4rem;">Evidence Frame IDs:</span>
                    {id_pills if id_pills else '<span class="meta-pill">None</span>'}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if qa_out["evidence_frames"]:
            ev_df = pd.DataFrame(
                [
                    {
                        "Frame ID": f["frame_id"],
                        "Timestamp": f["timestamp"],
                        "Zone": f["zone"],
                        "Altitude (m)": f["altitude_m"],
                        "Lighting": f["lighting"],
                        "Objects": ", ".join(f["objects"]),
                        "Description": f["description"],
                    }
                    for f in qa_out["evidence_frames"]
                ]
            )
            st.dataframe(ev_df, use_container_width=True, hide_index=True)
    else:
        st.info('Ask a question such as "What objects entered twice today?" to inspect grounded evidence.')

# --- Tab 4: Full Frame Log ---
with tab4:
    all_frames = engine.logger.get_frames()
    zones = sorted({f["zone"] for f in all_frames})
    lightings = sorted({f["lighting"] for f in all_frames})

    lc1, lc2, lc3, lc4 = st.columns([2, 2, 2, 2])
    with lc1:
        selected_zones = st.multiselect("Zone", options=zones, default=zones)
    with lc2:
        selected_lights = st.multiselect("Lighting", options=lightings, default=lightings)
    with lc3:
        min_alt, max_alt = st.slider(
            "Altitude Range (m)", min_value=15.0, max_value=55.0, value=(15.0, 55.0), step=0.5
        )
    with lc4:
        only_warnings = st.checkbox("Only Perception Warnings", value=False)

    filtered = [
        f
        for f in all_frames
        if f["zone"] in selected_zones
        and f["lighting"] in selected_lights
        and min_alt <= f["altitude_m"] <= max_alt
        and (not only_warnings or f["perception_warning"])
    ]

    st.caption(f"Showing {len(filtered)} of {len(all_frames)} patrol frames.")
    if filtered:
        df = pd.DataFrame(
            [
                {
                    "Frame ID": f["frame_id"],
                    "Timestamp": f["timestamp"],
                    "Zone": f["zone"],
                    "Altitude (m)": f["altitude_m"],
                    "Lighting": f["lighting"],
                    "Objects": ", ".join(f["objects"]),
                    "Confidence": f["confidence"],
                    "Perception Warning": "YES" if f["perception_warning"] else "NO",
                    "Description": f["description"],
                }
                for f in filtered
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No frames match the selected telemetry and zone filters.")
