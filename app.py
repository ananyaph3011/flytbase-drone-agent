import time
import streamlit as st
from agents import MultiAgentDroneOrchestrator

st.set_page_config(
    page_title="Drone Security Analyst Agent V2",
    page_icon="🚁",
    layout="wide",
)


@st.cache_resource
def load_orchestrator():
    return MultiAgentDroneOrchestrator(db_path="drone_agent.db", frames_path="frames.json")


orch = load_orchestrator()
memory = orch.memory

st.title("🚁 Drone Security Analyst Agent — V2 (Multi-Agent)")
st.caption("3-Agent Pure Python Pipeline (Perception → Reasoning → Action) • HITL Safety Gate • SQLite + FAISS • Observability Traces")

# One-Sentence AI Summary Banner
summary = orch.generate_summary()
st.info(f"**AI Patrol Summary:** {summary}")

# Fetch current state
frames = memory.get_all("frames")
alerts = memory.get_all("alerts")
active_alerts = [a for a in alerts if not a["suppressed"]]
high_alerts = [a for a in active_alerts if a["severity"] == "HIGH"]
actions = memory.get_all("pending_actions")
pending_actions = [a for a in actions if a["status"] == "PENDING_APPROVAL"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Frames Indexed", len(frames))
c2.metric("Active Alerts", len(active_alerts))
c3.metric("High Severity", len(high_alerts))
c4.metric("Pending HITL Actions", len(pending_actions))
c5.metric("Avg Search Latency", f"{memory.avg_search_latency_ms()} ms")

tab1, tab2, tab3, tab4 = st.tabs([
    "🚨 Patrol Replay & HITL Queue",
    "🔍 Forensic Search (RAG vs Keyword)",
    "🛰️ Observability & Traces",
    "💬 Q&A & Telemetry Charts",
])

# ------------------------------------------------------------------
# TAB 1: Live Patrol Replay, HITL Approval Queue & Alerts
# ------------------------------------------------------------------
with tab1:
    col_head, col_btn = st.columns([4, 1])
    with col_head:
        st.subheader("Human-in-the-Loop Action Queue & Alert Feed")
    with col_btn:
        if st.button("▶ Simulate Live Patrol", use_container_width=True):
            replay_box = st.empty()
            for f in frames:
                status_icon = "⚠️" if f["fallback_triggered"] else "✅"
                replay_box.info(
                    f"{status_icon} **Frame {f['frame_id']}/{len(frames)}** | `{f['timestamp']}` | "
                    f"`{f['zone']}` | Alt: `{f['altitude_m']}m` | Conf: `{f['confidence']}` — {f['description']}"
                )
                time.sleep(0.35)
            replay_box.success("Live patrol replay complete. All events processed by the 3-agent pipeline.")

    # Pending Autonomous Drone / Security Actions (HITL Safety Gate)
    st.markdown("#### Autonomous Action Requests (Safety Gate)")
    if not actions:
        st.write("No autonomous actions queued.")
    else:
        for act in actions:
            badge = (
                "⏳ PENDING APPROVAL"
                if act["status"] == "PENDING_APPROVAL"
                else (f"✅ {act['status']}" if act["status"] == "APPROVED" else f"❌ {act['status']}")
            )
            with st.container(border=True):
                left, right = st.columns([3.5, 1.5])
                with left:
                    st.markdown(
                        f"**{badge}** — `{act['action_type']}` | Frame `{act['frame_id']}` | `{act['timestamp']}` | `{act['zone']}`"
                    )
                    st.write(act["reason"])
                    st.caption(f"Parameters: `{act['parameters']}`")
                with right:
                    if act["status"] == "PENDING_APPROVAL":
                        b1, b2 = st.columns(2)
                        if b1.button("Approve", key=f"app_{act['action_id']}", use_container_width=True):
                            memory.resolve_action(act["action_id"], "APPROVED")
                            st.rerun()
                        if b2.button("Reject", key=f"rej_{act['action_id']}", use_container_width=True):
                            memory.resolve_action(act["action_id"], "REJECTED")
                            st.rerun()

    st.markdown("#### Security & Perception Alerts")
    for alert in alerts:
        sev_badge = (
            "🔴 HIGH"
            if alert["severity"] == "HIGH"
            else ("🟠 MEDIUM" if alert["severity"] == "MEDIUM" else "🟡 WARNING")
        )
        sup_txt = " *(Suppressed by Operator Feedback)*" if alert["suppressed"] else ""
        with st.container(border=True):
            a_left, a_right = st.columns([4, 1])
            with a_left:
                st.markdown(
                    f"**{sev_badge}**{sup_txt} — Frame `{alert['frame_id']}` | `{alert['timestamp']}` | `{alert['zone']}`"
                )
                st.write(alert["reason"])
            with a_right:
                if not alert["suppressed"] and alert["severity"] != "WARNING":
                    if st.button("Mark False Positive", key=f"fp_{alert['alert_id']}", use_container_width=True):
                        memory.mark_false_positive(alert["zone"], alert["object_label"])
                        st.rerun()

# ------------------------------------------------------------------
# TAB 2: Sub-Second Forensic Search (Semantic vs Keyword)
# ------------------------------------------------------------------
with tab2:
    st.subheader("Forensic Search: FAISS Semantic vs. SQL Keyword")
    query = st.text_input(
        "Search by object, activity, or time",
        value="blue truck",
        placeholder="e.g., blue truck, person at midnight, delivery van",
    )
    if query:
        sem_hits, sem_ms = memory.search_semantic(query, top_k=5)
        kw_hits, kw_ms = memory.search_keyword(query)

        col_sem, col_kw = st.columns(2)
        with col_sem:
            st.success(f"**Semantic Search (FAISS + MiniLM):** {len(sem_hits)} hits in **{sem_ms} ms**")
            for r in sem_hits:
                with st.container(border=True):
                    st.markdown(
                        f"**Frame {r['frame_id']}** | `{r['timestamp']}` | `{r['zone']}` | Score: `{r['score']}`"
                    )
                    st.write(r["description"])

        with col_kw:
            st.warning(f"**Keyword Search (SQL LIKE):** {len(kw_hits)} hits in **{kw_ms} ms**")
            if not kw_hits:
                st.write("No exact keyword match found — showing why semantic embeddings matter for natural queries like 'blue truck' → 'blue Ford F150'.")
            else:
                for r in kw_hits:
                    with st.container(border=True):
                        st.markdown(f"**Frame {r['frame_id']}** | `{r['timestamp']}` | `{r['zone']}`")
                        st.write(r["description"])

# ------------------------------------------------------------------
# TAB 3: Observability & Agent Trace Log
# ------------------------------------------------------------------
with tab3:
    st.subheader("Multi-Agent Observability & Tool Execution Traces")
    st.caption("Every handoff, tool call, latency measurement, and fallback trigger is logged in SQLite (zero external LangSmith dependency).")
    traces = memory.get_all("agent_traces")

    agents = ["All"] + sorted(list({t["agent_name"] for t in traces}))
    f_col1, f_col2 = st.columns(2)
    selected_agent = f_col1.selectbox("Filter by Agent", agents)
    only_fallbacks = f_col2.checkbox("Show only Fallback-Triggered events")

    filtered_traces = traces
    if selected_agent != "All":
        filtered_traces = [t for t in filtered_traces if t["agent_name"] == selected_agent]
    if only_fallbacks:
        filtered_traces = [t for t in filtered_traces if t["fallback_triggered"]]

    st.dataframe(filtered_traces, use_container_width=True)

# ------------------------------------------------------------------
# TAB 4: Grounded Follow-Up Q&A & Telemetry Charts
# ------------------------------------------------------------------
with tab4:
    st.subheader("Grounded Follow-Up Q&A")
    q = st.text_input(
        "Ask about today's patrol",
        placeholder="e.g., What objects entered the property twice today?",
    )
    if q:
        answer, ev_ids = orch.answer_followup(q)
        st.markdown(f"**Agent Answer:** {answer}")
        st.caption(f"Evidence Frame IDs retrieved from FAISS: {ev_ids}")

    st.divider()
    st.subheader("Patrol Telemetry: Altitude & Perception Confidence")
    chart_data = {
        "Altitude (m)": [f["altitude_m"] for f in frames],
        "Confidence (×100)": [round(f["confidence"] * 100, 1) for f in frames],
    }
    st.line_chart(chart_data)

    zones = ["All"] + sorted(list({f["zone"] for f in frames}))
    sel_zone = st.selectbox("Filter Frame Log by Zone", zones)
    filtered_frames = frames if sel_zone == "All" else [f for f in frames if f["zone"] == sel_zone]
    st.dataframe(filtered_frames, use_container_width=True)
