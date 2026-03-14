"""
ChronicCare Planner — Main Dashboard
Run with: streamlit run dashboard/app.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import time
import threading
from datetime import datetime
from collections import deque

from iot.simulator import get_simulator, EventType, PATIENT_PROFILES
from memory.patient_profile import PatientProfileManager

# ─── Page Config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="ChronicCare AI",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@300;400;500&display=swap');

/* Root theme */
:root {
    --bg-primary: #0a0e1a;
    --bg-secondary: #111827;
    --bg-card: #1a2235;
    --bg-card-hover: #1e2a40;
    --accent-cyan: #00d4ff;
    --accent-green: #00ff9d;
    --accent-amber: #ffb800;
    --accent-red: #ff4d6d;
    --accent-purple: #a78bfa;
    --text-primary: #e2e8f0;
    --text-secondary: #94a3b8;
    --border: #2d3748;
}

/* Global */
.stApp {
    background: var(--bg-primary);
    color: var(--text-primary);
    font-family: 'Space Grotesk', sans-serif;
}

/* Hide Streamlit branding */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1rem; max-width: 100% !important; }

/* Header */
.dashboard-header {
    background: linear-gradient(135deg, #0d1b2e 0%, #0a1628 50%, #0d1b2e 100%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: relative;
    overflow: hidden;
}
.dashboard-header::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at 30% 50%, rgba(0,212,255,0.05) 0%, transparent 60%);
    pointer-events: none;
}
.header-title {
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--accent-cyan);
    letter-spacing: -0.5px;
    margin: 0;
}
.header-subtitle {
    color: var(--text-secondary);
    font-size: 0.85rem;
    margin: 0.2rem 0 0 0;
    font-family: 'JetBrains Mono', monospace;
}
.live-badge {
    background: rgba(0,255,157,0.1);
    border: 1px solid rgba(0,255,157,0.3);
    color: var(--accent-green);
    padding: 0.3rem 0.9rem;
    border-radius: 100px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 1px;
    animation: pulse-green 2s infinite;
}
@keyframes pulse-green {
    0%, 100% { box-shadow: 0 0 0 0 rgba(0,255,157,0.3); }
    50% { box-shadow: 0 0 0 6px rgba(0,255,157,0); }
}

/* Vital Cards */
.vital-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem;
    position: relative;
    overflow: hidden;
    transition: all 0.3s ease;
}
.vital-card.alert-warning {
    border-color: rgba(255,184,0,0.5);
    background: linear-gradient(135deg, #1a2235 0%, #1a1a0a 100%);
}
.vital-card.alert-critical {
    border-color: rgba(255,77,109,0.6);
    background: linear-gradient(135deg, #1a2235 0%, #1a0a0f 100%);
    animation: pulse-red 1.5s infinite;
}
@keyframes pulse-red {
    0%, 100% { box-shadow: 0 0 0 0 rgba(255,77,109,0.2); }
    50% { box-shadow: 0 0 0 8px rgba(255,77,109,0); }
}
.vital-label {
    font-size: 0.7rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-weight: 600;
    margin-bottom: 0.5rem;
    font-family: 'JetBrains Mono', monospace;
}
.vital-value {
    font-size: 2rem;
    font-weight: 700;
    line-height: 1;
    font-family: 'JetBrains Mono', monospace;
}
.vital-unit {
    font-size: 0.75rem;
    color: var(--text-secondary);
    margin-top: 0.2rem;
    font-family: 'JetBrains Mono', monospace;
}

/* Reasoning Panel */
.reasoning-panel {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.5rem;
    height: 100%;
}
.panel-title {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: var(--accent-cyan);
    font-weight: 700;
    margin-bottom: 1rem;
    font-family: 'JetBrains Mono', monospace;
    border-bottom: 1px solid rgba(0,212,255,0.2);
    padding-bottom: 0.5rem;
}

/* Branch Cards */
.branch-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem;
    margin-bottom: 0.75rem;
    position: relative;
}
.branch-card.selected {
    border-color: rgba(0,212,255,0.5);
    background: rgba(0,212,255,0.05);
}
.branch-card.selected::before {
    content: '✓ SELECTED';
    position: absolute;
    top: 0.6rem;
    right: 0.8rem;
    font-size: 0.6rem;
    color: var(--accent-cyan);
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 1px;
    font-weight: 700;
}
.branch-name {
    font-size: 0.9rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 0.3rem;
}
.branch-desc {
    font-size: 0.75rem;
    color: var(--text-secondary);
    line-height: 1.5;
    margin-bottom: 0.6rem;
}
.score-bar {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.2rem;
}
.score-label {
    font-size: 0.6rem;
    color: var(--text-secondary);
    width: 90px;
    font-family: 'JetBrains Mono', monospace;
}

/* Alert box */
.alert-box {
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.5rem;
    font-size: 0.8rem;
    font-weight: 500;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.alert-critical-box {
    background: rgba(255,77,109,0.12);
    border: 1px solid rgba(255,77,109,0.4);
    color: #ff8fa3;
}
.alert-warning-box {
    background: rgba(255,184,0,0.1);
    border: 1px solid rgba(255,184,0,0.3);
    color: #ffd60a;
}

/* Agent log */
.agent-log {
    background: #0a0e1a;
    border: 1px solid #1e3a5f;
    border-radius: 8px;
    padding: 1rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #64ffda;
    max-height: 150px;
    overflow-y: auto;
    line-height: 1.8;
}

/* RAG context */
.rag-item {
    background: rgba(167,139,250,0.08);
    border-left: 2px solid rgba(167,139,250,0.5);
    border-radius: 0 6px 6px 0;
    padding: 0.5rem 0.8rem;
    margin-bottom: 0.4rem;
    font-size: 0.73rem;
    color: #c4b5fd;
    line-height: 1.5;
}

/* Care plan */
.care-plan-box {
    background: rgba(0,255,157,0.05);
    border: 1px solid rgba(0,255,157,0.2);
    border-radius: 10px;
    padding: 1rem;
    font-size: 0.8rem;
    color: var(--text-secondary);
    line-height: 1.7;
}

/* Reflexion */
.reflexion-box {
    background: rgba(255,184,0,0.05);
    border: 1px solid rgba(255,184,0,0.2);
    border-radius: 10px;
    padding: 1rem;
    margin-top: 0.5rem;
}
.reflexion-score {
    font-size: 2.5rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    color: var(--accent-amber);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--bg-secondary);
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] * {
    color: var(--text-primary) !important;
}

/* Buttons */
.stButton button {
    background: linear-gradient(135deg, #00d4ff 0%, #0099cc 100%) !important;
    color: #0a0e1a !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    letter-spacing: 0.5px !important;
    transition: all 0.2s ease !important;
}
.stButton button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(0,212,255,0.3) !important;
}

/* Selectbox */
.stSelectbox div[data-baseweb="select"] > div {
    background: var(--bg-card) !important;
    border-color: var(--border) !important;
}

div[data-testid="metric-container"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ─── Session State Init ───────────────────────────────────────────────────────

def init_session():
    defaults = {
        "patient_id": "P001",
        "readings": deque(maxlen=288),   # 24hr at 5-min intervals
        "latest_reading": None,
        "agent_result": None,
        "agent_logs": [],
        "reflexion_report": None,
        "agent_initialized": False,
        "agent": None,
        "is_running": False,
        "tick_count": 0,
        "use_llm": False,          # Toggle — can showcase without LLM
        "last_event": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()

# ─── Helpers ──────────────────────────────────────────────────────────────────

profile_manager = PatientProfileManager()

def get_vital_status(reading):
    if not reading:
        return "normal"
    alerts = reading.get("alerts", [])
    if any(a["level"] == "critical" for a in alerts):
        return "critical"
    if any(a["level"] == "warning" for a in alerts):
        return "warning"
    return "normal"

def color_for_glucose(val):
    if val < 70 or val > 250: return "#ff4d6d"
    if val < 80 or val > 180: return "#ffb800"
    return "#00ff9d"

def color_for_bp(systolic):
    if systolic > 180: return "#ff4d6d"
    if systolic > 140: return "#ffb800"
    return "#00ff9d"

def color_for_hr(hr):
    if hr > 120 or hr < 50: return "#ff4d6d"
    if hr > 100: return "#ffb800"
    return "#00d4ff"

def score_color(score):
    if score >= 0.8: return "#00ff9d"
    if score >= 0.6: return "#ffb800"
    return "#ff4d6d"

def hex_to_rgba(hex_color, alpha=0.1):
    """Convert hex color to rgba string for Plotly compatibility."""
    hex_color = hex_color.lstrip('#')
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f'rgba({r},{g},{b},{alpha})'

def make_sparkline(data, color):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=data, mode='lines',
        line=dict(color=color, width=2),
        fill='tozeroy',
        fillcolor=color.replace(')', ', 0.1)').replace('rgb', 'rgba') if 'rgb' in color else hex_to_rgba(color, 0.1),
    ))
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        height=60, paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        showlegend=False,
    )
    return fig

def make_timeline_chart(readings_list, metric, color, title, y_range=None):
    if not readings_list:
        return go.Figure()
    df = pd.DataFrame(list(readings_list))
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['timestamp'], y=df[metric],
        mode='lines', line=dict(color=color, width=2),
        fill='tozeroy',
        fillcolor=hex_to_rgba(color, 0.12),
        hovertemplate=f'<b>{title}</b><br>%{{y:.1f}}<br>%{{x|%H:%M}}<extra></extra>',
    ))
    fig.update_layout(
        margin=dict(l=40, r=20, t=30, b=30),
        height=200,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        title=dict(text=title, font=dict(color='#94a3b8', size=12), x=0),
        xaxis=dict(color='#475569', gridcolor='#1e293b', showgrid=True),
        yaxis=dict(color='#475569', gridcolor='#1e293b', showgrid=True, range=y_range),
        showlegend=False,
    )
    return fig

# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 🫀 ChronicCare AI")
    st.markdown("---")

    # Patient selector
    patient_options = {pid: f"{p['name']} ({p['condition'][:20]}...)"
                       for pid, p in PATIENT_PROFILES.items()}
    selected = st.selectbox(
        "Active Patient",
        list(patient_options.keys()),
        format_func=lambda x: patient_options[x]
    )
    if selected != st.session_state.patient_id:
        st.session_state.patient_id = selected
        st.session_state.readings.clear()
        st.session_state.agent_result = None

    p = profile_manager.get_profile(st.session_state.patient_id)
    if p:
        st.markdown(f"""
        <div style="background:#1a2235;border-radius:10px;padding:1rem;margin-top:0.5rem;font-size:0.8rem;color:#94a3b8;">
        <div style="color:#e2e8f0;font-weight:600;margin-bottom:0.5rem;">{p['name']}</div>
        <div>🎂 Age: {p['age']}</div>
        <div>🏥 {', '.join(p['conditions'])}</div>
        <div>🎯 Glucose: {p['target_glucose_min']}-{p['target_glucose_max']} mg/dL</div>
        <div>🎯 BP: &lt;{p['target_bp_systolic']}/{p['target_bp_diastolic']} mmHg</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### ⚡ Trigger Events")
    st.caption("Simulate health events for demo")

    sim = get_simulator(st.session_state.patient_id)

    if st.button("🍚 Post-Meal Spike", use_container_width=True):
        sim.trigger_event(EventType.POST_MEAL, 15)
        st.session_state.last_event = "Post-Meal Spike triggered"

    if st.button("😰 Stress Event", use_container_width=True):
        sim.trigger_event(EventType.STRESS, 12)
        st.session_state.last_event = "Stress Event triggered"

    if st.button("⚠️ Hypoglycemia", use_container_width=True):
        sim.trigger_event(EventType.HYPOGLYCEMIA, 8)
        st.session_state.last_event = "Hypoglycemia triggered"

    if st.button("🔴 Hypertensive Crisis", use_container_width=True):
        sim.trigger_event(EventType.HYPERTENSIVE_CRISIS, 10)
        st.session_state.last_event = "Hypertensive Crisis triggered"

    if st.button("🏃 Exercise", use_container_width=True):
        sim.trigger_event(EventType.EXERCISE, 10)
        st.session_state.last_event = "Exercise triggered"

    if st.session_state.last_event:
        st.success(st.session_state.last_event)

    st.markdown("---")
    st.session_state.use_llm = st.toggle("🤖 Enable AI Agent (Ollama)", value=st.session_state.use_llm)
    if st.session_state.use_llm:
        st.caption("Requires: ollama running + mistral model pulled")

    st.markdown("---")
    auto_refresh = st.toggle("▶ Auto-refresh (2s)", value=True)


# ─── Main Dashboard ───────────────────────────────────────────────────────────

# HEADER
st.markdown("""
<div class="dashboard-header">
    <div>
        <h1 class="header-title">🫀 ChronicCare Planner</h1>
        <p class="header-subtitle">Agentic AI • Long-Term Disease Management • IoT Connected</p>
    </div>
    <div class="live-badge">● LIVE MONITORING</div>
</div>
""", unsafe_allow_html=True)

# ─── Get latest reading ───────────────────────────────────────────────────────

sim = get_simulator(st.session_state.patient_id)
reading = sim.get_reading()
st.session_state.readings.append(reading)
st.session_state.latest_reading = reading
st.session_state.tick_count += 1

# Auto-trigger agent on alerts (if LLM enabled)
alerts = reading.get("alerts", [])
if alerts and st.session_state.use_llm:
    try:
        if st.session_state.agent is None:
            from agent.core_agent import ChronicCareAgent
            def log_step(msg):
                st.session_state.agent_logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
            st.session_state.agent = ChronicCareAgent(
                patient_id=st.session_state.patient_id,
                on_step=log_step
            )
        result = st.session_state.agent.respond_to_event(reading)
        if result["is_alert"]:
            st.session_state.agent_result = result
    except Exception as e:
        st.session_state.agent_logs.append(f"[Agent Error] {str(e)}")

# ─── VITAL SIGNS ROW ─────────────────────────────────────────────────────────

status = get_vital_status(reading)
glucose_color = color_for_glucose(reading["glucose_mgdl"])
bp_color = color_for_bp(reading["systolic_bp"])
hr_color = color_for_hr(reading["heart_rate"])

readings_list = list(st.session_state.readings)
glucose_hist = [r["glucose_mgdl"] for r in readings_list]
bp_hist = [r["systolic_bp"] for r in readings_list]
hr_hist = [r["heart_rate"] for r in readings_list]

col1, col2, col3, col4 = st.columns([1, 1, 1, 1])

with col1:
    card_class = "alert-critical" if reading["glucose_mgdl"] > 250 or reading["glucose_mgdl"] < 70 else ("alert-warning" if reading["glucose_mgdl"] > 180 else "")
    st.markdown(f"""
    <div class="vital-card {card_class}">
        <div class="vital-label">⚡ Blood Glucose</div>
        <div class="vital-value" style="color:{glucose_color}">{reading['glucose_mgdl']}</div>
        <div class="vital-unit">mg/dL · Target: {p['target_glucose_min']}-{p['target_glucose_max']}</div>
    </div>
    """, unsafe_allow_html=True)
    if len(glucose_hist) > 2:
        st.plotly_chart(make_sparkline(glucose_hist, glucose_color), use_container_width=True, config={"displayModeBar": False})

with col2:
    bp_class = "alert-critical" if reading["systolic_bp"] > 180 else ("alert-warning" if reading["systolic_bp"] > 140 else "")
    st.markdown(f"""
    <div class="vital-card {bp_class}">
        <div class="vital-label">💓 Blood Pressure</div>
        <div class="vital-value" style="color:{bp_color}">{reading['systolic_bp']:.0f}/{reading['diastolic_bp']:.0f}</div>
        <div class="vital-unit">mmHg · Target: &lt;{p['target_bp_systolic']}/{p['target_bp_diastolic']}</div>
    </div>
    """, unsafe_allow_html=True)
    if len(bp_hist) > 2:
        st.plotly_chart(make_sparkline(bp_hist, bp_color), use_container_width=True, config={"displayModeBar": False})

with col3:
    hr_class = "alert-warning" if reading["heart_rate"] > 100 else ""
    st.markdown(f"""
    <div class="vital-card {hr_class}">
        <div class="vital-label">🫀 Heart Rate</div>
        <div class="vital-value" style="color:{hr_color}">{reading['heart_rate']:.0f}</div>
        <div class="vital-unit">bpm · Normal: 60-100</div>
    </div>
    """, unsafe_allow_html=True)
    if len(hr_hist) > 2:
        st.plotly_chart(make_sparkline(hr_hist, hr_color), use_container_width=True, config={"displayModeBar": False})

with col4:
    event_colors = {
        "normal": ("#00ff9d", "✅ Normal"),
        "post_meal_spike": ("#ffb800", "🍚 Post-Meal"),
        "stress_spike": ("#ff8c42", "😰 Stress"),
        "hypoglycemia": ("#ff4d6d", "⚠️ Hypo"),
        "hypertensive_crisis": ("#ff4d6d", "🔴 HTN Crisis"),
        "exercise": ("#00d4ff", "🏃 Exercise"),
    }
    evt_color, evt_label = event_colors.get(reading["event"], ("#94a3b8", reading["event"]))
    alert_count = len(alerts)
    st.markdown(f"""
    <div class="vital-card">
        <div class="vital-label">📡 System Status</div>
        <div class="vital-value" style="color:{evt_color};font-size:1.1rem;padding-top:0.3rem">{evt_label}</div>
        <div class="vital-unit" style="margin-top:0.3rem">
            {'🚨 ' + str(alert_count) + ' active alert(s)' if alert_count else '✓ No alerts · Monitoring active'}
        </div>
        <div style="color:#475569;font-size:0.65rem;font-family:monospace;margin-top:0.5rem;">
            Tick #{st.session_state.tick_count} · {datetime.now().strftime('%H:%M:%S')}
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─── ALERTS ──────────────────────────────────────────────────────────────────

if alerts:
    st.markdown("")
    for alert in alerts:
        icon = "🚨" if alert["level"] == "critical" else "⚠️"
        cls = "alert-critical-box" if alert["level"] == "critical" else "alert-warning-box"
        st.markdown(f'<div class="alert-box {cls}">{icon} {alert["msg"]}</div>', unsafe_allow_html=True)

# ─── THREE PANEL LAYOUT ───────────────────────────────────────────────────────

st.markdown("")
left_col, mid_col, right_col = st.columns([1.2, 1.3, 1])

# LEFT — Charts
with left_col:
    st.markdown('<div class="panel-title">📊 VITAL TRENDS</div>', unsafe_allow_html=True)
    if len(readings_list) > 2:
        st.plotly_chart(
            make_timeline_chart(readings_list, "glucose_mgdl", "#00d4ff", "Glucose (mg/dL)", [40, 350]),
            use_container_width=True, config={"displayModeBar": False}
        )
        st.plotly_chart(
            make_timeline_chart(readings_list, "systolic_bp", "#a78bfa", "Systolic BP (mmHg)", [80, 220]),
            use_container_width=True, config={"displayModeBar": False}
        )
    else:
        st.info("Collecting data... readings will appear shortly.")

# MIDDLE — Agent Reasoning (ToT)
with mid_col:
    st.markdown('<div class="panel-title">🧠 AGENT REASONING — TREE OF THOUGHTS</div>', unsafe_allow_html=True)

    result = st.session_state.agent_result

    # Agent log
    if st.session_state.agent_logs:
        log_html = "".join([f"<div>▶ {log}</div>" for log in st.session_state.agent_logs[-6:]])
        st.markdown(f'<div class="agent-log">{log_html}</div>', unsafe_allow_html=True)
        st.markdown("")

    if result and result.get("tot_result"):
        tot = result["tot_result"]

        # RAG Context
        st.markdown('<div class="panel-title" style="font-size:0.6rem">📚 RAG — RETRIEVED GUIDELINES</div>', unsafe_allow_html=True)
        for doc in tot.rag_context[:2]:
            st.markdown(f'<div class="rag-item">"{doc[:120]}..."</div>', unsafe_allow_html=True)

        # Branches
        st.markdown('<div class="panel-title" style="font-size:0.6rem;margin-top:0.8rem">🌿 STRATEGY BRANCHES</div>', unsafe_allow_html=True)
        for branch in tot.branches:
            sel_class = "selected" if branch.selected else ""
            actions_html = "".join([f"<div>• {a}</div>" for a in branch.immediate_actions[:3]])
            st.markdown(f"""
            <div class="branch-card {sel_class}">
                <div class="branch-name">{branch.strategy_name}</div>
                <div class="branch-desc">{branch.description}</div>
                <div style="font-size:0.7rem;color:#64748b;margin-bottom:0.4rem">{actions_html}</div>
                <div style="display:flex;gap:1rem;flex-wrap:wrap;margin-top:0.4rem;">
                    <span style="font-size:0.65rem;font-family:monospace;color:{score_color(branch.effectiveness_score)}">
                        Effectiveness: {branch.effectiveness_score:.0%}
                    </span>
                    <span style="font-size:0.65rem;font-family:monospace;color:{score_color(branch.safety_score)}">
                        Safety: {branch.safety_score:.0%}
                    </span>
                    <span style="font-size:0.65rem;font-family:monospace;color:{score_color(branch.total_score)}">
                        Score: {branch.total_score:.2f}
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f'<div style="font-size:0.75rem;color:#94a3b8;font-style:italic;margin-top:0.5rem;">💡 {tot.reasoning_summary}</div>', unsafe_allow_html=True)

    elif not st.session_state.use_llm:
        st.markdown("""
        <div style="text-align:center;padding:2rem;color:#475569;">
            <div style="font-size:2rem;margin-bottom:0.5rem">🤖</div>
            <div style="font-size:0.85rem;">Enable AI Agent in sidebar to see<br>Tree of Thoughts reasoning</div>
            <div style="font-size:0.72rem;margin-top:0.5rem;color:#334155;">Requires Ollama + Mistral model</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="text-align:center;padding:2rem;color:#475569;">
            <div style="font-size:2rem;margin-bottom:0.5rem">👁️</div>
            <div style="font-size:0.85rem;">Monitoring vitals...<br>Agent activates on detected alerts</div>
            <div style="font-size:0.72rem;margin-top:0.5rem;color:#334155;">Trigger an event from sidebar to see reasoning</div>
        </div>
        """, unsafe_allow_html=True)

# RIGHT — Care Plan + Reflexion
with right_col:
    st.markdown('<div class="panel-title">📋 ACTIVE CARE PLAN</div>', unsafe_allow_html=True)

    if result and result.get("quick_response"):
        st.markdown(f'<div class="care-plan-box">{result["quick_response"]}</div>', unsafe_allow_html=True)
        if result.get("tot_result"):
            branch = result["tot_result"].selected_branch
            st.markdown(f"""
            <div style="background:rgba(0,212,255,0.06);border:1px solid rgba(0,212,255,0.2);border-radius:8px;padding:0.8rem;margin-top:0.5rem;font-size:0.75rem;">
                <div style="color:#00d4ff;font-weight:600;margin-bottom:0.4rem;">Monitoring Plan</div>
                <div style="color:#94a3b8;">{branch.monitoring_plan}</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        # Show default care plan from profile
        care_history = p.get("care_history", [])
        if care_history:
            last = care_history[-1]
            st.markdown(f"""
            <div class="care-plan-box">
                <div style="color:#00ff9d;font-weight:600;margin-bottom:0.4rem;">Last Intervention</div>
                <div>{last['recommendation']}</div>
                <div style="color:#64748b;font-size:0.7rem;margin-top:0.4rem;">📅 {last['date']} · {last['outcome']}</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown('<div class="care-plan-box">No active interventions. All readings within acceptable range. Continue current medication and lifestyle plan.</div>', unsafe_allow_html=True)

    # ── Reflexion Section ──
    st.markdown('<div class="panel-title" style="margin-top:1.2rem">🔄 REFLEXION — WEEKLY REVIEW</div>', unsafe_allow_html=True)

    if st.button("Run Weekly Reflexion Review", use_container_width=True):
        if st.session_state.use_llm and st.session_state.agent:
            with st.spinner("Running self-evaluation..."):
                care_plan_str = result["quick_response"] if result else "Maintain current medication schedule and lifestyle modifications."
                report = st.session_state.agent.run_reflexion(
                    care_plan=care_plan_str,
                    readings_history=readings_list
                )
                st.session_state.reflexion_report = report
        else:
            # Show demo reflexion
            from agent.reflexion import ReflexionReport
            st.session_state.reflexion_report = ReflexionReport(
                evaluation_date=datetime.now().strftime("%Y-%m-%d %H:%M"),
                care_plan_evaluated="Lifestyle modification + medication timing adjustment",
                predicted_outcome="Glucose reduction within 48-72 hours",
                actual_outcome=f"Avg glucose: {sum(glucose_hist[-20:])/max(len(glucose_hist[-20:]),1):.1f} mg/dL over last {len(readings_list)} readings",
                performance_score=0.72,
                what_worked=["Post-meal walking reduced spikes", "BP stable after sodium reduction"],
                what_failed=["Morning glucose still above target", "Stress spikes not anticipated"],
                root_cause_analysis="Dawn phenomenon contributing to morning elevations. Stress correlation stronger than modeled.",
                improvement_actions=["Add morning glucose correction protocol", "Implement stress-aware glucose monitoring", "Review Metformin timing"],
                updated_strategy="Context-aware plan differentiating weekday vs weekend patterns",
                agent_note="Patient's glucose is highly stress-reactive — consider this in all future interventions",
            )

    rpt = st.session_state.reflexion_report
    if rpt:
        score_color_val = score_color(rpt.performance_score)
        st.markdown(f"""
        <div class="reflexion-box">
            <div style="display:flex;align-items:center;gap:1rem;margin-bottom:0.8rem;">
                <div>
                    <div style="font-size:0.6rem;color:#94a3b8;font-family:monospace;letter-spacing:1px;">PERFORMANCE</div>
                    <div class="reflexion-score" style="color:{score_color_val}">{rpt.performance_score:.0%}</div>
                </div>
                <div style="font-size:0.75rem;color:#94a3b8;">
                    <div>{rpt.evaluation_date}</div>
                    <div style="margin-top:0.2rem;color:#64748b;">{rpt.root_cause_analysis[:100]}...</div>
                </div>
            </div>
            <div style="font-size:0.72rem;color:#94a3b8;">
                <div style="color:#00ff9d;margin-bottom:0.2rem">✅ What worked:</div>
                {''.join([f'<div>• {w}</div>' for w in rpt.what_worked])}
                <div style="color:#ff4d6d;margin:0.4rem 0 0.2rem">❌ What failed:</div>
                {''.join([f'<div>• {w}</div>' for w in rpt.what_failed])}
                <div style="color:#ffb800;margin:0.4rem 0 0.2rem">🔧 Improvements:</div>
                {''.join([f'<div>• {a}</div>' for a in rpt.improvement_actions[:2]])}
            </div>
            <div style="background:rgba(255,184,0,0.08);border-radius:6px;padding:0.5rem;margin-top:0.6rem;font-size:0.7rem;color:#fbbf24;font-style:italic;">
                💭 Agent Note: {rpt.agent_note}
            </div>
        </div>
        """, unsafe_allow_html=True)

# ─── Patient History ──────────────────────────────────────────────────────────

with st.expander("📖 Patient Care History & Profile"):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Medications**")
        for med in p.get("medications", []):
            st.markdown(f"- {med['name']} {med['dose']} — {med['frequency']}")
        st.markdown(f"**Lifestyle:** {p['lifestyle']['diet']}")
        st.markdown(f"**Exercise:** {p['lifestyle']['exercise']}")

    with c2:
        st.markdown("**Care Event History**")
        for h in p.get("care_history", [])[-4:]:
            st.markdown(f"- **{h['date']}**: {h['event']}")
            st.caption(f"  → {h['recommendation']}")
            st.caption(f"  ✓ {h['outcome']}")

# ─── UCI Diabetes Dataset Explorer ────────────────────────────────────────────

with st.expander("📊 UCI Diabetes Dataset — Real-World Data Foundation"):
    st.markdown("""
    <div style="font-size:0.82rem;color:#94a3b8;margin-bottom:1rem;line-height:1.6;">
        This project is grounded in the <b style="color:#00d4ff;">PIMA Indians Diabetes Dataset</b> from the
        <b>UCI Machine Learning Repository</b>. The dataset contains diagnostic measurements
        from <b>768 female patients</b> of Pima Indian heritage, used to predict diabetes onset.
        Our AI agent uses patterns from this real clinical data to inform its recommendations.
    </div>
    """, unsafe_allow_html=True)

    try:
        from ucimlrepo import fetch_ucirepo
        import os, json

        # Cache the dataset to avoid re-fetching
        cache_path = os.path.join("data", "datasets", "pima_diabetes_cache.json")
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)

        if os.path.exists(cache_path):
            with open(cache_path, "r") as f:
                cached = json.load(f)
            df_features = pd.DataFrame(cached["features"])
            df_targets = pd.DataFrame(cached["targets"])
        else:
            dataset = fetch_ucirepo(id=34)  # PIMA Diabetes
            df_features = dataset.data.features
            df_targets = dataset.data.targets
            # Cache for next run
            with open(cache_path, "w") as f:
                json.dump({
                    "features": df_features.to_dict(orient="list"),
                    "targets": df_targets.to_dict(orient="list"),
                }, f)

        df_full = pd.concat([df_features, df_targets], axis=1)

        # ── Dataset Overview ──
        dc1, dc2, dc3, dc4 = st.columns(4)
        dc1.metric("Samples", f"{len(df_full):,}")
        dc2.metric("Features", f"{len(df_features.columns)}")
        dc3.metric("Diabetic", f"{int(df_targets.iloc[:,0].sum())}")
        dc4.metric("Non-Diabetic", f"{int(len(df_targets) - df_targets.iloc[:,0].sum())}")

        # ── Data Preview ──
        st.markdown('<div class="panel-title" style="font-size:0.6rem;margin-top:0.8rem">📋 DATASET PREVIEW</div>', unsafe_allow_html=True)
        st.dataframe(df_full.head(10), use_container_width=True, height=250)

        # ── Feature Distributions ──
        st.markdown('<div class="panel-title" style="font-size:0.6rem;margin-top:0.8rem">📈 FEATURE DISTRIBUTIONS</div>', unsafe_allow_html=True)

        feat_col1, feat_col2 = st.columns(2)

        with feat_col1:
            # Glucose distribution
            fig_glucose = go.Figure()
            fig_glucose.add_trace(go.Histogram(
                x=df_features["Glucose"], nbinsx=30,
                marker_color='#00d4ff', opacity=0.8,
                name="Glucose"
            ))
            fig_glucose.update_layout(
                title=dict(text="Glucose Distribution", font=dict(color='#94a3b8', size=12)),
                height=250, margin=dict(l=40, r=20, t=40, b=30),
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                xaxis=dict(color='#475569', gridcolor='#1e293b', title="Glucose (mg/dL)"),
                yaxis=dict(color='#475569', gridcolor='#1e293b', title="Count"),
                showlegend=False,
            )
            st.plotly_chart(fig_glucose, use_container_width=True, config={"displayModeBar": False})

        with feat_col2:
            # Blood Pressure distribution
            fig_bp = go.Figure()
            fig_bp.add_trace(go.Histogram(
                x=df_features["BloodPressure"], nbinsx=30,
                marker_color='#a78bfa', opacity=0.8,
                name="Blood Pressure"
            ))
            fig_bp.update_layout(
                title=dict(text="Blood Pressure Distribution", font=dict(color='#94a3b8', size=12)),
                height=250, margin=dict(l=40, r=20, t=40, b=30),
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                xaxis=dict(color='#475569', gridcolor='#1e293b', title="Diastolic BP (mmHg)"),
                yaxis=dict(color='#475569', gridcolor='#1e293b', title="Count"),
                showlegend=False,
            )
            st.plotly_chart(fig_bp, use_container_width=True, config={"displayModeBar": False})

        # ── Correlation Heatmap ──
        st.markdown('<div class="panel-title" style="font-size:0.6rem;margin-top:0.8rem">🔗 FEATURE CORRELATION HEATMAP</div>', unsafe_allow_html=True)
        corr = df_full.corr(numeric_only=True)
        fig_corr = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr.columns, y=corr.columns,
            colorscale=[[0, '#0a0e1a'], [0.5, '#00d4ff'], [1, '#ff4d6d']],
            zmin=-1, zmax=1,
            text=corr.round(2).values,
            texttemplate='%{text}',
            textfont=dict(size=9, color='#e2e8f0'),
        ))
        fig_corr.update_layout(
            height=400, margin=dict(l=80, r=20, t=20, b=80),
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(color='#94a3b8', tickangle=45),
            yaxis=dict(color='#94a3b8'),
        )
        st.plotly_chart(fig_corr, use_container_width=True, config={"displayModeBar": False})

        # ── Key Insight ──
        st.markdown("""
        <div style="background:rgba(0,212,255,0.06);border:1px solid rgba(0,212,255,0.2);border-radius:8px;padding:0.8rem;font-size:0.75rem;color:#94a3b8;margin-top:0.5rem;">
            <span style="color:#00d4ff;font-weight:600;">💡 How this data is used:</span>
            The glucose ranges and BP patterns from this real-world clinical dataset inform our
            IoT simulator's baseline values, alert thresholds, and the medical knowledge base
            that powers the RAG-based recommendations. Real patient distributions ensure our
            simulated scenarios are clinically realistic.
        </div>
        """, unsafe_allow_html=True)

    except Exception as e:
        st.warning(f"Could not load UCI dataset: {e}. Install with: pip install ucimlrepo")

# ─── Auto Refresh ─────────────────────────────────────────────────────────────

if auto_refresh:
    time.sleep(2)
    st.rerun()
