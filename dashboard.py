"""
FloraSense AI — Smart Plant Stress Monitoring Dashboard
=========================================================
Real-time plant health monitoring using an ESP32 microcontroller
connected over Wi-Fi.  The dashboard only activates after a
successful ESP32 connection.

Hardware (ESP32 30-pin):
    â€¢ Soil Moisture Sensor
    â€¢ DHT11  (temperature + humidity)
    â€¢ Piezo vibration sensor
    â€¢ ADXL345 accelerometer
    â€¢ MPU6050 motion sensor

Configuration:
    Set ESP32_IP below to your ESP32's IP address, e.g.:
        ESP32_IP = "http://192.168.1.105/sensor"

Run:
    python train_model.py        â† train once
    streamlit run dashboard.py  â† start dashboard
"""

import os
import sys
import time
import random
import threading
from datetime import datetime
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── ESP32 client ──────────────────────────────────────────────────
from esp32_client import ESP32Client, SensorReading

# ── pygame for music playback ─────────────────────────────────────
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────
# â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•╗
# ║          U S E R   C O N F I G U R A T I O N               ║
# â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# Change this to your ESP32's IP address shown in Serial Monitor:
ESP32_IP: str = "http://192.168.x.x/sensor"

# How often to fetch new sensor data (seconds)
FETCH_INTERVAL: int = 3

# Sensor history length (max readings kept)
MAX_HISTORY: int = 60
# ─────────────────────────────────────────────────────────────────

MODEL_PATH = os.path.join("models", "plant_model.pkl")

# ─────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FloraSense AI — Plant Monitor",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# CONSTANTS — Plant States
# ─────────────────────────────────────────────────────────────────

# Maps encoded integer label → display info + music folder
STATES: dict = {
    "Happy": {
        "icon":        "🌿",
        "color":       "#27ae60",
        "bg":          "#eafaf1",
        "music_folder": os.path.join("music", "happy"),
        "description": "Your plant is thriving! All sensor readings are optimal.",
        "advice":      "Keep up the current care routine.",
        "alert":       False,
    },
    "SlightStress": {
        "icon":        "🌤️",
        "color":       "#f39c12",
        "bg":          "#fef9e7",
        "music_folder": os.path.join("music", "slight_stress"),
        "description": "Minor stress detected. The plant may need slight adjustments.",
        "advice":      "Check moisture levels and ensure adequate indirect light.",
        "alert":       False,
    },
    "HighStress": {
        "icon":        "🔥",
        "color":       "#e67e22",
        "bg":          "#fdf2e9",
        "music_folder": os.path.join("music", "high_stress"),
        "description": "Significant stress! The plant is struggling with environmental conditions.",
        "advice":      "Reduce temperature exposure, increase humidity and check root health.",
        "alert":       True,
    },
    "NeedWater": {
        "icon":        "💧",
        "color":       "#2980b9",
        "bg":          "#eaf4fb",
        "music_folder": os.path.join("music", "need_water"),
        "description": "Soil moisture critically low. The plant is thirsty!",
        "advice":      "Water immediately and ensure proper drainage.",
        "alert":       True,
    },
    "Critical": {
        "icon":        "☠️",
        "color":       "#c0392b",
        "bg":          "#fdedec",
        "music_folder": os.path.join("music", "critical"),
        "description": "Emergency! The plant is in critical danger of dying.",
        "advice":      "Immediate intervention required: water, cooling and care.",
        "alert":       True,
    },
}

OPTIMAL = {
    "moisture":    (40, 70),
    "temperature": (18, 26),
    "humidity":    (50, 72),
    "vibration":   (0.0, 0.30),
}

# ─────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2a 50%, #112240 100%);
    color: #e8f4f8;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #161b22 100%);
    border-right: 1px solid #21262d;
}
[data-testid="stSidebar"] * { color: #c9d1d9 !important; }

/* Connection status pill */
.conn-pill {
    display: inline-block;
    padding: 4px 16px;
    border-radius: 20px;
    font-size: .82rem;
    font-weight: 600;
    letter-spacing: .05em;
    margin-bottom: 10px;
}
.conn-ok   { background: rgba(46,204,113,.2); color: #2ecc71;
              border: 1px solid #2ecc71; }
.conn-fail { background: rgba(231,76,60,.2);  color: #e74c3c;
              border: 1px solid #e74c3c; }

/* Metric cards */
.metric-card {
    background: rgba(255,255,255,.06);
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 16px;
    padding: 16px 14px;
    text-align: center;
    backdrop-filter: blur(12px);
    transition: transform .2s, box-shadow .2s;
}
.metric-card:hover { transform: translateY(-3px);
                     box-shadow: 0 8px 28px rgba(0,0,0,.5); }
.metric-value { font-size: 1.85rem; font-weight: 700; margin-bottom: 2px; }
.metric-label { font-size: .72rem; opacity: .65;
                letter-spacing: .08em; text-transform: uppercase; }

/* Status banner */
.status-banner {
    border-radius: 18px;
    padding: 24px 28px;
    margin: 8px 0 18px;
    border-left: 8px solid;
    box-shadow: 0 4px 24px rgba(0,0,0,.4);
}
.status-title   { font-size: 2.1rem; font-weight: 800; margin-bottom: 6px; }
.status-desc    { font-size: .96rem; opacity: .88; margin-bottom: 4px; }
.status-advice  { font-size: .87rem; font-style: italic; opacity: .72; }

.section-title {
    font-size: 1.05rem; font-weight: 700; color: #58a6ff;
    border-bottom: 2px solid #1f6feb;
    padding-bottom: 5px; margin: 22px 0 10px;
    letter-spacing: .06em; text-transform: uppercase;
}

@keyframes pulse-red {
    0%,100% { opacity: 1; box-shadow: 0 0  0   rgba(231,76,60,0); }
    50%      { opacity: .85; box-shadow: 0 0 24px rgba(231,76,60,.6); }
}
.critical-pulse { animation: pulse-red 1.5s ease-in-out infinite; }

.music-bar {
    background: rgba(56,189,248,.1);
    border: 1px solid rgba(56,189,248,.3);
    border-radius: 12px;
    padding: 10px 20px;
    text-align: center;
    font-size: .9rem;
    color: #38bdf8;
    margin-top: 12px;
}

.footer {
    text-align: center; font-size: .72rem; opacity: .4;
    margin-top: 44px; padding-top: 10px;
    border-top: 1px solid rgba(255,255,255,.08);
}

/* Connection setup card */
.setup-card {
    background: rgba(255,255,255,.05);
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 20px;
    padding: 36px 40px;
    max-width: 620px;
    margin: 60px auto;
    backdrop-filter: blur(14px);
    box-shadow: 0 12px 48px rgba(0,0,0,.5);
}
</style>
"""

# ─────────────────────────────────────────────────────────────────
# MUSIC PLAYER (pygame-based, runs server-side)
# ─────────────────────────────────────────────────────────────────

def init_pygame() -> bool:
    """Initialise pygame.mixer once per session. Returns True if ready."""
    if not PYGAME_AVAILABLE:
        return False
    if not pygame.get_init():
        try:
            pygame.init()
            pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
        except Exception as e:
            return False
    return True


def get_songs(folder: str) -> list[str]:
    """Return sorted list of .mp3 files in folder, or empty list."""
    if not os.path.isdir(folder):
        return []
    return sorted([
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(".mp3")
    ])


def play_music(label: str) -> Optional[str]:
    """
    Play a random song from the folder for `label`.
    Rules:
      - Never repeat the same song twice consecutively.
      - Stop current track before playing new one.
    Returns the filepath of the song being played, or None.
    """
    if not init_pygame():
        return None

    state_info = STATES.get(label, {})
    folder     = state_info.get("music_folder", "")
    songs      = get_songs(folder)

    if not songs:
        return None

    last = st.session_state.get("last_song", None)

    # Filter out the previous song if alternatives exist
    choices = [s for s in songs if s != last] or songs
    song    = random.choice(choices)

    try:
        pygame.mixer.music.stop()
        pygame.mixer.music.load(song)
        pygame.mixer.music.play(-1)   # -1 = loop indefinitely
        st.session_state["last_song"] = song
        return song
    except Exception:
        return None


def stop_music() -> None:
    if PYGAME_AVAILABLE and pygame.get_init():
        pygame.mixer.music.stop()


# ─────────────────────────────────────────────────────────────────
# ML MODEL LOADER
# ─────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="🔬 Loading AI model â€¦")
def load_ml_model(path: str):
    """Load and cache the joblib model bundle."""
    if not os.path.exists(path):
        return None
    return joblib.load(path)


# ─────────────────────────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────────────────────────

def predict(bundle: dict, reading: SensorReading) -> tuple[str, np.ndarray]:
    """
    Run model inference on a SensorReading.
    Returns (label_string, probabilities_array).
    """
    model        = bundle["model"]
    encoder      = bundle["encoder"]
    feature_cols = bundle["feature_cols"]

    X = np.array([[getattr(reading, f, 0) for f in feature_cols]])
    idx   = int(model.predict(X)[0])
    probs = model.predict_proba(X)[0]
    label = encoder.inverse_transform([idx])[0]
    return label, probs


# ─────────────────────────────────────────────────────────────────
# HEALTH SCORE
# ─────────────────────────────────────────────────────────────────

def health_score(r: SensorReading) -> float:
    """Composite 0 – 100 health score (higher = better)."""
    m = max(0, min(100, (r.moisture    - 5)  / 70  * 100))
    t = max(0, min(100, 100 - abs(r.temperature - 22) / 14 * 100))
    h = max(0, min(100, (r.humidity    - 10) / 70  * 100))
    v = max(0, min(100, (1 - r.vibration) * 100))
    return round(0.30*m + 0.30*t + 0.20*h + 0.20*v, 1)


# ─────────────────────────────────────────────────────────────────
# PLOTLY CHARTS
# ─────────────────────────────────────────────────────────────────

def gauge_chart(value: float, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = value,
        title = {"text": "Plant Health Score", "font": {"size": 16, "color": "#c9d1d9"}},
        gauge = {
            "axis":      {"range": [0, 100], "tickcolor": "#8b949e",
                          "tickfont": {"color": "#8b949e", "size": 9}},
            "bar":       {"color": color},
            "bgcolor":   "rgba(255,255,255,.05)",
            "bordercolor": "rgba(255,255,255,.1)",
            "steps": [
                {"range": [0,  30], "color": "rgba(231,76,60,.22)"},
                {"range": [30, 60], "color": "rgba(241,196,15,.18)"},
                {"range": [60,100], "color": "rgba(46,204,113,.18)"},
            ],
        },
        number = {"font": {"color": "#e8f4f8", "size": 40}, "suffix": "/100"},
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=20, r=20, t=50, b=10), height=230,
                      font=dict(color="#c9d1d9"))
    return fig


def radar_chart(r: SensorReading) -> go.Figure:
    norm_m = min(100, r.moisture)
    norm_t = max(0, 100 - abs(r.temperature - 22) / 14 * 100)
    norm_h = min(100, r.humidity)
    norm_v = (1 - r.vibration) * 100

    cats = ["Moisture", "Temp OK", "Humidity", "Stability"]
    vals = [round(norm_m, 1), round(norm_t, 1), round(norm_h, 1), round(norm_v, 1)]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=vals + [vals[0]], theta=cats + [cats[0]],
        fill="toself", fillcolor="rgba(56,189,248,.22)",
        line=dict(color="#38bdf8", width=2.5), name="Current",
    ))
    fig.add_trace(go.Scatterpolar(
        r=[70]*5, theta=cats + [cats[0]],
        fill="toself", fillcolor="rgba(46,204,113,.07)",
        line=dict(color="#2ecc71", width=1.5, dash="dot"), name="Optimal",
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0,100],
                            tickfont=dict(color="#8b949e", size=9),
                            gridcolor="rgba(255,255,255,.1)"),
            angularaxis=dict(tickfont=dict(color="#c9d1d9", size=12),
                             gridcolor="rgba(255,255,255,.08)"),
        ),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=True, legend=dict(font=dict(color="#c9d1d9"), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=40, r=40, t=30, b=30), height=300, font=dict(color="#c9d1d9"),
    )
    return fig


def sensor_bar_chart(r: SensorReading) -> go.Figure:
    sensors    = ["Moisture (%)", "Temperature (Â°C)", "Humidity (%)", "Vibration ×100"]
    values     = [r.moisture, r.temperature, r.humidity, r.vibration * 100]
    opt_lo     = [40, 18, 50, 0]
    opt_hi     = [70, 26, 72, 30]

    bar_colors = []
    for v, lo, hi in zip(values, opt_lo, opt_hi):
        if lo <= v <= hi:
            bar_colors.append("#2ecc71")
        elif abs(v - (lo+hi)/2) / max((hi-lo)/2, 1) < 1.8:
            bar_colors.append("#f1c40f")
        else:
            bar_colors.append("#e74c3c")

    fig = go.Figure()
    for i, (lo, hi) in enumerate(zip(opt_lo, opt_hi)):
        fig.add_shape(type="rect", x0=i-.4, x1=i+.4, y0=lo, y1=hi,
                      fillcolor="rgba(46,204,113,.14)", line=dict(width=0))

    fig.add_trace(go.Bar(
        x=sensors, y=values,
        marker=dict(color=bar_colors, opacity=.88,
                    line=dict(width=1.5, color="rgba(255,255,255,.2)")),
        text=[f"{v:.1f}" for v in values], textposition="outside",
        textfont=dict(color="#e8f4f8", size=11),
        hovertemplate="<b>%{x}</b><br>Value: %{y:.2f}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(tickfont=dict(color="#c9d1d9", size=11),
                   gridcolor="rgba(255,255,255,.04)"),
        yaxis=dict(tickfont=dict(color="#8b949e", size=9),
                   gridcolor="rgba(255,255,255,.06)"),
        margin=dict(l=10, r=10, t=18, b=8), height=270,
        font=dict(color="#c9d1d9"), showlegend=False,
    )
    return fig


def probability_bar(probs: np.ndarray, encoder) -> go.Figure:
    labels = list(encoder.classes_)
    cols   = [STATES.get(l, {}).get("color", "#888") for l in labels]
    fig = go.Figure(go.Bar(
        x=labels, y=[round(p*100, 1) for p in probs],
        marker=dict(color=cols, opacity=.85,
                    line=dict(width=1.5, color="rgba(255,255,255,.2)")),
        text=[f"{p*100:.1f}%" for p in probs], textposition="outside",
        textfont=dict(color="#e8f4f8", size=11),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(tickfont=dict(color="#c9d1d9", size=10)),
        yaxis=dict(tickfont=dict(color="#8b949e", size=9),
                   gridcolor="rgba(255,255,255,.06)", range=[0, 110]),
        margin=dict(l=10, r=10, t=18, b=8), height=240,
        font=dict(color="#c9d1d9"), showlegend=False,
        title=dict(text="Prediction Confidence (%)", font=dict(color="#8b949e", size=13)),
    )
    return fig


def history_line_chart(history: list) -> go.Figure:
    if len(history) < 2:
        return go.Figure()
    df = pd.DataFrame(history)
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=["Moisture (%)", "Temperature (Â°C)",
                        "Humidity (%)",  "Vibration"],
        vertical_spacing=0.20, horizontal_spacing=0.10,
    )
    spec = [
        ("moisture",     1, 1, "#38bdf8"),
        ("temperature",  1, 2, "#f87171"),
        ("humidity",     2, 1, "#6ee7b7"),
        ("vibration",    2, 2, "#fcd34d"),
    ]
    for col, row, coln, color in spec:
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=df["time"], y=df[col],
                mode="lines+markers",
                line=dict(color=color, width=2),
                marker=dict(size=4, color=color),
                name=col,
            ), row=row, col=coln)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False, height=340,
        font=dict(color="#c9d1d9", size=10),
        margin=dict(l=10, r=10, t=40, b=8),
    )
    for a in fig["layout"]["annotations"]:
        a["font"] = dict(color="#58a6ff", size=11)
    for ax in fig.layout:
        if ax.startswith(("xaxis", "yaxis")):
            fig.layout[ax].update(
                gridcolor="rgba(255,255,255,.07)",
                tickfont=dict(color="#8b949e", size=8),
            )
    return fig


# ─────────────────────────────────────────────────────────────────
# SESSION STATE INITIALISATION
# ─────────────────────────────────────────────────────────────────

STATES_DEFAULTS = {
    "connected":       False,
    "esp32_url":       ESP32_IP,
    "history":         [],
    "last_label":      None,
    "last_song":       None,
    "error_msg":       "",
    "fetch_count":     0,
    "music_enabled":   True,
    "show_history":    True,
}

for k, v in STATES_DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ─────────────────────────────────────────────────────────────────
# INJECT CSS
# ─────────────────────────────────────────────────────────────────
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# LOAD ML MODEL
# ─────────────────────────────────────────────────────────────────
bundle = load_ml_model(MODEL_PATH)


# ─────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:8px 0 18px'>
        <span style='font-size:2.8rem'>🌿</span>
        <h2 style='margin:4px 0 1px;color:#58a6ff;font-size:1.5rem'>FloraSense AI</h2>
        <p style='font-size:.76rem;opacity:.5;margin:0'>Smart Plant Stress Monitor</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Connection status ──────────────────────────────────────
    st.markdown("### 📡 ESP32 Connection")
    if st.session_state.connected:
        st.markdown('<span class="conn-pill conn-ok">● CONNECTED</span>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<span class="conn-pill conn-fail">✕ DISCONNECTED</span>',
                    unsafe_allow_html=True)

    # ── IP input & connect ─────────────────────────────────────
    url_input = st.text_input(
        "ESP32 IP Address",
        value     = st.session_state.esp32_url,
        placeholder = "http://192.168.1.105/sensor",
        help      = "Paste the full URL printed on the ESP32 Serial Monitor",
    )
    # Normalise whatever the user pasted (bare IP, IP/path, or full URL)
    raw = url_input.strip().rstrip("/")
    if raw and not raw.startswith(("http://", "https://")):
        raw = "http://" + raw
    from urllib.parse import urlparse as _urlparse
    _p = _urlparse(raw)
    if raw and _p.path in ("", "/"):
        raw = raw + "/sensor"
    st.session_state.esp32_url = raw

    col_a, col_b = st.columns(2)
    if col_a.button("🔌 Connect", use_container_width=True):
        with st.spinner("Testing connection â€¦"):
            client = ESP32Client(ip=st.session_state.esp32_url)
            ok, msg = client.test_connection()
        if ok:
            st.session_state.connected = True
            st.session_state.error_msg = ""
            st.success("Connected ✓")
        else:
            st.session_state.connected = False
            st.session_state.error_msg = msg
            st.error(msg)

    if col_b.button("⛔ Disconnect", use_container_width=True):
        st.session_state.connected = False
        stop_music()
        st.session_state.last_label = None

    st.markdown("---")

    # ── Settings ───────────────────────────────────────────────
    st.markdown("### ⚙️ Settings")
    st.session_state.music_enabled = st.toggle(
        "🎵 Music Therapy", value=st.session_state.music_enabled)
    st.session_state.show_history = st.toggle(
        "📜 Sensor History", value=st.session_state.show_history)

    refresh_rate = st.slider(
        "🔄 Refresh every (s)", 1, 15, FETCH_INTERVAL, 1)

    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.history = []

    st.markdown("""
    <div style='font-size:.7rem;opacity:.35;text-align:center;margin-top:18px'>
    FloraSense AI v2.0 Â· ESP32 Edition<br>March 2026
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# MAIN CONTENT — HEADER
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center;padding:8px 0 2px'>
    <h1 style='font-size:2.5rem;margin:0;color:#e8f4f8;font-weight:800;'>
        🌿 <span style='color:#58a6ff'>Flora</span>Sense <span style='color:#38bdf8'>AI</span>
    </h1>
    <p style='color:#8b949e;font-size:.95rem;margin:4px 0 0'>
        Real-Time Plant Stress Monitoring via ESP32 & Machine Learning
    </p>
</div>
""", unsafe_allow_html=True)
st.markdown(
    "<hr style='border-color:rgba(255,255,255,.08);margin:14px 0'>",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────
# MODEL CHECK
# ─────────────────────────────────────────────────────────────────
if bundle is None:
    st.error(
        "**Model not found** at `models/plant_model.pkl`.  \n"
        "Run `python generate_dataset.py` then `python train_model.py` first.",
    )
    st.stop()

# ─────────────────────────────────────────────────────────────────
# CONNECTION GATE — show setup screen until ESP32 is connected
# ─────────────────────────────────────────────────────────────────
if not st.session_state.connected:
    st.markdown("""
    <div class="setup-card">
        <h2 style='color:#58a6ff;margin-top:0'>🔌 Connect Your ESP32</h2>
        <p style='color:#8b949e;margin-bottom:20px'>
            The dashboard requires a live connection to the ESP32 sensor node.
            No data will be simulated.
        </p>
        <ol style='color:#c9d1d9;line-height:2rem'>
            <li>Power on your ESP32 (30-pin)</li>
            <li>Ensure ESP32 and this laptop are on the <b>same Wi-Fi</b></li>
            <li>Find the IP address from the <b>Serial Monitor</b></li>
            <li>Paste it in the sidebar input field<br>
                <code style='color:#f0882e'>http://192.168.x.x/sensor</code></li>
            <li>Click <b>🔌 Connect</b></li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.error_msg:
        st.error(
            f"Connection failed:\n\n{st.session_state.error_msg}",
        )
    st.stop()


# ─────────────────────────────────────────────────────────────────
# LIVE DATA FETCH FROM ESP32
# ─────────────────────────────────────────────────────────────────
client  = ESP32Client(ip=st.session_state.esp32_url)
reading = client.fetch_with_retry(retries=3, delay=0.8)

if reading is None:
    st.error(
        "⚠️ **ESP32 not responding.**  \n"
        "Check the connection and try refreshing. "
        "If the problem persists, reconnect from the sidebar.",
    )
    st.session_state.connected = False
    st.stop()

st.session_state.fetch_count += 1

# ── Predict plant state ────────────────────────────────────────────
label, probs = predict(bundle, reading)
state        = STATES.get(label, STATES["Happy"])
score        = health_score(reading)
encoder      = bundle["encoder"]

# ── Music therapy ──────────────────────────────────────────────────
if st.session_state.music_enabled:
    if label != st.session_state.last_label:
        # Plant state changed → switch music folder
        played = play_music(label)
        st.session_state["current_song"] = played
    elif not PYGAME_AVAILABLE or not pygame.mixer.music.get_busy():
        # Track ended → play next from same folder
        played = play_music(label)
        st.session_state["current_song"] = played
else:
    stop_music()

st.session_state.last_label = label

# ── Record to history ──────────────────────────────────────────────
now = datetime.now().strftime("%H:%M:%S")
st.session_state.history.append({
    "time":        now,
    "label":       label,
    "moisture":    reading.moisture,
    "temperature": reading.temperature,
    "humidity":    reading.humidity,
    "vibration":   reading.vibration,
    "score":       score,
})
if len(st.session_state.history) > MAX_HISTORY:
    st.session_state.history = st.session_state.history[-MAX_HISTORY:]


# ─────────────────────────────────────────────────────────────────
# LIVE METRIC CARDS
# ─────────────────────────────────────────────────────────────────
st.markdown('<p class="section-title">📡 Live Sensor Readings</p>',
            unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)
card_cfg = [
    (c1, "💧",  f"{reading.moisture:.1f}%",    "Moisture",    "#38bdf8"),
    (c2, "🌡️", f"{reading.temperature:.1f}Â°C", "Temperature", "#f87171"),
    (c3, "🌫️", f"{reading.humidity:.1f}%",     "Humidity",    "#6ee7b7"),
    (c4, "📳",  f"{reading.vibration:.3f}",     "Vibration",   "#fcd34d"),
    (c5, "❤️",  f"{score:.0f}/100",             "Health",      "#a78bfa"),
]
for col, icon, val, lbl, color in card_cfg:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size:1.7rem">{icon}</div>
            <div class="metric-value" style="color:{color}">{val}</div>
            <div class="metric-label">{lbl}</div>
        </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# AI DIAGNOSIS BANNER
# ─────────────────────────────────────────────────────────────────
st.markdown('<p class="section-title">🧠 AI Plant Diagnosis</p>',
            unsafe_allow_html=True)

pulse_cls   = 'critical-pulse' if label == "Critical" else ''
confidence  = probs[list(encoder.classes_).index(label)] * 100

st.markdown(f"""
<div class="status-banner {pulse_cls}" style="
    background:{state['bg']}1a;
    border-left-color:{state['color']};
    color:#e8f4f8;
">
    <div class="status-title">{state['icon']} &nbsp; {label}</div>
    <div class="status-desc">{state['description']}</div>
    <div class="status-advice">💡 {state['advice']}</div>
    <div style="margin-top:12px;display:flex;gap:10px;flex-wrap:wrap;align-items:center">
        <span style="
            background:{state['color']}33; color:{state['color']};
            border:1px solid {state['color']}77;
            border-radius:12px; padding:3px 14px;
            font-size:.78rem; font-weight:700; letter-spacing:.06em;
        ">CONFIDENCE {confidence:.1f}%</span>
        <span style="
            background:rgba(56,189,248,.14); color:#38bdf8;
            border:1px solid rgba(56,189,248,.3);
            border-radius:12px; padding:3px 14px;
            font-size:.78rem; font-weight:600;
        ">📡 Reading #{st.session_state.fetch_count} &nbsp; Â· &nbsp; {now}</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# CHARTS — Row 1 (Gauge Â· Radar Â· Confidence)
# ─────────────────────────────────────────────────────────────────
st.markdown('<p class="section-title">📊 Visual Analytics</p>',
            unsafe_allow_html=True)

cg, cr, cc = st.columns([1, 1.15, 1])
with cg:
    st.markdown("**🔵 Health Score**")
    st.plotly_chart(gauge_chart(score, state["color"]),
                    use_container_width=True, config={"displayModeBar": False})
with cr:
    st.markdown("**🕸️ Sensor Radar**")
    st.plotly_chart(radar_chart(reading),
                    use_container_width=True, config={"displayModeBar": False})
with cc:
    st.markdown("**🎯 Prediction Confidence**")
    st.plotly_chart(probability_bar(probs, encoder),
                    use_container_width=True, config={"displayModeBar": False})


# ─────────────────────────────────────────────────────────────────
# CHARTS — Row 2 (Sensor bar)
# ─────────────────────────────────────────────────────────────────
st.markdown("**📈 Sensor Values vs Optimal Range** *(green bands = optimal zone)*")
st.plotly_chart(sensor_bar_chart(reading),
                use_container_width=True, config={"displayModeBar": False})


# ─────────────────────────────────────────────────────────────────
# CHARTS — Sensor History
# ─────────────────────────────────────────────────────────────────
if st.session_state.show_history and len(st.session_state.history) >= 2:
    st.markdown('<p class="section-title">📜 Sensor History</p>',
                unsafe_allow_html=True)
    st.plotly_chart(history_line_chart(st.session_state.history),
                    use_container_width=True, config={"displayModeBar": False})

    # ── Reading log table ──────────────────────────────────────
    st.markdown("**🕓 Recent Readings Log** *(latest 10)*")
    h_cols   = st.columns([1, 1.4, 1, 1, 1, 1, 1])
    h_labels = ["Time", "Condition", "Moisture", "Temp", "Humidity", "Vibration", "Score"]
    for col, h in zip(h_cols, h_labels):
        col.markdown(
            f"<span style='font-size:.72rem;opacity:.55;font-weight:700'>{h}</span>",
            unsafe_allow_html=True,
        )

    for entry in reversed(st.session_state.history[-10:]):
        s       = STATES.get(entry["label"], STATES["Happy"])
        r_cols  = st.columns([1, 1.4, 1, 1, 1, 1, 1])
        r_vals  = [
            entry["time"],
            f"{s['icon']} {entry['label']}",
            f"{entry['moisture']:.1f}%",
            f"{entry['temperature']:.1f}Â°C",
            f"{entry['humidity']:.1f}%",
            f"{entry['vibration']:.3f}",
            f"{entry['score']:.0f}",
        ]
        for col, v, i in zip(r_cols, r_vals, range(len(r_vals))):
            color = s["color"] if i == 1 else "#c9d1d9"
            col.markdown(
                f"<span style='font-size:.78rem;color:{color}'>{v}</span>",
                unsafe_allow_html=True,
            )


# ─────────────────────────────────────────────────────────────────
# MUSIC STATUS BAR
# ─────────────────────────────────────────────────────────────────
if st.session_state.music_enabled:
    current_song = st.session_state.get("current_song")
    folder       = state.get("music_folder", "")

    if not PYGAME_AVAILABLE:
        st.warning("⚠️ `pygame` not installed — music disabled.  "
                   "Run `pip install pygame` to enable.")
    elif current_song:
        song_name = os.path.basename(current_song)
        st.markdown(
            f'<div class="music-bar">🎵 &nbsp; Now playing: &nbsp;<b>{song_name}</b>'
            f' &nbsp;|&nbsp; Mood: &nbsp;<b style="color:{state["color"]}">'
            f'{state["icon"]} {label}</b></div>',
            unsafe_allow_html=True,
        )
    elif not get_songs(folder):
        st.info(
            f"🎵 No songs found in `{folder}/`  "
            f"— Add `.mp3` files to enable music therapy.",
        )


# ─────────────────────────────────────────────────────────────────
# REFERENCE CARD
# ─────────────────────────────────────────────────────────────────
with st.expander("📖 Plant Condition Reference"):
    ref_cols = st.columns(5)
    for i, (lbl, info) in enumerate(STATES.items()):
        with ref_cols[i]:
            st.markdown(f"""
            <div style="
                background:{info['bg']}18;
                border:1px solid {info['color']}44;
                border-radius:12px; padding:14px; text-align:center">
                <div style="font-size:1.9rem">{info['icon']}</div>
                <div style="font-weight:700;color:{info['color']};margin:6px 0 4px;font-size:.9rem">{lbl}</div>
                <div style="font-size:.75rem;opacity:.78">{info['description']}</div>
            </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    🌿 FloraSense AI &nbsp;Â·&nbsp; ESP32 Real-Time Plant Monitor &nbsp;Â·&nbsp;
    RandomForest + Streamlit + Plotly + pygame &nbsp;Â·&nbsp; 2026
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# AUTO-REFRESH — continuously pull new sensor data
# ─────────────────────────────────────────────────────────────────
time.sleep(refresh_rate)
st.rerun()

