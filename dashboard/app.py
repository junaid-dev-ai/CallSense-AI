"""
Call Center Speech Analytics – Executive Dashboard
====================================================
Panels:
  1. Upload & Process    – drag-drop audio / demo mode
  2. Transcript View     – speaker-colour-coded timeline with emotions
  3. Sentiment Analysis  – segment heatmap + trend
  4. Topic & Keywords    – topic radar, keyword cloud, entity highlights
  5. Emotion Intelligence – per-speaker emotion breakdown
  6. Business Impact     – CSAT, escalation risk, resolution, recommendations

Design: Deep obsidian + neon cyan accent, monospace + serif hybrid,
        terminal data grid aesthetic with pulse animations
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="CallSense AI · Analytics",
    page_icon="🎙",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ══════════════════════════════════════════════════════════════════════════════
#  DESIGN SYSTEM — Terminal Neon
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;700&family=JetBrains+Mono:wght@400;500;700&family=DM+Serif+Display:ital@0;1&display=swap');

:root {
  --void:      #040810;
  --deep:      #080f1e;
  --panel:     #0c1525;
  --glass:     #111d32;
  --border:    rgba(0,200,220,0.12);
  --border-hi: rgba(0,200,220,0.3);
  --cyan:      #00c8dc;
  --cyan-dim:  #006878;
  --cyan-glow: rgba(0,200,220,0.15);
  --amber:     #f59e0b;
  --green:     #10b981;
  --red:       #ef4444;
  --purple:    #a78bfa;
  --pink:      #f472b6;
  --text:      #cce8f0;
  --text-dim:  #4a6a7a;
  --text-mid:  #7a9aaa;
}

/* ── Base ── */
.stApp                  { background: var(--void); font-family: 'Space Grotesk', sans-serif; color: var(--text); }
.main .block-container  { padding: 0 2rem 4rem; max-width: 1440px; }
::-webkit-scrollbar     { width: 3px; background: var(--void); }
::-webkit-scrollbar-thumb { background: var(--cyan-dim); }
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton         { display: none; }

/* ── Header ── */
.callsense-header {
  background: linear-gradient(180deg, rgba(0,200,220,0.04) 0%, transparent 100%);
  border-bottom: 1px solid var(--border);
  padding: 2rem 0 1.6rem;
  margin-bottom: 2rem;
  position: relative;
}
.callsense-header::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0; height: 1px;
  background: linear-gradient(90deg, transparent, var(--cyan), transparent);
}
.cs-badge {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.62rem;
  color: var(--cyan);
  letter-spacing: 0.2em;
  text-transform: uppercase;
  margin-bottom: 0.5rem;
}
.cs-brand {
  font-family: 'DM Serif Display', serif;
  font-size: 2.6rem;
  color: var(--text);
  letter-spacing: -0.02em;
  line-height: 1;
}
.cs-brand span { color: var(--cyan); }
.cs-sub {
  font-size: 0.82rem;
  color: var(--text-dim);
  font-family: 'JetBrains Mono', monospace;
  margin-top: 0.4rem;
}
.live-indicator {
  display: flex; align-items: center; gap: 0.5rem;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.7rem;
  color: var(--green);
}
.live-dot {
  width: 8px; height: 8px;
  border-radius: 50%;
  background: var(--green);
  box-shadow: 0 0 8px var(--green);
  animation: blink 1.8s ease-in-out infinite;
}
@keyframes blink { 0%,100% { opacity:1; } 50% { opacity: 0.2; } }

/* ── Metric tiles ── */
.metric-row { display: grid; grid-template-columns: repeat(5, 1fr); gap: 0.8rem; margin-bottom: 2rem; }
.metric-tile {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 1.2rem 1.3rem;
  position: relative;
  overflow: hidden;
  transition: border-color 0.25s;
}
.metric-tile:hover { border-color: var(--border-hi); }
.metric-tile::after {
  content: '';
  position: absolute;
  bottom: 0; left: 0; right: 0; height: 2px;
}
.metric-tile.c::after  { background: var(--cyan); }
.metric-tile.g::after  { background: var(--green); }
.metric-tile.a::after  { background: var(--amber); }
.metric-tile.r::after  { background: var(--red); }
.metric-tile.p::after  { background: var(--purple); }
.metric-label {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.58rem;
  color: var(--text-dim);
  letter-spacing: 0.12em;
  text-transform: uppercase;
  margin-bottom: 0.5rem;
}
.metric-value {
  font-family: 'DM Serif Display', serif;
  font-size: 2.4rem;
  line-height: 1;
  margin-bottom: 0.2rem;
}
.metric-value.c { color: var(--cyan); }
.metric-value.g { color: var(--green); }
.metric-value.a { color: var(--amber); }
.metric-value.r { color: var(--red); }
.metric-value.p { color: var(--purple); }
.metric-sub { font-size: 0.72rem; color: var(--text-dim); }

/* ── Section header ── */
.sec-head {
  display: flex; align-items: center; gap: 0.9rem;
  margin: 2rem 0 1.2rem;
  padding-bottom: 0.6rem;
  border-bottom: 1px solid var(--border);
}
.sec-head h3 {
  font-family: 'DM Serif Display', serif !important;
  font-size: 1.3rem !important;
  color: var(--text) !important;
  margin: 0 !important;
}
.sec-tag {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.6rem;
  color: var(--cyan);
  letter-spacing: 0.1em;
  text-transform: uppercase;
  background: var(--cyan-glow);
  padding: 0.15rem 0.5rem;
  border-radius: 3px;
  border: 1px solid var(--border);
}

/* ── Transcript segments ── */
.transcript-container { display: flex; flex-direction: column; gap: 0.4rem; max-height: 520px; overflow-y: auto; padding-right: 0.5rem; }
.seg-row {
  display: grid;
  grid-template-columns: 5rem 1.2rem 7rem 1fr 6rem 5rem;
  gap: 0.6rem;
  align-items: start;
  padding: 0.6rem 0.8rem;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 5px;
  font-size: 0.82rem;
  transition: background 0.15s;
}
.seg-row:hover { background: var(--glass); }
.seg-time  { font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; color: var(--text-dim); padding-top: 0.1rem; }
.seg-bar   { width: 2px; border-radius: 1px; align-self: stretch; min-height: 20px; }
.seg-spk   { font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; font-weight: 500; }
.seg-text  { color: var(--text); line-height: 1.5; }
.seg-sent  { font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; text-align: right; padding-top: 0.1rem; }
.seg-emo   { font-size: 0.72rem; text-align: right; padding-top: 0.05rem; }

/* Speaker colours */
.spk-0 { color: #00c8dc; }
.spk-1 { color: #f59e0b; }
.spk-2 { color: #a78bfa; }
.spk-3 { color: #f472b6; }
.bar-0 { background: #00c8dc; }
.bar-1 { background: #f59e0b; }
.bar-2 { background: #a78bfa; }
.bar-3 { background: #f472b6; }

/* ── Keyword tags ── */
.kw-cloud { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.8rem 0; }
.kw-tag {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  padding: 0.25rem 0.6rem;
  border-radius: 4px;
  background: var(--panel);
  border: 1px solid var(--border);
  color: var(--text-mid);
  transition: border-color 0.2s;
}
.kw-tag:hover { border-color: var(--border-hi); color: var(--text); }
.kw-tag.entity { border-color: rgba(167,139,250,0.3); color: var(--purple); }
.kw-tag.high   { border-color: rgba(0,200,220,0.35); color: var(--cyan); }

/* ── Summary card ── */
.summary-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-left: 3px solid var(--cyan);
  border-radius: 0 8px 8px 0;
  padding: 1.4rem 1.6rem;
  font-family: 'DM Serif Display', serif;
  font-size: 1.05rem;
  font-style: italic;
  line-height: 1.8;
  color: var(--text);
  margin: 1rem 0;
}
.summary-label {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.6rem;
  color: var(--cyan);
  letter-spacing: 0.15em;
  text-transform: uppercase;
  margin-bottom: 0.7rem;
}

/* ── Risk / Score bars ── */
.score-bar-wrap { background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 1.2rem 1.4rem; margin: 0.5rem 0; }
.score-bar-label { font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; color: var(--text-dim); letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 0.6rem; display: flex; justify-content: space-between; }
.score-bar-track { height: 8px; background: var(--glass); border-radius: 4px; overflow: hidden; }
.score-bar-fill  { height: 100%; border-radius: 4px; transition: width 0.5s ease; }

/* ── Recommendation cards ── */
.rec-item {
  display: grid;
  grid-template-columns: 2rem 1fr auto;
  gap: 0.8rem;
  align-items: start;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 0.9rem 1.1rem;
  margin-bottom: 0.5rem;
}
.rec-n { font-family: 'JetBrains Mono', monospace; font-size: 1rem; color: var(--cyan); }
.rec-t { font-size: 0.88rem; font-weight: 500; color: var(--text); }
.rec-s { font-size: 0.75rem; color: var(--text-dim); margin-top: 0.15rem; }
.rec-badge { font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; padding: 0.2rem 0.5rem; border-radius: 3px; }
.rec-badge.high   { background: rgba(239,68,68,0.15); color: var(--red); }
.rec-badge.medium { background: rgba(245,158,11,0.15); color: var(--amber); }
.rec-badge.low    { background: rgba(16,185,129,0.15); color: var(--green); }

/* ── Upload zone ── */
.upload-zone {
  border: 2px dashed var(--border-hi);
  border-radius: 10px;
  padding: 3rem 2rem;
  text-align: center;
  background: rgba(0,200,220,0.02);
  margin: 1rem 0;
}
.upload-zone .icon { font-size: 2.5rem; margin-bottom: 0.8rem; }
.upload-zone .title {
  font-family: 'DM Serif Display', serif;
  font-size: 1.3rem;
  color: var(--text);
  margin-bottom: 0.4rem;
}
.upload-zone .hint {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  color: var(--text-dim);
  letter-spacing: 0.05em;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
  background: transparent;
  border-bottom: 1px solid var(--border);
  gap: 0;
}
.stTabs [data-baseweb="tab"] {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.66rem !important;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--text-dim) !important;
  background: transparent !important;
  border: none !important;
  padding: 0.6rem 1.3rem !important;
}
.stTabs [aria-selected="true"] {
  color: var(--cyan) !important;
  background: rgba(0,200,220,0.06) !important;
  border-bottom: 2px solid var(--cyan) !important;
}

/* Plotly tweaks */
.js-plotly-plot { border-radius: 6px; }

/* ── Emotion bar ── */
.emo-row { display: flex; align-items: center; gap: 0.6rem; margin: 0.4rem 0; }
.emo-label { font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; width: 5rem; color: var(--text-mid); }
.emo-track { flex: 1; height: 6px; background: var(--glass); border-radius: 3px; }
.emo-fill  { height: 6px; border-radius: 3px; }
.emo-pct   { font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; color: var(--text-dim); width: 3rem; text-align: right; }

/* ── Waveform viz ── */
.waveform-container { position: relative; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 1rem; margin: 1rem 0; }
.waveform-label { font-family: 'JetBrains Mono', monospace; font-size: 0.6rem; color: var(--cyan); letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 0.5rem; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════
PL = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(8,15,30,0.6)",
    font=dict(family="Space Grotesk", color="#4a6a7a", size=11),
    margin=dict(t=20, b=20, l=20, r=20),
    xaxis=dict(gridcolor="rgba(0,200,220,0.05)", linecolor="rgba(0,200,220,0.1)"),
    yaxis=dict(gridcolor="rgba(0,200,220,0.05)", linecolor="rgba(0,200,220,0.1)"),
)

SENT_COLORS = {
    "very_positive": "#10b981",
    "positive":      "#34d399",
    "neutral":       "#4a6a7a",
    "negative":      "#f59e0b",
    "very_negative": "#ef4444",
}

EMOTION_COLORS = {
    "anger":    "#ef4444",
    "disgust":  "#f97316",
    "fear":     "#a78bfa",
    "joy":      "#10b981",
    "neutral":  "#4a6a7a",
    "sadness":  "#3b82f6",
    "surprise": "#f59e0b",
}

EMOTION_EMOJI = {
    "anger": "😠", "disgust": "😒", "fear": "😨",
    "joy": "😊", "neutral": "😐", "sadness": "😢", "surprise": "😲",
}

SPEAKER_COLORS = ["#00c8dc", "#f59e0b", "#a78bfa", "#f472b6"]
SPEAKER_BAR_CLASSES = ["bar-0", "bar-1", "bar-2", "bar-3"]
SPEAKER_CLASSES = ["spk-0", "spk-1", "spk-2", "spk-3"]


# ══════════════════════════════════════════════════════════════════════════════
#  PLATFORM LOADER
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def get_platform():
    from src.orchestrator import AnalyticsPlatform
    return AnalyticsPlatform(force_mock=True)  # demo mode


def run_demo_analysis():
    """Run analysis on the built-in demo call."""
    platform = get_platform()
    return platform.process_audio("demo_call.wav")


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def speaker_idx(label: str) -> int:
    try:
        return int(label.split("_")[-1]) % 4
    except Exception:
        return 0


def render_sentiment_badge(label: str) -> str:
    color = SENT_COLORS.get(label, "#4a6a7a")
    return f'<span style="color:{color};font-family:JetBrains Mono,monospace;font-size:0.65rem;">{label.replace("_"," ")}</span>'


def make_waveform_plot(n_segments: int, durations: list[float]) -> go.Figure:
    """Synthetic waveform visualization from segment structure."""
    np.random.seed(42)
    x, y, colors = [], [], []
    for i, dur in enumerate(durations):
        n_pts = max(int(dur * 20), 5)
        base_amp = 0.3 + np.random.rand() * 0.5
        t_vals = np.linspace(sum(durations[:i]), sum(durations[:i+1]), n_pts)
        amps   = base_amp * (0.5 + 0.5 * np.sin(np.linspace(0, np.pi * 3, n_pts)))
        amps  += np.random.randn(n_pts) * 0.1
        x.extend(t_vals.tolist())
        y.extend(amps.tolist())
        colors.extend([SPEAKER_COLORS[i % 4]] * n_pts)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=x, y=y, marker_color=colors,
        width=[0.04] * len(x),
        name="Amplitude",
    ))
    fig.add_trace(go.Bar(
        x=x, y=[-v for v in y], marker_color=colors,
        width=[0.04] * len(x), name="",
        showlegend=False,
    ))
    fig.update_layout(
        **PL, height=100, barmode="overlay",
        xaxis_title="", yaxis_title="",
        showlegend=False,
        xaxis=dict(showgrid=False, showticklabels=False),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=True,
                   zerolinecolor="rgba(0,200,220,0.2)"),
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # Header
    st.markdown("""
<div class="callsense-header">
  <div style="display:grid;grid-template-columns:1fr auto;align-items:end;">
    <div>
      <div class="cs-badge">🎙 AI Speech Analytics Platform</div>
      <div class="cs-brand">CallSense<span>AI</span></div>
      <div class="cs-sub">> transcription · diarization · emotion · nlp · business_intel</div>
    </div>
    <div class="live-indicator">
      <div class="live-dot"></div> SYSTEM ONLINE
    </div>
  </div>
</div>""", unsafe_allow_html=True)

    # Load demo result
    if "result" not in st.session_state:
        with st.spinner("🎙 Running demo analysis…"):
            st.session_state.result = run_demo_analysis()

    result = st.session_state.result
    segs   = result.transcription.segments
    ana    = result.analysis

    # ── Top metrics ──────────────────────────────────────────────────────────
    dur     = result.transcription.duration_seconds
    n_spk   = len({s.speaker for s in segs if s.speaker})
    csat    = ana.customer_satisfaction_score
    esc     = ana.escalation_risk
    resolved = "✓ YES" if ana.resolution_detected else "✗ NO"

    st.markdown(f"""
<div class="metric-row">
  <div class="metric-tile c">
    <div class="metric-label">Call Duration</div>
    <div class="metric-value c">{fmt_time(dur)}</div>
    <div class="metric-sub">{result.transcription.word_count} words transcribed</div>
  </div>
  <div class="metric-tile g">
    <div class="metric-label">CSAT Score</div>
    <div class="metric-value g">{csat:.1f}</div>
    <div class="metric-sub">out of 10 · NLP-derived</div>
  </div>
  <div class="metric-tile a">
    <div class="metric-label">Speakers</div>
    <div class="metric-value a">{n_spk}</div>
    <div class="metric-sub">Diarized {len(segs)} segments</div>
  </div>
  <div class="metric-tile {'r' if esc > 0.4 else 'a' if esc > 0.2 else 'g'}">
    <div class="metric-label">Escalation Risk</div>
    <div class="metric-value {'r' if esc > 0.4 else 'a' if esc > 0.2 else 'g'}">{esc:.0%}</div>
    <div class="metric-sub">{'⚠ High risk' if esc > 0.4 else 'Moderate' if esc > 0.2 else 'Low risk'}</div>
  </div>
  <div class="metric-tile p">
    <div class="metric-label">Resolution</div>
    <div class="metric-value p" style="font-size:1.6rem;padding-top:0.3rem;">{resolved}</div>
    <div class="metric-sub">Issue resolution detected</div>
  </div>
</div>""", unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tabs = st.tabs(["🎙 Transcript", "📊 Sentiment", "🧠 Topics & Keywords",
                    "😐 Emotions", "💼 Business Impact", "⬆ Upload Audio"])

    # ══════════════════════════════════════════════════════════════════════════
    #  TAB 1 — TRANSCRIPT
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[0]:
        st.markdown('<div class="sec-head"><h3>Call Transcript</h3><span class="sec-tag">speaker-diarized · emotion-annotated</span></div>', unsafe_allow_html=True)

        # Waveform
        durations = [s.end - s.start for s in segs]
        waveform_fig = make_waveform_plot(len(segs), durations)
        st.markdown('<div class="waveform-container"><div class="waveform-label">▶ Audio Waveform (simulated from segment structure)</div>', unsafe_allow_html=True)
        st.plotly_chart(waveform_fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Legend
        speakers = sorted({s.speaker for s in segs if s.speaker})
        legend_html = '<div style="display:flex;gap:1.5rem;margin-bottom:1rem;flex-wrap:wrap;">'
        for i, spk in enumerate(speakers):
            c = SPEAKER_COLORS[i % 4]
            label = "Agent (SPEAKER_00)" if i == 0 else f"Customer (SPEAKER_0{i})"
            legend_html += f'<div style="display:flex;align-items:center;gap:0.4rem;font-family:JetBrains Mono,monospace;font-size:0.68rem;color:{c}"><div style="width:10px;height:10px;border-radius:50%;background:{c}"></div>{label}</div>'
        legend_html += '</div>'
        st.markdown(legend_html, unsafe_allow_html=True)

        # Segment rows
        rows_html = '<div class="transcript-container">'
        for seg in segs:
            spk_i   = speaker_idx(seg.speaker or "0")
            spk_cls = SPEAKER_CLASSES[spk_i]
            bar_cls = SPEAKER_BAR_CLASSES[spk_i]
            emo     = seg.emotion or "neutral"
            emo_ij  = EMOTION_EMOJI.get(emo, "😐")
            emo_col = EMOTION_COLORS.get(emo, "#4a6a7a")

            # Find segment sentiment
            seg_sent_data = next(
                (s for s in ana.segment_sentiments if s["segment_id"] == seg.id), {}
            )
            sent_label = seg_sent_data.get("label", "neutral")
            sent_val   = seg_sent_data.get("compound", 0)
            sent_col   = SENT_COLORS.get(sent_label, "#4a6a7a")

            rows_html += f"""
<div class="seg-row">
  <div class="seg-time">{fmt_time(seg.start)} → {fmt_time(seg.end)}</div>
  <div class="seg-bar {bar_cls}"></div>
  <div class="seg-spk {spk_cls}">{seg.speaker or 'UNK'}</div>
  <div class="seg-text">{seg.text}</div>
  <div class="seg-sent" style="color:{sent_col};">{sent_val:+.2f}<br><span style="font-size:0.58rem;">{sent_label.replace('_',' ')}</span></div>
  <div class="seg-emo">{emo_ij}<br><span style="font-size:0.6rem;font-family:JetBrains Mono,monospace;color:{emo_col};">{emo}</span></div>
</div>"""
        rows_html += '</div>'
        st.markdown(rows_html, unsafe_allow_html=True)

        # Summary
        st.markdown('<div class="sec-head" style="margin-top:1.5rem;"><h3>Call Summary</h3><span class="sec-tag">extractive NLP</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="summary-card"><div class="summary-label">◈ AI-GENERATED SUMMARY</div>{ana.summary}</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════════
    #  TAB 2 — SENTIMENT
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[1]:
        st.markdown('<div class="sec-head"><h3>Sentiment Analysis</h3><span class="sec-tag">VADER + TextBlob ensemble</span></div>', unsafe_allow_html=True)

        ov = ana.overall_sentiment
        s1, s2, s3 = st.columns(3)

        with s1:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=ov.compound,
                title=dict(text="Compound Score", font=dict(color="#4a6a7a", size=11,
                                                              family="JetBrains Mono")),
                gauge=dict(
                    axis=dict(range=[-1, 1], tickcolor="#4a6a7a"),
                    bar=dict(color=SENT_COLORS.get(ov.label, "#4a6a7a"), thickness=0.25),
                    bgcolor="rgba(12,21,37,0.8)",
                    bordercolor="rgba(0,200,220,0.2)",
                    steps=[
                        dict(range=[-1, -0.15], color="rgba(239,68,68,0.15)"),
                        dict(range=[-0.15, 0.15], color="rgba(74,106,122,0.15)"),
                        dict(range=[0.15, 1], color="rgba(16,185,129,0.15)"),
                    ],
                    threshold=dict(value=ov.compound, line=dict(color="white", width=2)),
                ),
                number=dict(font=dict(color=SENT_COLORS.get(ov.label, "#4a6a7a"),
                                       family="DM Serif Display", size=36)),
            ))
            fig.update_layout(**PL, height=220)
            st.plotly_chart(fig, use_container_width=True)

        with s2:
            # Sentiment proportions
            fig = go.Figure(go.Bar(
                x=["Positive", "Neutral", "Negative"],
                y=[ov.positive, ov.neutral, ov.negative],
                marker_color=["#10b981", "#4a6a7a", "#ef4444"],
                text=[f"{v:.1%}" for v in [ov.positive, ov.neutral, ov.negative]],
                textposition="outside",
                textfont=dict(family="JetBrains Mono", size=10),
            ))
            fig.update_layout(**PL, height=220, yaxis_title="Score",
                              title=dict(text="Sentiment Breakdown", font=dict(color="#cce8f0", size=12)))
            st.plotly_chart(fig, use_container_width=True)

        with s3:
            subjectivity = ov.subjectivity
            confidence   = ov.confidence
            st.markdown(f"""
<div style="padding:1rem 0;">
  <div class="score-bar-wrap">
    <div class="score-bar-label">
      <span>Overall Sentiment</span>
      <span style="color:{SENT_COLORS.get(ov.label,'#4a6a7a')}">{ov.label.replace('_',' ').title()}</span>
    </div>
    <div class="score-bar-track">
      <div class="score-bar-fill" style="width:{max(0,min(100,(ov.compound+1)/2*100)):.0f}%;background:{SENT_COLORS.get(ov.label,'#4a6a7a')};"></div>
    </div>
  </div>
  <div class="score-bar-wrap">
    <div class="score-bar-label"><span>Subjectivity</span><span>{subjectivity:.1%}</span></div>
    <div class="score-bar-track"><div class="score-bar-fill" style="width:{subjectivity*100:.0f}%;background:#a78bfa;"></div></div>
  </div>
  <div class="score-bar-wrap">
    <div class="score-bar-label"><span>Confidence</span><span>{confidence:.1%}</span></div>
    <div class="score-bar-track"><div class="score-bar-fill" style="width:{confidence*100:.0f}%;background:#00c8dc;"></div></div>
  </div>
</div>""", unsafe_allow_html=True)

        # Segment sentiment timeline
        st.markdown('<div class="sec-head"><h3>Sentiment Timeline</h3><span class="sec-tag">per-segment</span></div>', unsafe_allow_html=True)
        seg_df = pd.DataFrame(ana.segment_sentiments)
        if not seg_df.empty:
            fig = go.Figure()
            for label, color in SENT_COLORS.items():
                mask = seg_df["label"] == label
                if mask.any():
                    sub = seg_df[mask]
                    fig.add_trace(go.Scatter(
                        x=(sub["start"] + sub["end"]) / 2,
                        y=sub["compound"],
                        mode="markers",
                        name=label.replace("_", " ").title(),
                        marker=dict(color=color, size=9),
                        text=sub["text"].str[:60],
                        hovertemplate="<b>%{text}</b><br>Score: %{y:.3f}<extra></extra>",
                    ))
            fig.add_hline(y=0, line_dash="dot", line_color="rgba(0,200,220,0.2)")
            fig.update_layout(**PL, height=280, xaxis_title="Time (seconds)",
                              yaxis_title="Sentiment Score")
            st.plotly_chart(fig, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    #  TAB 3 — TOPICS & KEYWORDS
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[2]:
        t1, t2 = st.columns([1, 1])

        with t1:
            st.markdown('<div class="sec-head"><h3>Detected Topics</h3><span class="sec-tag">rule-based NLU</span></div>', unsafe_allow_html=True)
            if ana.topic_scores:
                ts = ana.topic_scores
                sorted_topics = sorted(ts.items(), key=lambda x: -x[1])

                # Radar chart
                cats   = [t[0] for t in sorted_topics[:6]]
                vals   = [t[1] for t in sorted_topics[:6]]
                cats  += [cats[0]]  # close loop
                vals  += [vals[0]]

                fig = go.Figure(go.Scatterpolar(
                    r=vals, theta=cats,
                    fill="toself",
                    fillcolor="rgba(0,200,220,0.08)",
                    line=dict(color="#00c8dc", width=2),
                    marker=dict(color="#00c8dc", size=5),
                ))
                fig.update_layout(
                    **PL, height=320,
                    polar=dict(
                        bgcolor="rgba(8,15,30,0.6)",
                        radialaxis=dict(showticklabels=False, gridcolor="rgba(0,200,220,0.1)"),
                        angularaxis=dict(
                            gridcolor="rgba(0,200,220,0.08)",
                            tickfont=dict(size=9, color="#4a6a7a"),
                        ),
                    ),
                )
                st.plotly_chart(fig, use_container_width=True)

                # Topic bars
                for topic, score in sorted_topics[:6]:
                    col = "#00c8dc" if score > 0.1 else "#4a6a7a"
                    st.markdown(f"""
<div class="score-bar-wrap" style="margin:0.3rem 0;padding:0.7rem 1rem;">
  <div class="score-bar-label"><span style="color:{col}">{topic}</span><span>{score:.1%}</span></div>
  <div class="score-bar-track"><div class="score-bar-fill" style="width:{score*1000:.0f}%;background:{col};max-width:100%;"></div></div>
</div>""", unsafe_allow_html=True)

        with t2:
            st.markdown('<div class="sec-head"><h3>Keywords & Entities</h3><span class="sec-tag">TF-IDF extraction</span></div>', unsafe_allow_html=True)

            if ana.keywords:
                kw_html = '<div class="kw-cloud">'
                for kw in ana.keywords[:25]:
                    cls = "kw-tag entity" if kw.is_entity else ("kw-tag high" if kw.score > 0.5 else "kw-tag")
                    size = min(max(0.68 + kw.score * 0.3, 0.68), 0.95)
                    kw_html += f'<span class="{cls}" style="font-size:{size}rem">{kw.word} <span style="opacity:0.5">×{kw.frequency}</span></span>'
                kw_html += '</div>'
                st.markdown(kw_html, unsafe_allow_html=True)

            # Entities
            st.markdown('<div class="sec-head" style="margin-top:1.5rem;"><h3>Named Entities</h3><span class="sec-tag">NER</span></div>', unsafe_allow_html=True)
            entities = [k for k in ana.keywords if k.is_entity]
            if entities:
                ent_html = '<div style="display:flex;flex-wrap:wrap;gap:0.4rem;">'
                for ent in entities[:15]:
                    color = "#a78bfa" if ent.entity_type == "PROPER_NOUN" else "#f59e0b"
                    ent_html += f'<span style="font-family:JetBrains Mono,monospace;font-size:0.68rem;padding:0.2rem 0.5rem;border-radius:3px;background:rgba(167,139,250,0.1);border:1px solid rgba(167,139,250,0.2);color:{color}">{ent.word} <span style="opacity:0.5">[{ent.entity_type}]</span></span>'
                ent_html += '</div>'
                st.markdown(ent_html, unsafe_allow_html=True)
            else:
                st.markdown('<p style="color:#4a6a7a;font-family:JetBrains Mono,monospace;font-size:0.72rem;">No named entities detected.</p>', unsafe_allow_html=True)

            # Keyword frequency bar
            top_kw = ana.keywords[:10]
            if top_kw:
                st.markdown('<div class="sec-head" style="margin-top:1.5rem;"><h3>Top Keywords</h3><span class="sec-tag">frequency</span></div>', unsafe_allow_html=True)
                fig = go.Figure(go.Bar(
                    x=[k.frequency for k in top_kw],
                    y=[k.word for k in top_kw],
                    orientation="h",
                    marker_color=["#00c8dc" if k.is_entity else "#1e3a4a" for k in top_kw],
                    text=[k.frequency for k in top_kw],
                    textposition="outside",
                    textfont=dict(family="JetBrains Mono", size=10, color="#4a6a7a"),
                ))
                fig.update_layout(**PL, height=280, xaxis_title="Frequency",
                                  margin=dict(l=100, t=10, b=20, r=40))
                st.plotly_chart(fig, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    #  TAB 4 — EMOTIONS
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[3]:
        st.markdown('<div class="sec-head"><h3>Emotion Intelligence</h3><span class="sec-tag">lexicon-based per-segment</span></div>', unsafe_allow_html=True)

        seg_df = pd.DataFrame(ana.segment_sentiments)

        e1, e2 = st.columns(2)

        with e1:
            # Emotion distribution donut
            emo_counts = seg_df["emotion"].value_counts() if "emotion" in seg_df.columns else pd.Series()
            if not emo_counts.empty:
                fig = go.Figure(go.Pie(
                    labels=[f"{EMOTION_EMOJI.get(e,'😐')} {e.title()}" for e in emo_counts.index],
                    values=emo_counts.values,
                    marker_colors=[EMOTION_COLORS.get(e, "#4a6a7a") for e in emo_counts.index],
                    hole=0.58,
                    textinfo="percent",
                    textfont=dict(size=10, family="JetBrains Mono"),
                ))
                dominant = emo_counts.index[0]
                fig.add_annotation(
                    text=f"{EMOTION_EMOJI.get(dominant, '😐')}<br>{dominant}",
                    x=0.5, y=0.5, showarrow=False,
                    font=dict(size=14, color="#cce8f0"),
                )
                fig.update_layout(**PL, height=300, showlegend=True,
                                  legend=dict(font=dict(size=10)))
                st.plotly_chart(fig, use_container_width=True)

        with e2:
            # Per-speaker emotion breakdown
            if "speaker" in seg_df.columns and "emotion" in seg_df.columns:
                st.markdown('<div style="margin-top:0.5rem;">', unsafe_allow_html=True)
                for spk in sorted(seg_df["speaker"].dropna().unique()):
                    spk_segs  = seg_df[seg_df["speaker"] == spk]
                    spk_i     = speaker_idx(spk)
                    spk_color = SPEAKER_COLORS[spk_i]
                    role      = "Agent" if spk_i == 0 else "Customer"

                    emo_dist = spk_segs["emotion"].value_counts(normalize=True)
                    st.markdown(f'<div style="font-family:JetBrains Mono,monospace;font-size:0.7rem;color:{spk_color};margin:1rem 0 0.4rem;">{spk} ({role})</div>', unsafe_allow_html=True)

                    for emo, pct in emo_dist.head(4).items():
                        col = EMOTION_COLORS.get(emo, "#4a6a7a")
                        st.markdown(f"""
<div class="emo-row">
  <div class="emo-label">{EMOTION_EMOJI.get(emo, '😐')} {emo}</div>
  <div class="emo-track"><div class="emo-fill" style="width:{pct*100:.0f}%;background:{col};"></div></div>
  <div class="emo-pct">{pct:.0%}</div>
</div>""", unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

        # Emotion timeline
        st.markdown('<div class="sec-head"><h3>Emotion Timeline</h3><span class="sec-tag">per segment</span></div>', unsafe_allow_html=True)
        if "emotion" in seg_df.columns and not seg_df.empty:
            seg_df["time_mid"] = (seg_df["start"] + seg_df["end"]) / 2
            fig = go.Figure()
            for emo, color in EMOTION_COLORS.items():
                mask = seg_df["emotion"] == emo
                if mask.any():
                    sub = seg_df[mask]
                    fig.add_trace(go.Scatter(
                        x=sub["time_mid"], y=[emo] * len(sub),
                        mode="markers",
                        name=f"{EMOTION_EMOJI.get(emo,'😐')} {emo.title()}",
                        marker=dict(color=color, size=12, symbol="square"),
                        text=sub["text"].str[:50],
                        hovertemplate="<b>%{text}</b><extra></extra>",
                    ))
            fig.update_layout(**PL, height=250, xaxis_title="Time (seconds)",
                              yaxis=dict(gridcolor="rgba(0,200,220,0.05)"))
            st.plotly_chart(fig, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    #  TAB 5 — BUSINESS IMPACT
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[4]:
        st.markdown('<div class="sec-head"><h3>Business Intelligence</h3><span class="sec-tag">call-center KPIs</span></div>', unsafe_allow_html=True)

        b1, b2, b3 = st.columns(3)

        with b1:
            st.markdown(f"""
<div class="score-bar-wrap">
  <div class="score-bar-label"><span>CSAT Score</span><span style="color:#10b981">{ana.customer_satisfaction_score:.1f}/10</span></div>
  <div class="score-bar-track"><div class="score-bar-fill" style="width:{ana.customer_satisfaction_score*10:.0f}%;background:#10b981;"></div></div>
</div>
<div class="score-bar-wrap">
  <div class="score-bar-label"><span>Agent Performance</span><span style="color:#00c8dc">{ana.agent_performance_score:.1f}/10</span></div>
  <div class="score-bar-track"><div class="score-bar-fill" style="width:{ana.agent_performance_score*10:.0f}%;background:#00c8dc;"></div></div>
</div>
<div class="score-bar-wrap">
  <div class="score-bar-label"><span>Escalation Risk</span><span style="color:{'#ef4444' if ana.escalation_risk > 0.4 else '#f59e0b' if ana.escalation_risk > 0.2 else '#10b981'}">{ana.escalation_risk:.0%}</span></div>
  <div class="score-bar-track"><div class="score-bar-fill" style="width:{ana.escalation_risk*100:.0f}%;background:{'#ef4444' if ana.escalation_risk > 0.4 else '#f59e0b' if ana.escalation_risk > 0.2 else '#10b981'};"></div></div>
</div>""", unsafe_allow_html=True)

        with b2:
            resolution_color = "#10b981" if ana.resolution_detected else "#ef4444"
            res_text = "Issue successfully resolved during this call" if ana.resolution_detected else "Issue may require follow-up action"
            st.markdown(f"""
<div style="background:var(--panel);border:1px solid var(--border);border-radius:6px;padding:1.4rem;text-align:center;margin-bottom:0.8rem;">
  <div style="font-size:2.5rem;margin-bottom:0.4rem;">{'✅' if ana.resolution_detected else '⚠️'}</div>
  <div style="font-family:DM Serif Display,serif;font-size:1.2rem;color:{resolution_color}">{'Resolved' if ana.resolution_detected else 'Unresolved'}</div>
  <div style="font-size:0.75rem;color:var(--text-dim);margin-top:0.3rem;">{res_text}</div>
</div>""", unsafe_allow_html=True)

            # Speaker talk time
            st.markdown('<div style="font-family:JetBrains Mono,monospace;font-size:0.62rem;color:var(--text-dim);letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.5rem;">Talk Time Distribution</div>', unsafe_allow_html=True)
            for spk, stats in ana.speaker_stats.items():
                spk_i = speaker_idx(spk)
                col   = SPEAKER_COLORS[spk_i]
                pct   = stats.get("talk_pct", 0)
                st.markdown(f"""
<div class="emo-row">
  <div class="emo-label" style="color:{col}">{spk}</div>
  <div class="emo-track"><div class="emo-fill" style="width:{pct:.0f}%;background:{col};"></div></div>
  <div class="emo-pct">{pct:.0f}%</div>
</div>""", unsafe_allow_html=True)

        with b3:
            # Recommendations
            st.markdown('<div style="font-family:JetBrains Mono,monospace;font-size:0.62rem;color:var(--cyan);letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.7rem;">Action Recommendations</div>', unsafe_allow_html=True)
            recommendations = [
                ("Send resolution confirmation email", "Automated follow-up to customer", "low"),
                ("Review call for agent training", "High CSAT — positive example", "medium"),
                ("Update CRM with issue details", "Billing dispute flagged", "high"),
                ("Monitor account for churn signals", "Escalation risk assessment", "medium"),
            ]
            if not ana.resolution_detected:
                recommendations.insert(0, ("Escalate to senior agent", "Issue unresolved — immediate action", "high"))

            for i, (title, sub, prio) in enumerate(recommendations[:4], 1):
                st.markdown(f"""
<div class="rec-item">
  <div class="rec-n">{i:02d}</div>
  <div>
    <div class="rec-t">{title}</div>
    <div class="rec-s">{sub}</div>
  </div>
  <div><span class="rec-badge {prio}">{prio.upper()}</span></div>
</div>""", unsafe_allow_html=True)

        # Speaker deep dive
        st.markdown('<div class="sec-head"><h3>Per-Speaker Analytics</h3><span class="sec-tag">NLP-derived signals</span></div>', unsafe_allow_html=True)
        cols = st.columns(len(ana.speaker_stats) or 1)
        for i, (spk, stats) in enumerate(ana.speaker_stats.items()):
            col = SPEAKER_COLORS[speaker_idx(spk)]
            role = "Agent" if speaker_idx(spk) == 0 else "Customer"
            with cols[i % len(cols)]:
                st.markdown(f"""
<div style="background:var(--panel);border:1px solid var(--border);border-top:2px solid {col};border-radius:0 0 6px 6px;padding:1.2rem 1.3rem;">
  <div style="font-family:JetBrains Mono,monospace;font-size:0.62rem;color:{col};letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.5rem;">{spk} · {role}</div>
  <div style="font-family:DM Serif Display,serif;font-size:1.8rem;color:var(--text);margin-bottom:0.4rem;">{stats.get('word_count',0):,}</div>
  <div style="font-size:0.75rem;color:var(--text-dim);">words spoken</div>
  <hr style="border:none;border-top:1px solid var(--border);margin:0.8rem 0;">
  <div style="font-size:0.78rem;color:var(--text-dim);">
    <div style="display:flex;justify-content:space-between;margin-bottom:0.25rem;">
      <span>Talk time</span><span style="color:var(--text)">{stats.get('total_duration',0):.0f}s ({stats.get('talk_pct',0):.0f}%)</span>
    </div>
    <div style="display:flex;justify-content:space-between;margin-bottom:0.25rem;">
      <span>Segments</span><span style="color:var(--text)">{stats.get('segment_count',0)}</span>
    </div>
    <div style="display:flex;justify-content:space-between;">
      <span>Avg sentiment</span><span style="color:{SENT_COLORS.get('positive','#10b981') if stats.get('avg_sentiment',0)>0 else SENT_COLORS.get('negative','#ef4444')}">{stats.get('avg_sentiment',0):+.3f}</span>
    </div>
  </div>
</div>""", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════════
    #  TAB 6 — UPLOAD
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[5]:
        st.markdown('<div class="sec-head"><h3>Process New Call</h3><span class="sec-tag">upload audio or paste transcript</span></div>', unsafe_allow_html=True)

        mode = st.radio("Input mode", ["Upload Audio File", "Paste Transcript Text"], horizontal=True)

        if mode == "Upload Audio File":
            st.markdown("""
<div class="upload-zone">
  <div class="icon">🎙</div>
  <div class="title">Drop audio file here</div>
  <div class="hint">WAV · MP3 · MP4 · M4A · OGG · FLAC · WEBM · max 200MB</div>
</div>""", unsafe_allow_html=True)
            uploaded = st.file_uploader("", type=["wav","mp3","mp4","m4a","ogg","flac","webm"],
                                         label_visibility="collapsed")
            col1, col2, col3 = st.columns(3)
            with col1:
                language = st.selectbox("Language", ["auto-detect", "en", "es", "fr", "de", "ar", "zh"])
            with col2:
                n_speakers = st.number_input("Number of speakers", 1, 8, 2)
            with col3:
                model_size = st.selectbox("Whisper model", ["tiny", "base", "small", "medium"])

            if uploaded and st.button("🚀 Analyse Call", type="primary"):
                with st.spinner("Processing audio…"):
                    import tempfile, shutil
                    with tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix, delete=False) as tmp:
                        shutil.copyfileobj(uploaded, tmp)
                        tmp_path = tmp.name
                    platform = get_platform()
                    new_result = platform.process_audio(
                        audio_path=tmp_path,
                        language=None if language == "auto-detect" else language,
                        num_speakers=n_speakers,
                    )
                    st.session_state.result = new_result
                st.success("✓ Analysis complete — switch to other tabs to explore")
                st.rerun()

        else:
            transcript_text = st.text_area(
                "Paste call transcript",
                height=200,
                placeholder="Agent: Thank you for calling...\nCustomer: I have an issue with my bill...",
                label_visibility="collapsed",
            )
            if transcript_text and st.button("🧠 Analyse Transcript", type="primary"):
                with st.spinner("Running NLP pipeline…"):
                    platform = get_platform()
                    from src.transcription.engine import Segment, TranscriptionResult
                    from datetime import datetime

                    lines   = [l.strip() for l in transcript_text.split("\n") if l.strip()]
                    segs    = []
                    t       = 0.0
                    for i, line in enumerate(lines):
                        dur = len(line.split()) * 0.4  # ~150 wpm
                        speaker = "SPEAKER_00" if i % 2 == 0 else "SPEAKER_01"
                        seg = Segment(id=i, start=round(t,2), end=round(t+dur,2),
                                      text=line, speaker=speaker)
                        emotion = platform.emotion_engine.detect(line)
                        seg.emotion = emotion.primary_emotion
                        segs.append(seg)
                        t += dur + 0.5

                    tr = TranscriptionResult(
                        audio_path="text_input",
                        language="en", language_probability=1.0,
                        full_text=transcript_text,
                        segments=segs,
                        duration_seconds=round(t, 1),
                        transcription_time_seconds=0.01,
                        model_used="text_input",
                        word_count=len(transcript_text.split()),
                        backend="text_input",
                    )
                    analysis = platform.nlp.analyse_call(
                        call_id=f"text_{datetime.now().strftime('%H%M%S')}",
                        segments=segs,
                        full_text=transcript_text,
                        duration_seconds=tr.duration_seconds,
                    )

                    from src.orchestrator import ProcessingResult
                    new_result = ProcessingResult(
                        call_id=analysis.call_id,
                        audio_path="text_input",
                        transcription=tr,
                        analysis=analysis,
                        processing_time_sec=0.05,
                        backend_info={"transcription": "text_input", "diarization": "pattern", "emotion": "lexicon"},
                    )
                    st.session_state.result = new_result
                st.success("✓ Analysis complete — switch to other tabs to explore results")
                st.rerun()

        # API info
        st.markdown('<div class="sec-head" style="margin-top:2rem;"><h3>REST API</h3><span class="sec-tag">FastAPI · OpenAPI docs</span></div>', unsafe_allow_html=True)
        st.code("""# Analyse audio file
curl -X POST http://localhost:8000/api/v1/analyse \\
  -F "file=@call_001.wav" \\
  -F "language=en" \\
  -F "num_speakers=2"

# Analyse transcript text
curl -X POST http://localhost:8000/api/v1/analyse/text \\
  -H "Content-Type: application/json" \\
  -d '{"text": "Agent: Thank you for calling..."}'

# Get aggregate stats
curl http://localhost:8000/api/v1/stats

# OpenAPI docs
open http://localhost:8000/docs""", language="bash")

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("""
<div style="margin-top:3rem;padding-top:1.5rem;border-top:1px solid rgba(0,200,220,0.1);display:flex;justify-content:space-between;align-items:center;">
  <div style="font-family:JetBrains Mono,monospace;font-size:0.62rem;color:#1e3a4a;letter-spacing:0.1em;">
    CALLSENSE AI v1.0 · WHISPER + PYANNOTE + VADER + TRANSFORMERS
  </div>
  <div style="font-family:JetBrains Mono,monospace;font-size:0.62rem;color:#1e3a4a;">
    Built for Upwork Portfolio · Speech + NLP + MLOps
  </div>
</div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
