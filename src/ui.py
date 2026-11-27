"""UI helpers for the Streamlit dashboard: light theme CSS, metric cards, badges, chart styling."""
from __future__ import annotations

import html

import streamlit as st

PRIMARY = "#2563EB"
TEXT = "#0F172A"
MUTED = "#64748B"
BORDER = "#E2E8F0"

ORDER = ["Positive", "Neutral", "Negative"]
SENTIMENT_COLORS = {"Positive": "#16A34A", "Neutral": "#F59E0B", "Negative": "#EF4444"}
SENTIMENT_BG = {"Positive": "#DCFCE7", "Neutral": "#FEF3C7", "Negative": "#FEE2E2"}
SENTIMENT_ICONS = {"Positive": "😊", "Neutral": "😐", "Negative": "😞"}

CSS = """
<style>
:root { --primary:#2563EB; --bg:#F4F7FB; --card:#FFFFFF; --text:#0F172A; --muted:#64748B; --border:#E2E8F0; }
.stApp { background: var(--bg); }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px; }

/* Sidebar */
section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid var(--border); }
.brand { display:flex; align-items:center; gap:10px; padding: 4px 4px 14px 4px; }
.brand-logo { width:40px; height:40px; border-radius:12px; display:flex; align-items:center; justify-content:center;
  background: linear-gradient(135deg,#2563EB,#60A5FA); color:#fff; font-size:20px; }
.brand-name { font-weight:700; font-size:15px; color:var(--text); line-height:1.2; }
.brand-sub { font-size:12px; color:var(--muted); }
.side-card { background:#F8FAFC; border:1px solid var(--border); border-radius:12px; padding:12px 14px; margin-top:10px; font-size:13px; color:var(--text); }
.side-card b { color: var(--text); }
.side-label { font-size:11px; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); margin:14px 0 4px 2px; font-weight:600; }
section[data-testid="stSidebar"] button { justify-content:flex-start; border-radius:10px; }

/* Page header */
.page-title { font-size: 28px; font-weight: 750; color: var(--text); margin: 0; letter-spacing:-.01em; }
.page-sub { color: var(--muted); font-size: 15px; margin: 2px 0 18px 0; }

/* KPI cards */
.kpi { background: var(--card); border:1px solid var(--border); border-radius:16px; padding:16px 18px;
  display:flex; align-items:center; gap:14px; box-shadow: 0 1px 3px rgba(15,23,42,.05); height:100%; }
.kpi-icon { width:46px; height:46px; border-radius:14px; display:flex; align-items:center; justify-content:center;
  font-size:22px; background: color-mix(in srgb, var(--accent) 14%, white); flex-shrink:0; }
.kpi-label { font-size:12.5px; color:var(--muted); font-weight:600; text-transform:uppercase; letter-spacing:.04em; }
.kpi-value { font-size:27px; font-weight:750; color:var(--text); line-height:1.15; }
.kpi-sub { font-size:12px; color:var(--muted); margin-top:1px; }

/* Charts, tables and panels as white cards */
div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"] {
  background:#fff; border:1px solid var(--border); border-radius:16px; padding:6px; box-shadow: 0 1px 3px rgba(15,23,42,.05); }
[data-testid="stVerticalBlockBorderWrapper"]:has(.panel-marker) {
  background:#fff; border:1px solid var(--border); border-radius:16px; box-shadow: 0 1px 3px rgba(15,23,42,.05); }
.panel-title { font-weight:700; font-size:16px; color:var(--text); margin-bottom:2px; }
.panel-sub { color:var(--muted); font-size:13px; margin-bottom:8px; }

/* Badges and results */
.badge { display:inline-block; padding:4px 12px; border-radius:999px; font-weight:700; font-size:13px; }
.result-box { border-radius:16px; padding:18px 20px; border:1px solid var(--border); background:#fff; }
.result-sentiment { font-size:32px; font-weight:800; margin:2px 0; }
.note { color:var(--muted); font-size:12.5px; }
.stButton > button[kind="primary"], .stDownloadButton > button { border-radius:10px; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f"<p class='page-title'>{html.escape(title)}</p><p class='page-sub'>{html.escape(subtitle)}</p>",
                unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str = "", color: str = PRIMARY, icon: str = "📊") -> str:
    # One line, no indentation: Markdown would otherwise treat indented HTML as a code block.
    return (f"<div class='kpi' style='--accent:{color}'><div class='kpi-icon'>{icon}</div><div>"
            f"<div class='kpi-label'>{html.escape(label)}</div><div class='kpi-value'>{html.escape(str(value))}</div>"
            f"<div class='kpi-sub'>{html.escape(sub)}</div></div></div>")


def kpi_row(cards: list[dict]) -> None:
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        col.markdown(kpi_card(**card), unsafe_allow_html=True)


def badge(sentiment: str) -> str:
    return (f"<span class='badge' style='background:{SENTIMENT_BG.get(sentiment, '#E2E8F0')};"
            f"color:{SENTIMENT_COLORS.get(sentiment, TEXT)}'>{html.escape(sentiment)}</span>")


def panel_title(title: str, sub: str = "") -> None:
    st.markdown(f"<span class='panel-marker'></span><div class='panel-title'>{html.escape(title)}</div>"
                + (f"<div class='panel-sub'>{html.escape(sub)}</div>" if sub else ""), unsafe_allow_html=True)


def style_fig(fig, height: int = 340, legend: bool = True):
    fig.update_layout(
        template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, Roboto, sans-serif", color=TEXT, size=13),
        margin=dict(l=14, r=14, t=56, b=14), height=height, title=dict(font=dict(size=16), x=0.02),
        showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5, title=None))
    return fig


def show(fig, key: str | None = None, height: int = 340, legend: bool = True) -> None:
    st.plotly_chart(style_fig(fig, height, legend), width="stretch", key=key)


def color_sentiment_cells(styler, columns):
    """Colour sentiment cells in a pandas Styler (works with pandas 2.0 and newer)."""
    def _c(v):
        return (f"background-color:{SENTIMENT_BG.get(v, 'white')};color:{SENTIMENT_COLORS.get(v, TEXT)};font-weight:600"
                if v in SENTIMENT_BG else "")
    apply = getattr(styler, "map", None) or styler.applymap
    return apply(_c, subset=columns)
