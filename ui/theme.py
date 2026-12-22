"""Dark Trading Terminal design tokens, global CSS, and reusable HTML helpers."""

from __future__ import annotations

from html import escape as html_escape

import streamlit as st

TERMINAL_PALETTE = {
    "bg": "#FAF9F6",
    "surface": "#FFFFFF",
    "surface_alt": "#F6F3EC",
    "glass": "rgba(255, 255, 255, 0.94)",
    "border": "#EAE4D8",
    "border_strong": "#D8C18A",
    "text": "#252525",
    "text_secondary": "#4A4741",
    "muted": "#77736B",
    "green": "#16865B",
    "green_soft": "rgba(22, 134, 91, 0.10)",
    "red": "#D9534F",
    "red_soft": "rgba(217, 83, 79, 0.10)",
    "amber": "#C5A253",
    "amber_soft": "rgba(197, 162, 83, 0.14)",
    "cyan": "#D8C18A",
}


def inject_terminal_theme() -> None:
    """Apply the luxury White + Champagne Gold fintech theme globally."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        :root {
            color-scheme: light;
            --ss-bg: #FAF9F6;
            --ss-surface: #FFFFFF;
            --ss-surface-2: #F7F4EC;
            --ss-glass: rgba(255, 255, 255, 0.94);
            --ss-border: #EAE4D8;
            --ss-border-hover: #D8C18A;
            --ss-text: #252525;
            --ss-text-dim: #4E4B45;
            --ss-muted: #77736B;
            --ss-gold: #C5A253;
            --ss-gold-soft: rgba(197, 162, 83, 0.13);
            --ss-champagne: #D8C18A;
            --ss-green: #16865B;
            --ss-green-soft: rgba(22, 134, 91, 0.10);
            --ss-red: #D9534F;
            --ss-red-soft: rgba(217, 83, 79, 0.10);
            --ss-amber: #B8892E;
            --ss-cyan: #C5A253;
            --ss-shadow: 0 4px 20px rgba(37, 37, 37, 0.05);
            --ss-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            --ss-sans: 'Inter', ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        html, body, .stApp, [data-testid="stAppViewContainer"] {
            background: var(--ss-bg) !important;
            color: var(--ss-text) !important;
            font-family: var(--ss-sans) !important;
        }

        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        #MainMenu,
        footer {
            display: none !important;
        }

        [data-testid="stHeader"] {
            background: rgba(250, 249, 246, 0.90) !important;
            backdrop-filter: blur(10px);
            border-bottom: 1px solid #EAE4D8;
            height: 2.75rem !important;
        }

        [data-testid="stMainBlockContainer"],
        .block-container {
            max-width: 1380px !important;
            padding: 3.25rem clamp(1rem, 2.5vw, 2.25rem) 5.5rem !important;
        }

        h1, h2, h3, h4 {
            color: var(--ss-text) !important;
            font-family: var(--ss-sans) !important;
            letter-spacing: -0.025em !important;
        }

        h1 { font-size: 1.85rem !important; font-weight: 700 !important; }
        h2 { font-size: 1.3rem !important; font-weight: 650 !important; }
        h3 { font-size: 1.02rem !important; font-weight: 600 !important; }

        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li {
            color: var(--ss-text-dim);
            font-size: 0.92rem;
            line-height: 1.55;
        }

        [data-testid="stCaptionContainer"] p {
            color: var(--ss-muted) !important;
            font-size: 0.78rem !important;
        }

        /* Inputs & selects */
        .stApp input,
        .stApp textarea,
        .stApp div[data-baseweb="select"] > div,
        .stApp div[data-baseweb="input"] {
            background-color: #FFFFFF !important;
            color: var(--ss-text) !important;
            border: 1px solid var(--ss-border) !important;
            border-radius: 10px !important;
            transition: border-color 0.16s ease, box-shadow 0.16s ease;
        }

        .stApp input::placeholder,
        .stApp textarea::placeholder {
            color: #9A958B !important;
            opacity: 1 !important;
        }

        .stApp input:focus,
        .stApp textarea:focus,
        .stApp div[data-baseweb="select"] > div:focus-within,
        .stApp div[data-baseweb="input"]:focus-within {
            border-color: var(--ss-gold) !important;
            box-shadow: 0 0 0 2px rgba(197, 162, 83, 0.22) !important;
        }

        [data-baseweb="popover"],
        [data-baseweb="menu"],
        [data-baseweb="select"] ul {
            background: #FFFFFF !important;
            color: var(--ss-text) !important;
            border: 1px solid #EAE4D8 !important;
            box-shadow: 0 10px 28px rgba(37, 37, 37, 0.08) !important;
        }

        [data-baseweb="menu"] li:hover,
        [data-baseweb="select"] [role="option"]:hover {
            background: #FAF6EC !important;
        }

        /* Buttons */
        [data-testid="stBaseButton-primary"],
        [data-testid="stFormSubmitButton"] button {
            background: linear-gradient(135deg, #C5A253, #B48F3F) !important;
            color: #FFFFFF !important;
            border: 1px solid #C5A253 !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            letter-spacing: -0.01em;
            box-shadow: 0 3px 12px rgba(197, 162, 83, 0.22);
            transition: transform 0.15s ease, filter 0.15s ease, box-shadow 0.15s ease;
        }

        [data-testid="stBaseButton-primary"]:hover,
        [data-testid="stFormSubmitButton"] button:hover {
            filter: brightness(1.05);
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(197, 162, 83, 0.30);
        }

        [data-testid="stBaseButton-secondary"] {
            background: #FFFFFF !important;
            color: var(--ss-text) !important;
            border: 1px solid #EAE4D8 !important;
            border-radius: 10px !important;
            font-weight: 500 !important;
            font-size: 0.84rem !important;
            transition: border-color 0.15s ease, background 0.15s ease, color 0.15s ease, box-shadow 0.15s ease;
        }

        [data-testid="stBaseButton-secondary"]:hover {
            background: #FAF6EC !important;
            color: #252525 !important;
            border-color: #D8C18A !important;
            box-shadow: 0 3px 10px rgba(197, 162, 83, 0.10);
        }

        /* Metrics & Containers */
        [data-testid="stMetric"] {
            background: var(--ss-surface) !important;
            border: 1px solid var(--ss-border) !important;
            border-radius: 12px !important;
            padding: 0.9rem 1.05rem !important;
        }

        [data-testid="stMetricLabel"] p {
            color: var(--ss-muted) !important;
            font-size: 0.74rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        [data-testid="stMetricValue"] {
            font-family: var(--ss-mono) !important;
            font-variant-numeric: tabular-nums;
            font-size: 1.28rem !important;
            font-weight: 700 !important;
            color: var(--ss-text) !important;
        }

        [data-testid="stDataFrame"],
        [data-testid="stExpander"] {
            background: var(--ss-surface) !important;
            border: 1px solid var(--ss-border) !important;
            border-radius: 12px !important;
        }

        /* Terminal Tabs */
        [role="tablist"] {
            gap: 0.35rem;
            border-bottom: 1px solid var(--ss-border) !important;
        }

        [data-testid="stTab"] {
            height: 2.5rem;
            padding: 0 0.9rem !important;
            border-radius: 8px 8px 0 0 !important;
            border: 1px solid transparent !important;
            color: var(--ss-muted) !important;
            background: transparent !important;
            font-size: 0.85rem !important;
            font-weight: 550 !important;
        }

        [data-testid="stTab"][aria-selected="true"] {
            color: var(--ss-text) !important;
            background: var(--ss-surface) !important;
            border-color: var(--ss-border) !important;
            border-bottom-color: var(--ss-surface) !important;
            box-shadow: inset 0 -2px 0 var(--ss-gold);
        }

        /* Top Navigation Shell */
        .ss-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.65rem 1rem;
            margin-bottom: 1rem;
            background: var(--ss-surface);
            backdrop-filter: blur(12px);
            border: 1px solid var(--ss-border);
            border-radius: 14px;
            box-shadow: var(--ss-shadow);
        }

        .ss-brand {
            display: flex;
            align-items: center;
            gap: 0.7rem;
        }

        .ss-logo-badge {
            width: 34px;
            height: 34px;
            border-radius: 9px;
            display: grid;
            place-items: center;
            background: linear-gradient(135deg, #FAF5E8, #F2E5C6);
            border: 1px solid #D8C18A;
            color: #9E7D34;
            font-family: var(--ss-mono);
            font-weight: 700;
            font-size: 0.9rem;
            letter-spacing: -0.06em;
        }

        .ss-brand-title {
            color: var(--ss-text);
            font-weight: 700;
            font-size: 1rem;
            letter-spacing: -0.02em;
            line-height: 1.15;
        }

        .ss-brand-sub {
            color: var(--ss-muted);
            font-size: 0.68rem;
            letter-spacing: 0.09em;
            text-transform: uppercase;
        }

        .ss-status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.32rem 0.7rem;
            border-radius: 999px;
            background: #FAF9F6;
            border: 1px solid #EAE4D8;
            color: var(--ss-text);
            font-size: 0.74rem;
            font-weight: 500;
        }

        .ss-live-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: var(--ss-gold);
            box-shadow: 0 0 8px rgba(197, 162, 83, 0.55);
        }

        /* Home Hero & Featured Company Cards */
        .ss-search-hero {
            padding: 2rem clamp(1.25rem, 3vw, 2.25rem) 1.5rem;
            margin-bottom: 1.25rem;
            background: radial-gradient(circle at 85% 15%, rgba(216, 193, 138, 0.20), transparent 45%),
                        var(--ss-surface);
            border: 1px solid var(--ss-border);
            border-radius: 18px;
            box-shadow: var(--ss-shadow);
        }

        .ss-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            color: #9E7D34;
            font-family: var(--ss-mono);
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            margin-bottom: 0.65rem;
        }

        .ss-hero-title {
            color: var(--ss-text);
            font-size: clamp(1.45rem, 2.6vw, 2.05rem);
            font-weight: 700;
            letter-spacing: -0.03em;
            line-height: 1.18;
            margin: 0 0 0.5rem 0;
        }

        .ss-hero-sub {
            color: var(--ss-muted);
            font-size: 0.94rem;
            max-width: 680px;
            margin: 0;
        }

        .ss-featured-card {
            background: var(--ss-surface);
            border: 1px solid var(--ss-border);
            border-radius: 14px;
            padding: 1rem 1.05rem 0.95rem;
            min-height: 118px;
            margin-bottom: 0.45rem;
            transition: border-color 0.18s ease, transform 0.18s ease, background 0.18s ease;
        }

        .ss-featured-card:hover {
            border-color: #D8C18A;
            background: var(--ss-surface-2);
            transform: translateY(-2px);
        }

        .ss-card-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.55rem;
        }

        .ss-ticker-badge {
            font-family: var(--ss-mono);
            font-size: 0.73rem;
            font-weight: 600;
            color: #8E6D25;
            background: rgba(216, 193, 138, 0.20);
            border: 1px solid #D8C18A;
            padding: 0.18rem 0.48rem;
            border-radius: 6px;
        }

        .ss-exchange-tag {
            font-family: var(--ss-mono);
            font-size: 0.68rem;
            color: var(--ss-muted);
            border: 1px solid var(--ss-border);
            padding: 0.14rem 0.42rem;
            border-radius: 5px;
        }

        .ss-company-name {
            color: var(--ss-text);
            font-size: 0.98rem;
            font-weight: 650;
            letter-spacing: -0.01em;
            margin-bottom: 0.22rem;
        }

        .ss-company-sector {
            color: var(--ss-muted);
            font-size: 0.78rem;
        }

        /* Terminal Quote Header & Cards */
        .ss-panel {
            background: var(--ss-surface);
            border: 1px solid var(--ss-border);
            border-radius: 14px;
            padding: 1.05rem 1.2rem;
            margin-bottom: 0.9rem;
        }

        .ss-panel-glass {
            background: var(--ss-glass);
            backdrop-filter: blur(12px);
            border: 1px solid var(--ss-border);
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.9rem;
        }

        .ss-quote-strip {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 1.1rem 1.25rem;
            background: var(--ss-glass);
            backdrop-filter: blur(12px);
            border: 1px solid var(--ss-border);
            border-radius: 14px;
            margin-bottom: 0.9rem;
        }

        .ss-quote-symbol {
            font-family: var(--ss-mono);
            font-size: 0.78rem;
            color: var(--ss-muted);
            letter-spacing: 0.06em;
        }

        .ss-quote-name {
            color: var(--ss-text);
            font-size: 1.32rem;
            font-weight: 700;
            letter-spacing: -0.025em;
        }

        .ss-quote-price {
            font-family: var(--ss-mono);
            font-variant-numeric: tabular-nums;
            font-size: 1.7rem;
            font-weight: 700;
            color: var(--ss-text);
            line-height: 1.1;
        }

        .ss-delta-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.22rem 0.6rem;
            border-radius: 999px;
            font-family: var(--ss-mono);
            font-size: 0.8rem;
            font-weight: 650;
            font-variant-numeric: tabular-nums;
        }

        .ss-delta-pill.pos {
            color: var(--ss-green);
            background: var(--ss-green-soft);
            border: 1px solid rgba(22, 134, 91, 0.28);
        }

        .ss-delta-pill.neg {
            color: var(--ss-red);
            background: var(--ss-red-soft);
            border: 1px solid rgba(217, 83, 79, 0.28);
        }

        .ss-kpi-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.7rem;
            margin-bottom: 1rem;
        }

        .ss-kpi-cell {
            background: var(--ss-surface);
            border: 1px solid var(--ss-border);
            border-radius: 12px;
            padding: 0.8rem 0.95rem;
            transition: border-color 0.16s ease;
        }

        .ss-kpi-cell:hover {
            border-color: rgba(148, 163, 184, 0.28);
        }

        .ss-kpi-label {
            color: var(--ss-muted);
            font-size: 0.71rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.35rem;
        }

        .ss-kpi-val {
            color: var(--ss-text);
            font-family: var(--ss-mono);
            font-variant-numeric: tabular-nums;
            font-size: 1.06rem;
            font-weight: 650;
        }

        .ss-kpi-val.pos { color: var(--ss-green); }
        .ss-kpi-val.neg { color: var(--ss-red); }

        .ss-kpi-sub {
            color: var(--ss-muted);
            font-size: 0.72rem;
            margin-top: 0.2rem;
        }

        .ss-section-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            margin: 1.35rem 0 0.65rem;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid var(--ss-border);
        }

        .ss-section-title {
            color: var(--ss-text);
            font-size: 1.02rem;
            font-weight: 650;
            letter-spacing: -0.015em;
        }

        .ss-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            font-family: var(--ss-mono);
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.03em;
        }

        .ss-badge-green {
            color: var(--ss-green);
            background: var(--ss-green-soft);
            border: 1px solid rgba(22, 134, 91, 0.28);
        }

        .ss-badge-red {
            color: var(--ss-red);
            background: var(--ss-red-soft);
            border: 1px solid rgba(217, 83, 79, 0.28);
        }

        .ss-badge-amber {
            color: #9E7D34;
            background: rgba(216, 193, 138, 0.20);
            border: 1px solid #D8C18A;
        }

        .ss-badge-muted {
            color: var(--ss-muted);
            background: #FAF9F6;
            border: 1px solid var(--ss-border);
        }

        .ss-unavailable-box {
            background: #FAF9F6;
            border: 1px dashed #D8C18A;
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            color: var(--ss-text-dim);
            font-size: 0.86rem;
            line-height: 1.5;
        }

        /* Clean unnumbered navigation pills with smooth hover & active transitions */
        [class*="st-key-step_nav_"] button {
            white-space: nowrap !important;
            padding: 0.48rem 0.65rem !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
            border-radius: 11px !important;
            transition: background-color 0.24s ease,
                        color 0.24s ease,
                        border-color 0.24s ease,
                        transform 0.20s cubic-bezier(0.22, 1, 0.36, 1),
                        box-shadow 0.24s ease !important;
        }

        [class*="st-key-step_nav_"] button:hover {
            transform: translateY(-2px) !important;
            border-color: #C5A253 !important;
            box-shadow: 0 6px 18px rgba(197, 162, 83, 0.16) !important;
        }

        /* Floating AI Chatbot Button + Drawer */
        .st-key-stockscope_chat_fab {
            position: fixed !important;
            bottom: 22px !important;
            right: 24px !important;
            z-index: 9999 !important;
            width: auto !important;
        }

        .st-key-stockscope_chat_fab button {
            background: linear-gradient(135deg, #C5A253, #B48F3F) !important;
            color: #FFFFFF !important;
            border: 1px solid #C5A253 !important;
            border-radius: 999px !important;
            padding: 0.52rem 1.05rem !important;
            font-weight: 700 !important;
            font-size: 0.83rem !important;
            box-shadow: 0 8px 24px rgba(197, 162, 83, 0.32), 0 4px 12px rgba(37, 37, 37, 0.12) !important;
        }

        .st-key-stockscope_chat_drawer {
            position: fixed !important;
            bottom: 72px !important;
            right: 20px !important;
            width: min(410px, calc(100vw - 28px)) !important;
            max-height: calc(100vh - 115px) !important;
            overflow-y: auto !important;
            z-index: 9998 !important;
            background: rgba(255, 255, 255, 0.98) !important;
            backdrop-filter: blur(18px) !important;
            border: 1px solid #D8C18A !important;
            border-radius: 18px !important;
            padding: 0.85rem 0.95rem 1.05rem !important;
            box-shadow: 0 24px 60px rgba(37, 37, 37, 0.16) !important;
        }

        .st-key-stockscope_chat_drawer [data-testid="stChatMessage"] {
            background: #FAF9F6 !important;
            border: 1px solid #EAE4D8 !important;
            border-radius: 12px !important;
            padding: 0.5rem 0.68rem !important;
        }

        /* Bento Grid Cards & Beginner-Friendly Stepper */
        .ss-bento-grid-3 {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.85rem;
            margin: 0.8rem 0 1.05rem;
        }

        .ss-bento-grid-4 {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.85rem;
            margin: 0.8rem 0 1.05rem;
        }

        .ss-bento-card {
            background: var(--ss-surface);
            border: 1px solid var(--ss-border);
            border-radius: 16px;
            padding: 1.05rem 1.15rem;
            box-shadow: var(--ss-shadow);
            transition: border-color 0.16s ease, transform 0.16s ease, background 0.16s ease;
        }

        .ss-bento-card:hover {
            border-color: #D8C18A;
            background: var(--ss-surface-2);
            transform: translateY(-1px);
        }

        .ss-bento-card.highlight {
            border-color: #D8C18A;
            background: linear-gradient(160deg, rgba(216, 193, 138, 0.16), #FFFFFF);
        }

        .ss-bento-grid-2 {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.85rem;
            margin: 0.7rem 0 0.95rem;
        }

        .ss-auth-card {
            max-width: 480px;
            margin: 1.5rem auto 0.75rem;
            background: var(--ss-surface);
            border: 1px solid var(--ss-border);
            border-radius: 18px;
            padding: 1.6rem 1.75rem;
            box-shadow: var(--ss-shadow);
        }

        .ss-bento-card.risk-low {
            border-color: rgba(22, 134, 91, 0.38);
        }

        .ss-bento-card.risk-mod {
            border-color: #D8C18A;
        }

        .ss-bento-card.risk-high {
            border-color: rgba(217, 83, 79, 0.45);
        }

        .ss-step-num {
            display: inline-grid;
            width: 28px;
            height: 28px;
            place-items: center;
            border-radius: 8px;
            background: linear-gradient(135deg, #FAF5E8, #F2E5C6);
            border: 1px solid #D8C18A;
            color: #9E7D34;
            font-family: var(--ss-mono);
            font-size: 0.78rem;
            font-weight: 700;
            margin-bottom: 0.65rem;
        }

        .ss-rec-banner {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            border-radius: 20px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1rem;
            border: 1px solid var(--ss-border);
            box-shadow: var(--ss-shadow);
        }

        .ss-rec-banner.buy {
            background: radial-gradient(circle at 85% 20%, rgba(22, 134, 91, 0.10), transparent 55%), #FFFFFF;
            border-color: rgba(22, 134, 91, 0.36);
        }

        .ss-rec-banner.sell {
            background: radial-gradient(circle at 85% 20%, rgba(217, 83, 79, 0.10), transparent 55%), #FFFFFF;
            border-color: rgba(217, 83, 79, 0.36);
        }

        .ss-rec-banner.hold {
            background: radial-gradient(circle at 85% 20%, rgba(216, 193, 138, 0.24), transparent 55%), #FFFFFF;
            border-color: #D8C18A;
        }

        .ss-rec-label {
            font-family: var(--ss-mono);
            font-size: 2rem;
            font-weight: 800;
            letter-spacing: -0.02em;
        }

        .ss-rec-label.buy { color: var(--ss-green); }
        .ss-rec-label.sell { color: var(--ss-red); }
        .ss-rec-label.hold { color: #9E7D34; }

        @media (max-width: 960px) {
            .ss-bento-grid-3, .ss-bento-grid-4 {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        /* ============================================================== */
        /*  Clearly Visible SaaS Micro-Interactions & Animations (600ms)  */
        /* ============================================================== */
        @keyframes ss-page-slide-in {
            0%   { opacity: 0; transform: translateX(16px); }
            100% { opacity: 1; transform: translateX(0); }
        }

        @keyframes ss-tab-slide-in {
            0%   { opacity: 0; transform: translateX(10px); }
            100% { opacity: 1; transform: translateX(0); }
        }

        [class*="st-key-ss_page_view_"] {
            animation: ss-page-slide-in 0.30s cubic-bezier(0.22, 1, 0.36, 1) both !important;
            will-change: transform, opacity;
        }

        [role="tabpanel"] {
            animation: ss-tab-slide-in 0.24s cubic-bezier(0.22, 1, 0.36, 1) both !important;
        }

        @keyframes ss-fade-up {
            0%   { opacity: 0; transform: translateY(16px); }
            100% { opacity: 1; transform: translateY(0); }
        }

        @keyframes ss-num-reveal {
            0%   { opacity: 0; transform: translateY(10px) scale(0.97); }
            100% { opacity: 1; transform: translateY(0) scale(1); }
        }

        @keyframes ss-hero-gradient {
            0%   { background-position: 0% 50%; }
            50%  { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        @keyframes ss-fab-float {
            0%, 100% {
                transform: translateY(0);
                box-shadow: 0 8px 24px rgba(197, 162, 83, 0.30), 0 0 0 0 rgba(197, 162, 83, 0.36);
            }
            50% {
                transform: translateY(-5px);
                box-shadow: 0 14px 30px rgba(197, 162, 83, 0.38), 0 0 0 9px rgba(197, 162, 83, 0);
            }
        }

        @keyframes ss-nav-indicator {
            0%   { transform: scaleX(0.2); opacity: 0.3; }
            100% { transform: scaleX(1); opacity: 1; }
        }

        @keyframes ss-msg-in {
            0%   { opacity: 0; transform: translateY(12px); }
            100% { opacity: 1; transform: translateY(0); }
        }

        @keyframes ss-shimmer {
            0%   { background-position: -220% 0; }
            100% { background-position: 220% 0; }
        }

        @keyframes ss-dot-bounce {
            0%, 80%, 100% { opacity: 0.28; transform: translateY(0); }
            40%           { opacity: 1; transform: translateY(-4px); }
        }

        /* 1. Smooth fade-in & slide-up (420ms) on cards, banners, charts & tables */
        .ss-bento-card,
        .ss-kpi-cell,
        .ss-quote-strip,
        .ss-rec-banner,
        [data-testid="stPlotlyChart"],
        [data-testid="stDataFrame"] {
            animation: ss-fade-up 0.42s cubic-bezier(0.22, 1, 0.36, 1) both !important;
            will-change: transform, opacity;
        }

        /* Explicit stagger classes that work reliably inside st.columns() */
        .ss-delay-0 { animation-delay: 0.02s !important; }
        .ss-delay-1 { animation-delay: 0.10s !important; }
        .ss-delay-2 { animation-delay: 0.18s !important; }
        .ss-delay-3 { animation-delay: 0.26s !important; }
        .ss-delay-4 { animation-delay: 0.34s !important; }

        .ss-bento-grid-4 > .ss-bento-card:nth-child(2),
        .ss-bento-grid-3 > .ss-bento-card:nth-child(2),
        .ss-bento-grid-2 > .ss-bento-card:nth-child(2),
        .ss-kpi-grid > .ss-kpi-cell:nth-child(2) { animation-delay: 0.10s !important; }
        .ss-bento-grid-4 > .ss-bento-card:nth-child(3),
        .ss-bento-grid-3 > .ss-bento-card:nth-child(3),
        .ss-kpi-grid > .ss-kpi-cell:nth-child(3) { animation-delay: 0.18s !important; }
        .ss-bento-grid-4 > .ss-bento-card:nth-child(4),
        .ss-kpi-grid > .ss-kpi-cell:nth-child(4) { animation-delay: 0.26s !important; }

        /* 2. Reveal settle for financial values */
        .ss-quote-price,
        .ss-kpi-val,
        [data-testid="stMetricValue"] {
            animation: ss-num-reveal 0.62s cubic-bezier(0.22, 1, 0.36, 1) both !important;
        }

        /* 3. Smooth stock card hover: visible lift + emerald glow */
        .ss-bento-card,
        .ss-kpi-cell {
            transition: transform 0.26s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.26s ease,
                        box-shadow 0.26s ease,
                        background 0.26s ease !important;
        }

        .ss-bento-card:hover,
        .ss-kpi-cell:hover {
            transform: translateY(-4px) !important;
            border-color: #C5A253 !important;
            box-shadow: 0 12px 28px rgba(37, 37, 37, 0.08), 0 0 18px rgba(197, 162, 83, 0.16) !important;
        }

        /* 4. Tactile button hover & click feedback */
        [data-testid="stBaseButton-primary"]:active,
        [data-testid="stBaseButton-secondary"]:active,
        [data-testid="stFormSubmitButton"] button:active {
            transform: scale(0.975) translateY(0) !important;
        }

        /* 5. Animated active navigation indicator */
        [class*="st-key-step_nav_"] button[kind="primary"],
        [class*="st-key-step_nav_"] button[data-testid="stBaseButton-primary"] {
            position: relative;
            overflow: hidden;
        }

        [class*="st-key-step_nav_"] button[kind="primary"]::after,
        [class*="st-key-step_nav_"] button[data-testid="stBaseButton-primary"]::after {
            content: "";
            position: absolute;
            left: 14%;
            right: 14%;
            bottom: 3px;
            height: 2px;
            border-radius: 99px;
            background: rgba(255, 255, 255, 0.85);
            transform-origin: center;
            animation: ss-nav-indicator 0.42s cubic-bezier(0.22, 1, 0.36, 1) both !important;
        }

        /* 6. Smooth floating Gemini launcher animation */
        .st-key-stockscope_chat_fab button {
            animation: ss-fab-float 3.8s ease-in-out infinite !important;
        }

        .st-key-stockscope_chat_fab button:hover {
            animation: none !important;
            transform: translateY(-4px) scale(1.03) !important;
            box-shadow: 0 14px 32px rgba(197, 162, 83, 0.42) !important;
        }

        @keyframes ss-drawer-in {
            0%   { opacity: 0; transform: translateY(16px) scale(0.97); }
            100% { opacity: 1; transform: translateY(0) scale(1); }
        }

        .st-key-stockscope_chat_drawer {
            animation: ss-drawer-in 0.32s cubic-bezier(0.22, 1, 0.36, 1) both !important;
        }

        /* Glassmorphic Champagne Bento cards */
        .ss-bento-card.highlight {
            background: linear-gradient(160deg, rgba(216, 193, 138, 0.16), rgba(255, 255, 255, 0.96)) !important;
            backdrop-filter: blur(12px) !important;
            -webkit-backdrop-filter: blur(12px) !important;
        }

        /* Scroll-triggered reveal on section headers & 2-col grids only (never hold charts invisible in tabs) */
        @supports (animation-timeline: view()) {
            .ss-section-header,
            .ss-bento-grid-2 {
                animation: ss-fade-up 0.55s cubic-bezier(0.22, 1, 0.36, 1) both !important;
                animation-timeline: view() !important;
                animation-range: entry 0% cover 20% !important;
            }
        }

        /* 7. Smooth chat message fade-in & typing dots */
        .st-key-stockscope_chat_drawer [data-testid="stChatMessage"],
        [data-testid="stChatMessage"] {
            animation: ss-msg-in 0.45s cubic-bezier(0.22, 1, 0.36, 1) both !important;
        }

        .ss-typing-row {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.45rem 0.72rem;
            border-radius: 10px;
            background: #FAF9F6;
            border: 1px solid #EAE4D8;
            color: #77736B;
            font-size: 0.78rem;
            margin: 0.25rem 0;
        }

        .ss-typing-dots {
            display: inline-flex;
            gap: 4px;
            align-items: center;
        }

        .ss-typing-dots span {
            width: 5px;
            height: 5px;
            border-radius: 50%;
            background: #C5A253;
            animation: ss-dot-bounce 1.2s ease-in-out infinite;
        }

        .ss-typing-dots span:nth-child(2) { animation-delay: 0.16s; }
        .ss-typing-dots span:nth-child(3) { animation-delay: 0.32s; }

        /* 9. Elegant skeleton shimmer cards */
        .ss-skeleton-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.85rem;
            margin: 0.6rem 0 1rem;
        }

        .ss-skeleton-card {
            height: 112px;
            border-radius: 16px;
            border: 1px solid #EAE4D8;
            background: linear-gradient(
                90deg,
                #FFFFFF 20%,
                #F7F3E9 50%,
                #FFFFFF 80%
            );
            background-size: 220% 100%;
            animation: ss-shimmer 1.6s ease-in-out infinite;
        }

        /* 10. Subtle animated gradient on welcome/hero surface */
        .ss-search-hero {
            background: linear-gradient(
                125deg,
                #FFFFFF 0%,
                #FAF6EC 38%,
                #FFFFFF 68%,
                #F6F1E4 100%
            ) !important;
            background-size: 240% 240% !important;
            animation: ss-hero-gradient 18s ease infinite, ss-fade-up 0.42s cubic-bezier(0.22, 1, 0.36, 1) both !important;
        }

        /* Accessibility: respect prefers-reduced-motion */
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation: none !important;
                transition: none !important;
            }
        }

        @media (max-width: 900px) {
            .ss-kpi-grid,
            .ss-bento-grid-4 {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .ss-bento-grid-3 {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        @media (max-width: 640px) {
            .ss-kpi-grid,
            .ss-bento-grid-2,
            .ss-bento-grid-3,
            .ss-bento-grid-4 {
                grid-template-columns: 1fr;
            }
            .ss-topbar,
            .ss-quote-strip,
            .ss-rec-banner {
                flex-direction: column;
                align-items: flex-start !important;
                gap: 0.6rem;
            }
            .st-key-stockscope_chat_drawer {
                right: 10px !important;
                left: 10px !important;
                width: auto !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_top_bar(active_page: str, active_ticker: str | None) -> str:
    """Render top brand lockup and primary navigation buttons; return selected page."""
    col_brand, col_nav = st.columns([1.45, 1.35], vertical_alignment="center")
    with col_brand:
        ticker_pill = (
            f'<span class="ss-status-pill"><span class="ss-live-dot"></span>{html_escape(active_ticker)}</span>'
            if active_ticker
            else '<span class="ss-status-pill"><span class="ss-live-dot"></span>NSE · Global Feed</span>'
        )
        st.markdown(
            f"""
            <div class="ss-topbar">
              <div class="ss-brand">
                <div class="ss-logo-badge">SS</div>
                <div>
                  <div class="ss-brand-title">StockScope</div>
                  <div class="ss-brand-sub">AI Market Terminal</div>
                </div>
              </div>
              {ticker_pill}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_nav:
        nav_cols = st.columns(3, gap="small")
        pages = [
            ("home", "Discover"),
            ("terminal", "Market Terminal"),
            ("portfolio", "Portfolio"),
        ]
        selected = active_page
        for col, (page_key, label) in zip(nav_cols, pages):
            with col:
                btn_type = "primary" if active_page == page_key else "secondary"
                if st.button(label, key=f"nav_btn_{page_key}", type=btn_type, width="stretch"):
                    selected = page_key
        return selected


def render_skeleton_cards(count: int = 4) -> None:
    """Render lightweight shimmer skeleton cards while market/model data loads."""
    cards = "".join('<div class="ss-skeleton-card"></div>' for _ in range(count))
    st.markdown(f'<div class="ss-skeleton-grid">{cards}</div>', unsafe_allow_html=True)


def render_animated_kpi_card(
    label: str,
    target_value: float,
    *,
    prefix: str = "₹",
    suffix: str = "",
    decimals: int = 2,
    sub_text: str = "",
    tone: str = "",
    signed: bool = False,
    badge: str = "",
    delay_ms: int = 0,
    height: int = 128,
) -> None:
    """Render a smooth 650ms count-up KPI card (single-shot; never fakes live updates)."""
    sign0 = "+" if signed and target_value > 0 else "−" if target_value < 0 else ""
    initial_text = f"{sign0}{prefix}{abs(target_value):,.{decimals}f}{suffix}"
    badge_html = (
        f'<span class="kpi-badge {html_escape(tone)}">{html_escape(badge)}</span>'
        if badge
        else ""
    )
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; background: transparent;
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  }}
  .kpi {{
    height: {height - 4}px;
    padding: 14px 16px;
    border-radius: 16px;
    border: 1px solid #EAE4D8;
    background: #FFFFFF;
    box-shadow: 0 4px 20px rgba(37, 37, 37, 0.05);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    animation: kpiUp 620ms cubic-bezier(0.22, 1, 0.36, 1) {delay_ms}ms both;
    transition: transform 260ms cubic-bezier(0.22, 1, 0.36, 1), border-color 260ms ease, box-shadow 260ms ease;
  }}
  .kpi:hover {{
    transform: translateY(-4px);
    border-color: #C5A253;
    box-shadow: 0 12px 26px rgba(37, 37, 37, 0.08), 0 0 16px rgba(197, 162, 83, 0.16);
  }}
  .top {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; }}
  .label {{ color: #77736B; font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi-badge {{
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 11px; font-weight: 600; padding: 2px 7px; border-radius: 999px;
    color: #77736B; background: #FAF9F6; border: 1px solid #EAE4D8;
  }}
  .kpi-badge.pos {{ color: #16865B; background: rgba(22, 134, 91, 0.10); border-color: rgba(22, 134, 91, 0.25); }}
  .kpi-badge.neg {{ color: #D9534F; background: rgba(217, 83, 79, 0.10); border-color: rgba(217, 83, 79, 0.25); }}
  .val {{
    color: #252525;
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-variant-numeric: tabular-nums;
    font-size: 21px; font-weight: 700; letter-spacing: -0.02em;
  }}
  .val.pos {{ color: #16865B; }}
  .val.neg {{ color: #D9534F; }}
  .sub {{ color: #77736B; font-size: 11.5px; }}
  @keyframes kpiUp {{
    from {{ opacity: 0; transform: translateY(24px); }}
    to   {{ opacity: 1; transform: translateY(0); }}
  }}
  @media (prefers-reduced-motion: reduce) {{
    .kpi {{ animation: none !important; transition: none !important; }}
  }}
</style></head><body>
  <div class="kpi">
    <div class="top">
      <span class="label">{html_escape(label)}</span>
      {badge_html}
    </div>
    <div class="val {html_escape(tone)}" id="v">{html_escape(initial_text)}</div>
    <div class="sub">{html_escape(sub_text)}</div>
  </div>
  <script>
    (function() {{
      const el = document.getElementById("v");
      const target = {target_value:.6f};
      const prefix = {prefix!r};
      const suffix = {suffix!r};
      const dec = {decimals};
      const signed = {str(signed).lower()};
      const fmt = (n) => {{
        const s = n < 0 ? "−" : (signed && n > 0 ? "+" : "");
        return s + prefix + Math.abs(n).toLocaleString("en-IN", {{
          minimumFractionDigits: dec, maximumFractionDigits: dec
        }}) + suffix;
      }};
      if (window.matchMedia("(prefers-reduced-motion: reduce)").matches || Math.abs(target) < 1e-9) {{
        el.textContent = fmt(target);
        return;
      }}
      const start = performance.now() + {delay_ms};
      const dur = 680;
      const tick = (now) => {{
        const p = Math.max(0, Math.min(1, (now - start) / dur));
        const eased = 1 - Math.pow(1 - p, 3);
        el.textContent = fmt(target * eased);
        if (p < 1) requestAnimationFrame(tick);
        else el.textContent = fmt(target);
      }};
      el.textContent = fmt(0);
      requestAnimationFrame(tick);
    }})();
  </script>
</body></html>"""
    st.iframe(html, height=height, alt=f"{label} animated metric")
