"""Self-contained animated hero showcase for StockScope Home (real SQLite data).

Uses a lightweight, zero-dependency st.iframe so real JavaScript powers:
- Slow-moving emerald gradient orbs
- Smooth headline reveal & subtle glowing accent words
- Orbital rings & floating AI nodes around the StockScope emblem
- Mouse-follow spotlight glow on glassmorphic feature cards
- Stroke-draw SVG chart using REAL historical closing prices from stockscope.db
"""

from __future__ import annotations

from html import escape as html_escape

import pandas as pd
import streamlit as st


def render_public_hero_showcase(
    *,
    greeting: str,
    symbol: str,
    ohlcv_df: pd.DataFrame | None,
    height: int = 330,
) -> None:
    """Render the interactive animated hero with real historical closing prices."""
    # Build real SVG polyline from latest 60 sessions in SQLite (no fake points).
    has_chart = ohlcv_df is not None and len(ohlcv_df) >= 10
    if has_chart:
        assert ohlcv_df is not None
        tail = ohlcv_df["Close"].tail(60)
        vals = [float(v) for v in tail.values]
        first_dt = pd.Timestamp(tail.index[0]).strftime("%b %d, %Y")
        last_dt = pd.Timestamp(tail.index[-1]).strftime("%b %d, %Y")
        last_close = vals[-1]
        pct = ((vals[-1] / vals[0]) - 1.0) * 100.0 if vals[0] else 0.0
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or 1.0
        w, h = 280.0, 92.0
        pts = [
            (
                (i / (len(vals) - 1)) * w,
                h - 10.0 - ((v - lo) / span) * (h - 20.0),
            )
            for i, v in enumerate(vals)
        ]
        line_d = " ".join(
            (f"M {x:.1f} {y:.1f}" if i == 0 else f"L {x:.1f} {y:.1f}")
            for i, (x, y) in enumerate(pts)
        )
        area_d = f"{line_d} L {w:.1f} {h:.1f} L 0 {h:.1f} Z"
        tone_color = "#16865B" if pct >= 0 else "#D9534F"
        chart_meta = f"{html_escape(symbol)} · {first_dt} – {last_dt}"
        chart_price = f"₹{last_close:,.2f}"
        chart_pct = f"{pct:+.2f}% (60D)"
    else:
        line_d = ""
        area_d = ""
        tone_color = "#16865B"
        chart_meta = "No cached history"
        chart_price = "—"
        chart_pct = "—"

    safe_greeting = html_escape(greeting)
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; background: transparent; color: #252525;
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  }}
  .hero {{
    position: relative;
    overflow: hidden;
    border-radius: 20px;
    border: 1px solid #EAE4D8;
    background: linear-gradient(135deg, #FFFFFF 0%, #FAF9F6 55%, #F6F1E5 100%);
    padding: 24px 26px 20px;
    height: {height - 4}px;
    box-shadow: 0 10px 32px rgba(37, 37, 37, 0.06);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  /* 1. Slow-moving champagne-gold ambient orbs */
  .orb {{
    position: absolute; border-radius: 50%; filter: blur(60px); pointer-events: none; z-index: 0;
  }}
  .orb-1 {{
    width: 240px; height: 240px; top: -70px; right: 18%;
    background: radial-gradient(circle, rgba(216, 193, 138, 0.36), transparent 70%);
    animation: drift1 14s ease-in-out infinite alternate;
  }}
  .orb-2 {{
    width: 200px; height: 200px; bottom: -80px; left: 8%;
    background: radial-gradient(circle, rgba(197, 162, 83, 0.22), transparent 70%);
    animation: drift2 18s ease-in-out infinite alternate;
  }}
  @keyframes drift1 {{
    0%   {{ transform: translate(0, 0) scale(1); }}
    100% {{ transform: translate(34px, 22px) scale(1.12); }}
  }}
  @keyframes drift2 {{
    0%   {{ transform: translate(0, 0) scale(1); }}
    100% {{ transform: translate(28px, -18px) scale(1.08); }}
  }}

  .top-row {{
    position: relative; z-index: 1;
    display: grid; grid-template-columns: minmax(0, 1.45fr) minmax(260px, 0.95fr);
    gap: 20px; align-items: center;
  }}
  .eyebrow {{
    display: inline-flex; align-items: center; gap: 7px;
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 11px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
    color: #9E7D34; margin-bottom: 10px;
    animation: revealUp 560ms cubic-bezier(0.22,1,0.36,1) both;
  }}
  .dot {{
    width: 7px; height: 7px; border-radius: 50%; background: #C5A253;
    box-shadow: 0 0 8px rgba(197, 162, 83, 0.65);
  }}
  /* 2. Smooth headline reveal */
  h1 {{
    margin: 0 0 8px;
    color: #252525;
    font-size: 27px; line-height: 1.18; letter-spacing: -0.03em; font-weight: 700;
    animation: revealUp 680ms cubic-bezier(0.22,1,0.36,1) 60ms both;
  }}
  /* 3. Subtle champagne-gold highlight on key words */
  .glow-word {{
    color: #A88435;
    animation: textGlow 4.2s ease-in-out infinite;
  }}
  @keyframes textGlow {{
    0%, 100% {{ text-shadow: 0 0 6px rgba(197, 162, 83, 0.16); }}
    50%      {{ text-shadow: 0 0 16px rgba(197, 162, 83, 0.35); }}
  }}
  .sub {{
    margin: 0; color: #77736B; font-size: 13.5px; line-height: 1.55; max-width: 540px;
    animation: revealUp 720ms cubic-bezier(0.22,1,0.36,1) 140ms both;
  }}
  @keyframes revealUp {{
    from {{ opacity: 0; transform: translateY(18px); }}
    to   {{ opacity: 1; transform: translateY(0); }}
  }}

  /* Right panel: Real animated chart + orbital AI ring */
  .visual-card {{
    position: relative;
    border-radius: 16px;
    padding: 14px 16px 12px;
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid #EAE4D8;
    box-shadow: 0 6px 20px rgba(37, 37, 37, 0.05);
    animation: revealUp 720ms cubic-bezier(0.22,1,0.36,1) 180ms both;
  }}
  .orbit-wrap {{
    position: absolute; top: -18px; right: -18px; width: 64px; height: 64px; pointer-events: none;
  }}
  .ring {{
    position: absolute; inset: 0; border-radius: 50%;
    border: 1px dashed rgba(197, 162, 83, 0.55);
    animation: spin 16s linear infinite;
  }}
  .ring::after {{
    content: ""; position: absolute; top: -3px; left: 50%; width: 6px; height: 6px;
    border-radius: 50%; background: #C5A253; box-shadow: 0 0 8px rgba(197, 162, 83, 0.7);
  }}
  .ring-core {{
    position: absolute; inset: 17px; border-radius: 50%;
    display: grid; place-items: center;
    background: linear-gradient(135deg, #FAF5E8, #F2E5C6);
    border: 1px solid #D8C18A;
    color: #9E7D34; font-size: 12px; font-weight: 700;
  }}
  @keyframes spin {{ to {{ transform: rotate(360deg); }} }}

  .v-head {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px; padding-right: 32px; }}
  .v-price {{ font-family: "JetBrains Mono", monospace; font-size: 18px; font-weight: 700; color: #252525; }}
  .v-pct {{ font-family: "JetBrains Mono", monospace; font-size: 11px; font-weight: 600; color: {tone_color}; }}
  .v-meta {{ font-size: 10.5px; color: #77736B; margin-top: 2px; }}
  .line-draw {{
    stroke-dasharray: 900; stroke-dashoffset: 900;
    animation: draw 1.6s cubic-bezier(0.22, 1, 0.36, 1) 250ms forwards;
  }}
  @keyframes draw {{ to {{ stroke-dashoffset: 0; }} }}
  .area-fade {{ opacity: 0; animation: fadeIn 900ms ease 600ms forwards; }}
  @keyframes fadeIn {{ to {{ opacity: 1; }} }}

  /* 4. Mouse-follow spotlight glassmorphic feature chips */
  .spot-row {{
    position: relative; z-index: 1;
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px;
  }}
  .spot-card {{
    position: relative; overflow: hidden;
    border-radius: 13px; padding: 10px 12px;
    background: rgba(255, 255, 255, 0.90);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid #EAE4D8;
    transition: border-color 220ms ease, transform 220ms ease, box-shadow 220ms ease;
    animation: revealUp 680ms cubic-bezier(0.22,1,0.36,1) 220ms both;
  }}
  .spot-card:hover {{
    border-color: #C5A253;
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(197, 162, 83, 0.12);
  }}
  .spot-card::before {{
    content: ""; position: absolute; inset: 0; pointer-events: none; opacity: 0;
    background: radial-gradient(220px circle at var(--mx, 50%) var(--my, 50%), rgba(216, 193, 138, 0.24), transparent 65%);
    transition: opacity 220ms ease;
  }}
  .spot-card:hover::before {{ opacity: 1; }}
  .spot-title {{ font-size: 12px; font-weight: 600; color: #252525; margin-bottom: 2px; position: relative; }}
  .spot-desc {{ font-size: 11px; color: #77736B; position: relative; }}

  @media (max-width: 720px) {{
    .top-row {{ grid-template-columns: 1fr; }}
    .spot-row {{ grid-template-columns: 1fr; }}
    .visual-card {{ display: none; }}
  }}
  @media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{ animation: none !important; transition: none !important; }}
    .line-draw {{ stroke-dashoffset: 0; }}
    .area-fade {{ opacity: 1; }}
  }}
</style></head><body>
  <section class="hero">
    <div class="orb orb-1"></div>
    <div class="orb orb-2"></div>

    <div class="top-row">
      <div>
        <div class="eyebrow"><span class="dot"></span>AI Equity Research Platform</div>
        <h1>{safe_greeting} — Clarity with <span class="glow-word">Hybrid AI</span> &amp; <span class="glow-word">Gemini</span></h1>
        <p class="sub">
          Explore real market history, collaborative Random Forest + LSTM forecasts,
          fundamental financial health, and transparent investment decision support in one refined workspace.
        </p>
      </div>

      <div class="visual-card">
        <div class="orbit-wrap" aria-hidden="true">
          <div class="ring"></div>
          <div class="ring-core">AI</div>
        </div>
        <div class="v-head">
          <span class="v-price">{chart_price}</span>
          <span class="v-pct">{chart_pct}</span>
        </div>
        <svg viewBox="0 0 280 92" width="100%" height="92" preserveAspectRatio="none" aria-label="Recent 60-session price trend">
          <defs>
            <linearGradient id="gArea" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="{tone_color}" stop-opacity="0.28"/>
              <stop offset="100%" stop-color="{tone_color}" stop-opacity="0"/>
            </linearGradient>
          </defs>
          {f'<path class="area-fade" d="{area_d}" fill="url(#gArea)"/>' if has_chart else ''}
          {f'<path class="line-draw" d="{line_d}" fill="none" stroke="{tone_color}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>' if has_chart else ''}
        </svg>
        <div class="v-meta">{chart_meta} · Actual NSE Close</div>
      </div>
    </div>

    <div class="spot-row">
      <div class="spot-card">
        <div class="spot-title">◎ Collaborative Models</div>
        <div class="spot-desc">Random Forest + LSTM weighted on untouched validation error.</div>
      </div>
      <div class="spot-card">
        <div class="spot-title">◈ Real Fundamentals</div>
        <div class="spot-desc">Annual revenue, profit, margins, debt, ROE &amp; cash flow cached in SQLite.</div>
      </div>
      <div class="spot-card">
        <div class="spot-title">✦ Live Gemini Assistant</div>
        <div class="spot-desc">Grounded Q&amp;A across prices, forecasts, risk &amp; your saved portfolio.</div>
      </div>
    </div>
  </section>
  <script>
    document.querySelectorAll('.spot-card').forEach(card => {{
      card.addEventListener('pointermove', (e) => {{
        const r = card.getBoundingClientRect();
        card.style.setProperty('--mx', (e.clientX - r.left) + 'px');
        card.style.setProperty('--my', (e.clientY - r.top) + 'px');
      }});
    }});
  </script>
</body></html>"""
    st.iframe(html, height=height, alt="StockScope animated hero showcase")
