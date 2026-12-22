"""User Profile & Preferences — strict per-user SQLite data ownership."""

from __future__ import annotations

from html import escape as html_escape
import re
from typing import Any

import pandas as pd
import streamlit as st

from services.database import (
    get_user_preferences,
    get_user_report_history,
    get_user_watchlist,
    load_portfolio_state,
    save_user_preferences,
    update_user_email,
)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def render_profile_page(current_user: dict[str, Any]) -> tuple[str | None, bool]:
    """Render authenticated user's profile, preferences, watchlist, portfolio & report history.

    Returns (target_page_to_open | None, sign_out_clicked).
    """
    user_id = int(current_user["id"])
    prefs = get_user_preferences(user_id)
    watchlist = get_user_watchlist(user_id)
    reports = get_user_report_history(user_id, limit=10)
    _, _, holdings = load_portfolio_state()

    st.markdown(
        '<div class="ss-section-header" style="margin-top:0.2rem;">'
        '<div class="ss-section-title">My Profile &amp; Preferences</div>'
        f'<span class="ss-badge ss-badge-green">Role: {html_escape(str(current_user.get("role", "user")).upper())}</span></div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.25, 1.0], gap="medium")
    with left:
        with st.form("profile_prefs_form"):
            st.markdown(f"**Account:** `@{current_user['username']}`")
            disp = st.text_input("Display Name", value=str(prefs.get("display_name") or ""))
            email_val = st.text_input("Email Address", value=str(current_user.get("email") or ""))
            budget_val = st.number_input(
                "Preferred Investment Budget (₹)",
                min_value=0.0,
                value=float(prefs.get("investment_budget", 250000.0)),
                step=10000.0,
                format="%.2f",
            )
            risk_opts = ["Conservative", "Moderate", "Aggressive"]
            cur_risk = str(prefs.get("risk_preference", "Moderate"))
            risk_val = st.selectbox(
                "Risk Preference",
                options=risk_opts,
                index=risk_opts.index(cur_risk) if cur_risk in risk_opts else 1,
            )
            mode_opts = ["Beginner", "Advanced"]
            cur_mode = str(st.session_state.get("experience_mode") or prefs.get("experience_mode", "Beginner"))
            mode_val = st.selectbox(
                "Experience Mode",
                options=mode_opts,
                index=mode_opts.index(cur_mode) if cur_mode in mode_opts else 0,
                help="Beginner Mode adds plain-English explanations, examples, and XAI breakdowns throughout StockScope.",
            )
            saved = st.form_submit_button("Save Preferences", type="primary", width="stretch")

        if saved:
            if email_val.strip() and not _EMAIL_RE.match(email_val.strip()):
                st.error("Please enter a valid email address.")
            else:
                try:
                    save_user_preferences(
                        user_id,
                        display_name=disp,
                        investment_budget=float(budget_val),
                        risk_preference=risk_val,
                        experience_mode=mode_val,
                    )
                    st.session_state["experience_mode"] = mode_val
                    update_user_email(user_id, email_val or None)
                    st.session_state["current_user"]["email"] = email_val.strip().lower() or None
                    st.success("Profile preferences saved to SQLite.")
                except ValueError as exc:
                    st.error(str(exc))

    with right:
        st.markdown(
            f'<div class="ss-bento-card" style="margin-bottom:0.6rem;">'
            f'<div class="ss-kpi-label">Account Snapshot</div>'
            f'<div class="ss-kpi-sub" style="margin-top:0.45rem; font-size:0.88rem; color:#4E4B45; line-height:1.9;">'
            f'Saved Watchlist Stocks: <strong>{len(watchlist)}</strong><br>'
            f'Portfolio Holdings: <strong>{len(holdings)}</strong><br>'
            f'Downloaded PDF Reports: <strong>{len(reports)}</strong><br>'
            f'Risk Profile: <strong>{html_escape(str(prefs.get("risk_preference", "Moderate")))}</strong>'
            f'</div></div>',
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2, gap="small")
        target: str | None = None
        sign_out = False
        with c1:
            if st.button("Open Watchlist", key="prof_open_wl", type="secondary", width="stretch"):
                st.session_state["explore_subtab"] = "My Watchlist"
                target = "select"
        with c2:
            if st.button("Open Portfolio", key="prof_open_pf", type="secondary", width="stretch"):
                target = "portfolio"
        if st.button("Sign Out Securely", key="prof_signout_btn", type="secondary", width="stretch"):
            sign_out = True

    if reports:
        st.markdown("**Your Downloaded PDF Report History**")
        st.dataframe(pd.DataFrame(reports), hide_index=True, width="stretch")

    return target, sign_out
