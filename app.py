"""StockScope — AI-Powered Stock Market Analysis, Forecasting & Recommendation System."""

from __future__ import annotations

import streamlit as st

from services.auth import bootstrap_admin_from_env, is_admin_user
from services.database import init_database
from ui.admin import render_admin_dashboard
from ui.auth_page import render_auth_page
from ui.chatbot import render_floating_chatbot
from ui.comparison import render_comparison_page
from ui.info_pages import (
    render_about_page,
    render_contact_page,
    render_faq_page,
    render_footer,
    render_privacy_page,
    render_terms_page,
)
from ui.ai_insights import render_ai_insights_page
from ui.model_performance import render_model_performance_page
from ui.portfolio import render_portfolio_page
from ui.profile import render_profile_page
from ui.public_home import render_public_landing_page
from ui.steps import (
    STEPS,
    load_company_bundle,
    render_step_footer,
    render_step_forecasting,
    render_step_home,
    render_step_overview,
    render_step_recommendation,
    render_step_risk,
    render_step_select_company,
    render_step_strip,
    render_step_summary,
)
from ui.theme import inject_terminal_theme, render_skeleton_cards
from ui.watchlist import render_watchlist_page

st.set_page_config(
    page_title="StockScope | AI Stock Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

@st.cache_resource(show_spinner=False)
def _bootstrap_runtime() -> bool:
    """Initialize SQLite schema, company seeds, and optional server admin once per process."""
    init_database()
    bootstrap_admin_from_env()
    return True


_bootstrap_runtime()
inject_terminal_theme()

STEP_KEYS = [k for k, _ in STEPS]
STEP_LABELS = dict(STEPS)
INFO_PAGE_LABELS = {
    "about": "About StockScope",
    "contact": "Contact Us",
    "faq": "Help & FAQ",
    "privacy": "Privacy Policy",
    "terms": "Terms & Disclaimer",
}
PUBLIC_PAGES = {"home", "auth"} | set(INFO_PAGE_LABELS)
PROTECTED_PAGES = {
    "select",
    "portfolio",
    "overview",
    "forecast",
    "recommend",
    "profile",
}
LEGACY_ROUTE_ALIASES: dict[str, str] = {
    "watchlist": "select",
    "compare": "select",
    "models": "overview",
}
ALL_VALID_PAGES = PUBLIC_PAGES | PROTECTED_PAGES | set(LEGACY_ROUTE_ALIASES) | {"admin"}

# Initialize session state cleanly
st.session_state.setdefault("active_step", "home")
st.session_state.setdefault("active_ticker", None)
st.session_state.setdefault("hybrid_horizon", 10)
st.session_state.setdefault("current_user", None)
st.session_state.setdefault("auth_mode", "signin")
st.session_state.setdefault("post_login_redirect", None)

# Respect direct URL navigation (?page=...)
qp_page = st.query_params.get("page")
if isinstance(qp_page, str) and qp_page in ALL_VALID_PAGES and not st.session_state.get("_qp_applied"):
    st.session_state["active_step"] = qp_page
    st.session_state["_qp_applied"] = True
    try:
        del st.query_params["page"]
    except Exception:
        pass


def _go(step_key: str, *, default_auth_mode: str = "signin") -> None:
    """Navigate cleanly while enforcing mandatory authentication on protected pages."""
    user = st.session_state.get("current_user")
    if step_key in ("auth", "auth_signin", "auth_signup") and user:
        st.session_state["active_step"] = "home"
    elif step_key == "auth_signin":
        st.session_state["auth_mode"] = "signin"
        st.session_state["active_step"] = "auth"
    elif step_key == "auth_signup":
        st.session_state["auth_mode"] = "signup"
        st.session_state["active_step"] = "auth"
    elif step_key in LEGACY_ROUTE_ALIASES:
        mapped = LEGACY_ROUTE_ALIASES[step_key]
        if not user:
            st.session_state["post_login_redirect"] = mapped
            st.session_state["auth_mode"] = default_auth_mode
            st.session_state["active_step"] = "auth"
        else:
            st.session_state["active_step"] = mapped
    elif step_key in (PROTECTED_PAGES | {"admin"}) and not user:
        st.session_state["post_login_redirect"] = step_key
        st.session_state["auth_mode"] = default_auth_mode
        st.session_state["active_step"] = "auth"
    else:
        st.session_state["active_step"] = step_key
    st.rerun()


current_user = st.session_state["current_user"]
active_step = st.session_state["active_step"]
if active_step in LEGACY_ROUTE_ALIASES:
    active_step = LEGACY_ROUTE_ALIASES[active_step]
    st.session_state["active_step"] = active_step

# Hard server-side auth gate: direct state/URL access to protected routes cannot bypass login.
if active_step in (PROTECTED_PAGES | {"admin"}) and not current_user:
    st.session_state["post_login_redirect"] = active_step
    st.session_state["auth_mode"] = "signin"
    active_step = "auth"
    st.session_state["active_step"] = "auth"
elif active_step == "auth" and current_user:
    # Prevent login page from ever rendering when the user is already authenticated.
    dest = st.session_state.pop("post_login_redirect", None)
    if dest == "admin" and not is_admin_user(current_user):
        active_step = "home"
        st.session_state["access_denied_banner"] = True
    elif dest and dest in ALL_VALID_PAGES and dest != "auth":
        active_step = LEGACY_ROUTE_ALIASES.get(dest, dest)
    else:
        active_step = "home"
    st.session_state["active_step"] = active_step

active_ticker = st.session_state["active_ticker"]
st.session_state["active_step_label"] = (
    "Admin Dashboard"
    if active_step == "admin"
    else "Sign In"
    if active_step == "auth"
    else INFO_PAGE_LABELS.get(active_step, STEP_LABELS.get(active_step, "Home"))
)

# Brand Header + Role-Aware Account Controls
hdr_brand, hdr_account = st.columns([3.0, 1.5], vertical_alignment="center", gap="small")
with hdr_brand:
    pill_html = (
        f'<span class="ss-status-pill"><span class="ss-live-dot"></span>{active_ticker}</span>'
        if (current_user and active_ticker)
        else '<span class="ss-status-pill"><span class="ss-live-dot"></span>4 NSE Stocks · Hybrid AI</span>'
    )
    st.markdown(
        f"""
        <div class="ss-topbar" style="margin-bottom:0.45rem;">
          <div class="ss-brand">
            <div class="ss-logo-badge">SS</div>
            <div>
              <div class="ss-brand-title">StockScope</div>
              <div class="ss-brand-sub">AI Stock Analysis · RF + LSTM Hybrid · Gemini Assistant</div>
            </div>
          </div>
          {pill_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

with hdr_account:
    if current_user:
        a1, a2 = st.columns([1.2, 1.0], gap="small")
        with a1:
            if is_admin_user(current_user):
                if st.button(
                    "Admin" if active_step != "admin" else "Exit Admin",
                    key="hdr_admin_btn",
                    type="primary" if active_step == "admin" else "secondary",
                    width="stretch",
                ):
                    _go("home" if active_step == "admin" else "admin")
            else:
                st.markdown(
                    f'<div class="ss-status-pill" style="width:100%; justify-content:center;">@{current_user["username"]}</div>',
                    unsafe_allow_html=True,
                )
        with a2:
            if st.button("Sign Out", key="hdr_logout_btn", type="secondary", width="stretch"):
                st.session_state["current_user"] = None
                st.session_state["post_login_redirect"] = None
                st.session_state["chat_open"] = False
                _go("home")
    else:
        b1, b2 = st.columns(2, gap="small")
        with b1:
            if st.button("Sign In", key="hdr_signin_btn", type="secondary", width="stretch"):
                _go("auth_signin")
        with b2:
            if st.button("Get Started", key="hdr_signup_btn", type="primary", width="stretch"):
                _go("auth_signup")

# Navigation bar: authenticated users see the 7-item platform nav; visitors keep clean top header
if current_user:
    nav_target = render_step_strip(active_step)
    if nav_target and nav_target != active_step:
        _go(nav_target)


def _ensure_bundle(symbol: str | None):
    if not symbol:
        st.info("Choose a company in **Explore Stocks** first to view its analysis.")
        if st.button("Explore Stocks →", key="jump_to_select", type="primary"):
            _go("select")
        return None
    horizon = int(st.session_state.get("hybrid_horizon", 10))
    loader = st.empty()
    with loader.container():
        st.caption(f"Loading market data & hybrid AI models for {symbol}…")
        render_skeleton_cards(4)
    try:
        bundle = load_company_bundle(symbol, horizon_days=horizon)
    except Exception as exc:
        loader.empty()
        st.error(str(exc))
        return None
    loader.empty()
    return bundle


# Route rendering inside a page-keyed container so every page switch triggers a smooth CSS transition
with st.container(key=f"ss_page_view_{active_step}"):
    if active_step == "auth" and not current_user:
        redirect_target = st.session_state.get("post_login_redirect")
        redirect_label = (
            "Admin Dashboard"
            if redirect_target == "admin"
            else STEP_LABELS.get(redirect_target, None)
            if redirect_target
            else None
        )
        auth_slot = st.empty()
        with auth_slot.container():
            authed_user, back_clicked = render_auth_page(
                default_mode=str(st.session_state.get("auth_mode", "signin")),
                redirect_label=redirect_label,
            )
        if back_clicked:
            st.session_state["post_login_redirect"] = None
            auth_slot.empty()
            _go("home")
        if authed_user:
            st.session_state["current_user"] = authed_user
            dest = st.session_state.pop("post_login_redirect", None)
            if dest == "admin" and not is_admin_user(authed_user):
                st.session_state["active_step"] = "home"
                st.session_state["access_denied_banner"] = True
            elif dest and dest in ALL_VALID_PAGES and dest != "auth":
                st.session_state["active_step"] = LEGACY_ROUTE_ALIASES.get(dest, dest)
            else:
                st.session_state["active_step"] = "home"
            auth_slot.empty()
            st.rerun()
    elif active_step == "admin":
        if not is_admin_user(current_user):
            st.error("Access denied. Administrator privileges are required to view the Admin Dashboard.")
        else:
            render_admin_dashboard(current_user)
    elif active_step in INFO_PAGE_LABELS:
        if active_step == "about":
            render_about_page()
        elif active_step == "contact":
            render_contact_page()
        elif active_step == "faq":
            render_faq_page()
        elif active_step == "privacy":
            render_privacy_page()
        elif active_step == "terms":
            render_terms_page()
    elif active_step == "home" and not current_user:
        pub_action = render_public_landing_page()
        if pub_action:
            _go(pub_action)
    else:
        if st.session_state.pop("access_denied_banner", False):
            st.error("Access denied. Administrator privileges are required to access the Admin Dashboard.")

        idx = STEP_KEYS.index(active_step)
        prev_step = STEPS[idx - 1] if idx > 0 else None
        next_step = STEPS[idx + 1] if idx < len(STEPS) - 1 else None

        if active_step == "home":
            go_step, open_chat = render_step_home()
            if open_chat:
                st.session_state["chat_open"] = True
                st.rerun()
            if go_step:
                _go(go_step)
        elif active_step == "select":
            tab_companies, tab_watchlist, tab_compare = st.tabs(
                ["Supported Companies", "My Watchlist", "Stock Comparison"]
            )
            with tab_companies:
                chosen = render_step_select_company()
                if chosen:
                    st.session_state["active_ticker"] = chosen
                    _go("overview")
            with tab_watchlist:
                chosen_wl = render_watchlist_page(current_user)
                if chosen_wl:
                    st.session_state["active_ticker"] = chosen_wl
                    _go("overview")
            with tab_compare:
                render_comparison_page()
        elif active_step == "portfolio":
            render_portfolio_page()
        elif active_step == "profile":
            prof_target, prof_logout = render_profile_page(current_user)
            if prof_logout:
                st.session_state["current_user"] = None
                st.session_state["post_login_redirect"] = None
                st.session_state["chat_open"] = False
                _go("home")
            elif prof_target:
                _go(prof_target)
        elif active_step == "overview":
            bundle = _ensure_bundle(active_ticker)
            tab_hist_risk, tab_forecast_fund, tab_models = st.tabs(
                ["Overview & Risk", "Forecasts & Fundamentals", "Model Performance"]
            )
            with tab_hist_risk:
                if bundle:
                    render_step_overview(bundle)
                    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
                    render_step_risk(bundle)
            with tab_forecast_fund:
                if bundle:
                    render_step_forecasting(bundle)
            with tab_models:
                render_model_performance_page()
        elif active_step == "forecast":
            bundle = _ensure_bundle(active_ticker) if active_ticker else None
            render_ai_insights_page(bundle)
        elif active_step == "recommend":
            bundle = _ensure_bundle(active_ticker)
            if bundle:
                render_step_recommendation(bundle)
                render_step_summary(bundle)

        footer_target = render_step_footer(prev_step, next_step)
        if footer_target:
            _go(footer_target)

footer_link = render_footer()
if footer_link:
    _go(footer_link)

# Floating Gemini AI Chatbot (public-safe demo on public pages; full grounded context when signed in)
render_floating_chatbot(public_mode=not bool(current_user))
