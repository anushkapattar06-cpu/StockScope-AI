"""Modern full-page Sign In / Sign Up screen using the existing SQLite auth service."""

from __future__ import annotations

from html import escape as html_escape
import re
from typing import Any

import streamlit as st

from services.auth import authenticate_user, register_user
from services.database import count_admins

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def render_auth_page(
    *,
    default_mode: str = "signin",
    redirect_label: str | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Render the StockScope Sign In / Sign Up interface.

    Returns (authenticated_user_dict | None, back_to_home_clicked).
    """
    _, center, _ = st.columns([0.85, 1.5, 0.85])
    authenticated: dict[str, Any] | None = None
    back_home = False

    with center:
        subtitle = (
            f"Sign in to continue to <strong>{html_escape(redirect_label)}</strong>."
            if redirect_label
            else "Access your StockScope dashboard, AI forecasts, portfolio, and Gemini assistant."
        )
        st.markdown(
            f'<div class="ss-auth-card" style="max-width:100%; margin:0.6rem 0 0.8rem;">'
            f'<div class="ss-eyebrow" style="margin-bottom:0.45rem;">● Secure Account Access</div>'
            f'<h2 style="margin:0 0 0.35rem; font-size:1.45rem;">Welcome to StockScope</h2>'
            f'<p style="margin:0; color:#94A3B8; font-size:0.9rem;">{subtitle}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Preserve tab selection cleanly
        mode_labels = ["Sign In", "Sign Up"]
        initial_idx = 1 if default_mode == "signup" else 0
        chosen_mode = st.segmented_control(
            "Authentication mode",
            options=mode_labels,
            default=mode_labels[initial_idx],
            key="auth_page_mode_toggle",
            label_visibility="collapsed",
        ) or mode_labels[initial_idx]

        show_pw = st.toggle(
            "Show password",
            value=False,
            key="auth_show_password",
            help="Toggle password visibility while typing.",
        )
        pw_type = "default" if show_pw else "password"

        if chosen_mode == "Sign In":
            with st.form("auth_signin_form"):
                identifier = st.text_input(
                    "Email or Username",
                    placeholder="you@example.com or username",
                    key="auth_in_identifier",
                )
                password = st.text_input(
                    "Password",
                    type=pw_type,
                    placeholder="Enter your password",
                    key="auth_in_password",
                )
                submit_in = st.form_submit_button("Sign In →", type="primary", width="stretch")

            if submit_in:
                if not identifier.strip() or not password:
                    st.error("Please enter both your email/username and password.")
                else:
                    found = authenticate_user(identifier, password)
                    if found:
                        st.success(f"Signed in as **{found['username']}**! Redirecting…")
                        authenticated = found
                    else:
                        st.error("Invalid email/username or password, or your account is disabled.")

            if count_admins() == 0:
                st.caption(
                    "No admin account configured yet. Set `STOCKSCOPE_ADMIN_USERNAME` and "
                    "`STOCKSCOPE_ADMIN_PASSWORD` in your environment or `.streamlit/secrets.toml` `[admin]`."
                )
        else:
            with st.form("auth_signup_form"):
                rg_user = st.text_input(
                    "Username",
                    placeholder="Choose a username (3+ chars, no spaces)",
                    key="auth_up_username",
                )
                rg_email = st.text_input(
                    "Email Address",
                    placeholder="you@example.com",
                    key="auth_up_email",
                )
                rg_pass = st.text_input(
                    "Password",
                    type=pw_type,
                    placeholder="At least 8 characters",
                    key="auth_up_password",
                )
                rg_confirm = st.text_input(
                    "Confirm Password",
                    type=pw_type,
                    placeholder="Re-enter your password",
                    key="auth_up_confirm",
                )
                submit_up = st.form_submit_button("Create Account →", type="primary", width="stretch")

            if submit_up:
                errors: list[str] = []
                if len(rg_user.strip()) < 3 or " " in rg_user.strip():
                    errors.append("Username must be at least 3 characters with no spaces.")
                if not _EMAIL_RE.match(rg_email.strip()):
                    errors.append("Please enter a valid email address.")
                if len(rg_pass) < 8:
                    errors.append("Password must be at least 8 characters long.")
                if rg_pass != rg_confirm:
                    errors.append("Passwords do not match.")

                if errors:
                    for err in errors:
                        st.error(err)
                else:
                    try:
                        created = register_user(rg_user, rg_pass, email=rg_email)
                        st.success("Account created successfully! Redirecting to your dashboard…")
                        authenticated = created
                    except ValueError as exc:
                        st.error(str(exc))

        st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
        if st.button("← Back to Homepage", key="auth_back_home_btn", type="secondary", width="stretch"):
            back_home = True

    return authenticated, back_home
