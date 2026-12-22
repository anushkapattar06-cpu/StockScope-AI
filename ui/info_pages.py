"""Supporting pages (About, Contact, FAQ, Privacy, Terms) and site footer."""

from __future__ import annotations

import re

import streamlit as st

from services.database import log_system_event, save_contact_message

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def render_about_page() -> None:
    st.markdown(
        '<div class="ss-search-hero" style="padding:1.6rem 1.8rem;">'
        '<div class="ss-eyebrow">● About StockScope</div>'
        '<h1 style="font-size:1.55rem; margin:0 0 0.45rem;">AI-Powered Stock Market Analysis, Forecasting &amp; Decision Support</h1>'
        '<p class="ss-hero-sub" style="font-size:0.94rem; max-width:740px;">'
        'StockScope is a beginner-friendly financial research platform built as a college CSE mini-project. '
        'It brings historical market data, collaborative machine learning forecasts, financial health checks, '
        'risk insights, portfolio tracking, and a live Gemini AI assistant into one clean workspace.'
        '</p></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="ss-section-header"><div class="ss-section-title">Project Workflow</div>'
        '<span class="ss-badge ss-badge-green">End-to-End Pipeline</span></div>',
        unsafe_allow_html=True,
    )
    steps = [
        ("Historical Market Data", "5 years of adjusted daily prices from Yahoo Finance."),
        ("Data Processing", "Cleaning, sorting, technical indicators & stationarity features."),
        ("Random Forest + LSTM", "Two independent models trained chronologically without leakage."),
        ("Hybrid Forecast", "Validation-based inverse-RMSE weights blend both predictions."),
        ("Risk Analysis", "Realized volatility bands and maximum historical drawdown."),
        ("Investment Recommendation", "Transparent BUY / HOLD / SELL decision support with reasons."),
    ]
    cols = st.columns(3, gap="small")
    for idx, (title, desc) in enumerate(steps):
        with cols[idx % 3]:
            st.markdown(
                f'<div class="ss-bento-card ss-delay-{idx % 4}" style="min-height:112px; margin-bottom:0.55rem;">'
                f'<div class="ss-company-name" style="color:#9E7D34;">{title}</div>'
                f'<div class="ss-company-sector">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(
            '<div class="ss-bento-card">'
            '<div class="ss-kpi-label">Supported Companies</div>'
            '<ul style="margin:0.45rem 0 0 1.1rem; color:#4E4B45; line-height:1.8;">'
            '<li><strong>Reliance Industries</strong> (<code>RELIANCE.NS</code>)</li>'
            '<li><strong>Tata Consultancy Services</strong> (<code>TCS.NS</code>)</li>'
            '<li><strong>Infosys</strong> (<code>INFY.NS</code>)</li>'
            '<li><strong>Bajaj Finance</strong> (<code>BAJFINANCE.NS</code>)</li>'
            '</ul></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="ss-bento-card">'
            '<div class="ss-kpi-label">Technologies Used</div>'
            '<ul style="margin:0.45rem 0 0 1.1rem; color:#4E4B45; line-height:1.7;">'
            '<li>Python &amp; Streamlit (application &amp; UI)</li>'
            '<li>SQLite (users, prices, forecasts, portfolio, logs, enquiries)</li>'
            '<li>Random Forest (scikit-learn) &amp; LSTM (TensorFlow / Keras)</li>'
            '<li>Gemini API (live AI investment assistant)</li>'
            '<li>Plotly (interactive charts) &amp; Yahoo Finance data</li>'
            '</ul></div>',
            unsafe_allow_html=True,
        )

    st.info(
        "Important note: All forecasts and recommendations produced by StockScope are model-based "
        "estimates for educational decision support — never guaranteed market outcomes or financial advice."
    )


def render_contact_page() -> None:
    st.markdown(
        '<div class="ss-section-header" style="margin-top:0.2rem;">'
        '<div class="ss-section-title">Contact Us</div>'
        '<span class="ss-badge ss-badge-muted">Saved to SQLite</span></div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Have feedback, a bug report, or a question about StockScope? Submit an enquiry below. "
        "Messages are stored securely in SQLite for administrator review (email delivery is not configured)."
    )

    left, right = st.columns([1.6, 1.0], gap="large")
    with left:
        with st.form("contact_enquiry_form", clear_on_submit=True):
            name = st.text_input("Full Name", placeholder="Enter your name")
            email = st.text_input("Email Address", placeholder="you@example.com")
            subject = st.text_input("Subject", placeholder="How can we help?")
            message = st.text_area("Message", placeholder="Write your message here...", height=130)
            submitted = st.form_submit_button("Submit Enquiry", type="primary", width="stretch")

        if submitted:
            errors = []
            if len(name.strip()) < 2:
                errors.append("Please enter your name (at least 2 characters).")
            if not _EMAIL_RE.match(email.strip()):
                errors.append("Please enter a valid email address.")
            if len(subject.strip()) < 3:
                errors.append("Please enter a subject (at least 3 characters).")
            if len(message.strip()) < 10:
                errors.append("Please enter a message (at least 10 characters).")

            if errors:
                for err in errors:
                    st.error(err)
            else:
                try:
                    msg_id = save_contact_message(name, email, subject, message)
                    log_system_event("INFO", "contact", f"New contact enquiry #{msg_id} received.")
                    st.success(
                        f"Enquiry #{msg_id} saved successfully with status **New**. "
                        "An authorized administrator can review it in the Admin Dashboard. "
                        "(No email was sent because email delivery is not configured.)"
                    )
                except Exception as exc:
                    st.error(f"Could not save your enquiry: {exc}")

    with right:
        st.markdown(
            '<div class="ss-bento-card">'
            '<div class="ss-kpi-label">Contact Information (Placeholders)</div>'
            '<p style="color:#4E4B45; font-size:0.88rem; line-height:1.8; margin:0.4rem 0 0;">'
            '<strong>Email:</strong> <em>[To be provided]</em><br>'
            '<strong>Phone:</strong> <em>[To be provided]</em><br>'
            '<strong>Location:</strong> <em>[To be provided]</em>'
            '</p>'
            '<div class="ss-kpi-sub" style="margin-top:0.75rem;">'
            'Submitted messages are private and visible only to authenticated administrators.'
            '</div></div>',
            unsafe_allow_html=True,
        )


def render_faq_page() -> None:
    st.markdown(
        '<div class="ss-section-header" style="margin-top:0.2rem;">'
        '<div class="ss-section-title">Help &amp; Frequently Asked Questions</div>'
        '<span class="ss-badge ss-badge-green">Beginner Guide</span></div>',
        unsafe_allow_html=True,
    )
    faqs = [
        ("1. What is StockScope?", "StockScope is an AI-powered stock market analysis, forecasting, and investment decision-support platform designed to make historical prices, ML predictions, fundamentals, and risk easier for beginners to understand."),
        ("2. How does stock price forecasting work?", "StockScope trains on 5 years of historical daily market data using a strict chronological split (70% train, 15% validation, 15% untouched test) so future data never leaks into training."),
        ("3. What is Random Forest?", "Random Forest is a machine learning ensemble of many decision trees that looks at technical indicators (recent returns, moving averages, RSI, MACD, volatility) to estimate the next price move."),
        ("4. What is LSTM?", "LSTM (Long Short-Term Memory) is a recurrent neural network built for time-series sequences. It reads the past 60 closing prices in order to capture sequential patterns."),
        ("5. Why does StockScope combine Random Forest and LSTM?", "The two models look at the market differently — indicators vs. price sequences. Combining them with validation-based inverse-RMSE weights balances both strengths without arbitrary guesswork."),
        ("6. What does BUY, HOLD and SELL mean?", "They are educational decision-support labels combining the hybrid forecast's expected move, momentum indicators (RSI/MACD), and realized volatility risk. BUY signals favorable projected upside without high volatility; SELL signals projected downside; HOLD signals neutral or higher-risk conditions."),
        ("7. How reliable are AI predictions?", "Stock markets are affected by unpredictable news, earnings, and economic shocks. Forecasts show historical-pattern estimates along with honest MAE, RMSE, and R² test metrics — they are never guaranteed."),
        ("8. What is the purpose of the Gemini chatbot?", "The floating StockScope AI assistant uses the Gemini API grounded with real company financials, forecasts, risk metrics, and your portfolio so you can ask questions in plain English."),
        ("9. How do I add stocks to My Portfolio?", "Open **My Portfolio** in the top navigation, choose a company, enter the number of shares and purchase price, and click **Add Holding**. It saves automatically to the local SQLite database."),
        ("10. How is profit or loss calculated?", "Unrealized P&L = (Current Available Price − Purchase Price) × Shares Held. Percentage return = (Unrealized P&L ÷ Total Invested Amount) × 100."),
        ("11. Where does the financial data come from?", "Historical daily OHLCV prices and annual company financial statements are retrieved from Yahoo Finance via `yfinance` and cached locally in SQLite with reporting dates shown clearly."),
        ("12. Can I rely entirely on AI investment recommendations?", "No. Always treat StockScope outputs as educational decision support, review risks and fundamentals yourself, and consider consulting a qualified financial advisor before investing real money."),
    ]
    for q, a in faqs:
        with st.expander(q):
            st.markdown(a)


def render_privacy_page() -> None:
    st.markdown(
        '<div class="ss-section-header" style="margin-top:0.2rem;">'
        '<div class="ss-section-title">Privacy Policy</div>'
        '<span class="ss-badge ss-badge-muted">Transparent Local Storage</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="ss-bento-card" style="line-height:1.7; color:#4E4B45;">'
        '<h4 style="margin-top:0;">Information Collected</h4>'
        '<p>If you create an account, StockScope stores your username, optional email, role, and a salted <code>scrypt</code> password hash. '
        'If you use My Portfolio, your entered holdings, budget, and risk profile are saved locally. '
        'If you submit the Contact Us form, your name, email, subject, and message are stored for admin review.</p>'
        '<h4>How Data Is Stored</h4>'
        '<p>All application records are stored in a local SQLite database file (<code>stockscope.db</code>) on the host machine running this app. '
        'API keys and initial admin bootstrap credentials are read strictly server-side from environment variables or Streamlit secrets.</p>'
        '<h4>Financial &amp; AI Data Usage</h4>'
        '<p>Market prices and company fundamentals come from Yahoo Finance (<code>yfinance</code>). '
        'When you send a message to the StockScope AI chatbot with Gemini enabled, relevant stock, forecast, risk, and portfolio context is sent to Google\'s Gemini API to generate your response.</p>'
        '<h4>Security Scope</h4>'
        '<p>StockScope follows practical student-project security practices (salted password hashing, constant-time verification, role-based access checks, no hardcoded secrets). '
        'It does not hold external security certifications, regulatory approvals, or enterprise compliance guarantees.</p>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_terms_page() -> None:
    st.markdown(
        '<div class="ss-section-header" style="margin-top:0.2rem;">'
        '<div class="ss-section-title">Terms &amp; Investment Disclaimer</div>'
        '<span class="ss-badge ss-badge-amber">Educational Prototype</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="ss-bento-card" style="line-height:1.7; color:#4E4B45;">'
        '<h4 style="margin-top:0;">Educational Use Only</h4>'
        '<p>StockScope is an academic CSE mini-project built for learning and demonstration. '
        'Nothing displayed on this platform constitutes registered financial, legal, tax, or investment advice.</p>'
        '<h4>Limitations of AI Forecasts</h4>'
        '<p>Random Forest, LSTM, hybrid ensemble outputs, and Gemini AI explanations rely solely on available historical prices and reported statements. '
        'They cannot foresee breaking news, earnings surprises, policy shifts, or market crashes.</p>'
        '<h4>Investment Risk</h4>'
        '<p>All equity investments carry risk of partial or total loss of capital. Past performance and model backtest metrics (MAE, RMSE, R²) do not guarantee future results.</p>'
        '<h4>Data Availability</h4>'
        '<p>Market quotes and financial statements reflect the latest available dates provided by Yahoo Finance and are not live real-time exchange feeds.</p>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_footer() -> str | None:
    """Render polished 2026 footer with direct links to supporting pages."""
    st.markdown(
        '<div style="border-top:1px solid rgba(148,163,184,0.14); margin-top:2rem; padding-top:1.1rem;">'
        '<div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.75rem; margin-bottom:0.75rem;">'
        '<div style="display:flex; align-items:center; gap:0.65rem;">'
        '<div class="ss-logo-badge" style="width:28px; height:28px; font-size:0.78rem;">SS</div>'
        '<div><strong style="color:#252525; font-size:0.9rem;">StockScope</strong>'
        '<span style="color:#77736B; font-size:0.8rem;"> · AI-powered stock analysis, forecasting &amp; decision support</span></div>'
        '</div>'
        '<span style="color:#64748B; font-size:0.78rem;">© 2026 StockScope · Educational prototype only</span>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    links = [
        ("about", "About StockScope"),
        ("contact", "Contact Us"),
        ("faq", "Help & FAQ"),
        ("privacy", "Privacy Policy"),
        ("terms", "Terms & Disclaimer"),
    ]
    cols = st.columns(len(links), gap="small")
    clicked = None
    for col, (page_key, label) in zip(cols, links):
        with col:
            if st.button(label, key=f"footer_link_{page_key}", type="secondary", width="stretch"):
                clicked = page_key
    return clicked
