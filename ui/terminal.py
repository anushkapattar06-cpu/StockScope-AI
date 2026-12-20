"""Company Dashboard: live quote strip, interactive charts, and automatic AI analysis."""

from __future__ import annotations

from datetime import date, timedelta
from html import escape as html_escape

import pandas as pd
import streamlit as st

from risk_model import RISK_CATEGORIES
from services.analysis_pipeline import (
    TIMEFRAME_OPTIONS,
    BaseMarketStage,
    DecisionSupportSummary,
    TickerLSTMAnalysis,
    TickerRFRiskAnalysis,
    build_decision_support,
    load_base_market_stage,
    run_ticker_lstm_stage,
    run_ticker_rf_risk_stage,
    slice_timeframe,
)
from ui.charts import (
    build_confusion_matrix_heatmap,
    build_drawdown_chart,
    build_feature_importance_chart,
    build_lstm_holdout_chart,
    build_lstm_projection_chart,
    build_macd_chart,
    build_price_volume_chart,
    build_return_histogram,
    build_rsi_chart,
    build_technical_overlay_chart,
)


def _format_volume(volume: float) -> str:
    if volume >= 1_000_000_000:
        return f"{volume / 1_000_000_000:.2f}B"
    if volume >= 1_000_000:
        return f"{volume / 1_000_000:.2f}M"
    if volume >= 1_000:
        return f"{volume / 1_000:.1f}K"
    return f"{volume:,.0f}"


def _section_header(title: str, badge_text: str, badge_tone: str = "muted") -> None:
    st.markdown(
        f"""
        <div class="ss-section-header">
          <div class="ss-section-title">{html_escape(title)}</div>
          <span class="ss-badge ss-badge-{html_escape(badge_tone)}">{html_escape(badge_text)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _unavailable_panel(title: str, reason: str) -> None:
    st.markdown(
        f"""
        <div class="ss-unavailable-box">
          <div style="color:#F59E0B; font-weight:650; margin-bottom:0.25rem;">
            {html_escape(title)} · Unavailable
          </div>
          <div>{html_escape(reason)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_quote_header(base: BaseMarketStage) -> tuple[int, int, int]:
    quote = base.quote
    pos_class = "pos" if quote.day_change >= 0 else "neg"
    arrow = "▲" if quote.day_change >= 0 else "▼"

    top_left, top_right = st.columns([4.2, 1.1], vertical_alignment="center")
    with top_left:
        st.markdown(
            f"""
            <div class="ss-quote-strip">
              <div>
                <div class="ss-quote-symbol">
                  {html_escape(quote.symbol)} · {html_escape(base.profile.exchange)} · {html_escape(base.profile.sector)}
                </div>
                <div class="ss-quote-name">{html_escape(quote.company_name)}</div>
                <div style="color:#8B9BB4; font-size:0.76rem; margin-top:0.2rem;">
                  Latest close as of {quote.as_of_date} · {quote.session_count:,} trading sessions cached
                </div>
              </div>
              <div style="text-align:right;">
                <div class="ss-quote-price">{html_escape(quote.currency)}{quote.latest_close:,.2f}</div>
                <div style="margin-top:0.35rem;">
                  <span class="ss-delta-pill {pos_class}">
                    {arrow} {quote.day_change:+.2f} ({quote.day_change_pct:+.2f}%)
                  </span>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with top_right:
        with st.popover("Model Settings", width="stretch"):
            horizon = st.slider(
                "Forecast horizon (days)",
                min_value=5,
                max_value=60,
                value=int(st.session_state.get("cfg_horizon", 30)),
                key="cfg_horizon_widget",
            )
            lookback = st.slider(
                "LSTM lookback (days)",
                min_value=20,
                max_value=120,
                value=int(st.session_state.get("cfg_lookback", 60)),
                key="cfg_lookback_widget",
            )
            epochs = st.slider(
                "LSTM training epochs",
                min_value=5,
                max_value=40,
                value=int(st.session_state.get("cfg_epochs", 15)),
                key="cfg_epochs_widget",
            )
            st.session_state["cfg_horizon"] = horizon
            st.session_state["cfg_lookback"] = lookback
            st.session_state["cfg_epochs"] = epochs
            st.caption("Cached per parameter set; does not retrain on filter changes.")

    st.markdown(
        f"""
        <div class="ss-kpi-grid">
          <div class="ss-kpi-cell">
            <div class="ss-kpi-label">Open Price</div>
            <div class="ss-kpi-val">{html_escape(quote.currency)}{quote.open_price:,.2f}</div>
            <div class="ss-kpi-sub">Prev close {html_escape(quote.currency)}{quote.previous_close:,.2f}</div>
          </div>
          <div class="ss-kpi-cell">
            <div class="ss-kpi-label">Day High</div>
            <div class="ss-kpi-val pos">{html_escape(quote.currency)}{quote.day_high:,.2f}</div>
            <div class="ss-kpi-sub">Intraday peak</div>
          </div>
          <div class="ss-kpi-cell">
            <div class="ss-kpi-label">Day Low</div>
            <div class="ss-kpi-val neg">{html_escape(quote.currency)}{quote.day_low:,.2f}</div>
            <div class="ss-kpi-sub">Intraday floor</div>
          </div>
          <div class="ss-kpi-cell">
            <div class="ss-kpi-label">Trading Volume</div>
            <div class="ss-kpi-val">{_format_volume(quote.volume)}</div>
            <div class="ss-kpi-sub">{quote.volume:,.0f} shares</div>
          </div>
          <div class="ss-kpi-cell">
            <div class="ss-kpi-label">5Y Range</div>
            <div class="ss-kpi-val">{html_escape(quote.currency)}{quote.period_low:,.0f} – {html_escape(quote.currency)}{quote.period_high:,.0f}</div>
            <div class="ss-kpi-sub">Adjusted historical span</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    return (
        int(st.session_state.get("cfg_horizon", 30)),
        int(st.session_state.get("cfg_lookback", 60)),
        int(st.session_state.get("cfg_epochs", 15)),
    )


def _render_price_chart_section(base: BaseMarketStage) -> str:
    active_tf = str(st.session_state.get("terminal_timeframe", "1Y"))
    if active_tf not in TIMEFRAME_OPTIONS:
        active_tf = "1Y"

    ctrl_cols = st.columns([3.0, 1.3, 1.1], vertical_alignment="center")
    with ctrl_cols[0]:
        tf_cols = st.columns(len(TIMEFRAME_OPTIONS), gap="small")
        for col, tf in zip(tf_cols, TIMEFRAME_OPTIONS):
            with col:
                btn_type = "primary" if active_tf == tf else "secondary"
                if st.button(tf, key=f"tf_btn_{tf}", type=btn_type, width="stretch"):
                    st.session_state["terminal_timeframe"] = tf
                    st.rerun()
    with ctrl_cols[1]:
        chart_mode = st.segmented_control(
            "Chart style",
            options=["Candlestick", "Area Line"],
            default="Candlestick",
            key="terminal_chart_mode",
            label_visibility="collapsed",
        ) or "Candlestick"
    with ctrl_cols[2]:
        show_sma = st.toggle("SMA 20 / 50", value=True, key="terminal_show_sma")

    chart_df = slice_timeframe(base.features, active_tf)
    fig = build_price_volume_chart(
        chart_df,
        symbol=base.quote.symbol,
        currency=base.quote.currency,
        chart_mode=chart_mode,
        show_sma=show_sma,
    )
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})
    return active_tf


def _render_decision_support_section(decision: DecisionSupportSummary) -> None:
    _section_header(
        "Buy / Sell / Hold Decision-Support Signal",
        "Validated Signal" if decision.signal_available else "Signal Unavailable",
        "green"
        if decision.recommendation == "BUY"
        else "red"
        if decision.recommendation == "SELL"
        else "amber",
    )
    if decision.signal_available and decision.recommendation is not None:
        tone = (
            "green"
            if decision.recommendation == "BUY"
            else "red"
            if decision.recommendation == "SELL"
            else "amber"
        )
        col_sig, col_reasons = st.columns([1.15, 2.5], gap="medium")
        with col_sig:
            st.markdown(
                f"""
                <div class="ss-panel-glass" style="height:100%;">
                  <div class="ss-kpi-label">Decision-Support Posture</div>
                  <div style="margin:0.45rem 0;">
                    <span class="ss-badge ss-badge-{tone}" style="font-size:1rem; padding:0.4rem 0.9rem;">
                      {html_escape(decision.recommendation)}
                    </span>
                  </div>
                  <div style="color:#8B9BB4; font-size:0.8rem; margin-top:0.5rem;">
                    Composite rule score: <strong style="color:#F8FAFC;">{decision.score:+d}</strong>
                    (combines pretrained LSTM, RF Regressor, Direction Classifier, RSI-14, MACD &amp; Risk Gate)
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_reasons:
            bullets = "".join(f"<li>{html_escape(r)}</li>" for r in decision.reasons)
            st.markdown(
                f"""
                <div class="ss-panel" style="height:100%;">
                  <div class="ss-kpi-label">Signal Drivers</div>
                  <ul style="margin:0.35rem 0 0 1.1rem; padding:0;">{bullets}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        _unavailable_panel("Composite Buy / Sell / Hold Signal", decision.explanation)
        if decision.technical_observations:
            obs_html = "".join(
                f"<li>{html_escape(item)}</li>" for item in decision.technical_observations
            )
            st.markdown(
                f"""
                <div class="ss-panel" style="margin-top:0.55rem;">
                  <div class="ss-kpi-label">Observed Technical &amp; Statistical Context (Factual Summary)</div>
                  <ul style="margin:0.35rem 0 0 1.1rem; padding:0;">{obs_html}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_lstm_section(
    base: BaseMarketStage,
    lstm_analysis: TickerLSTMAnalysis,
) -> None:
    currency = base.quote.currency
    pretrained_lstm = base.pretrained.lstm_next_day
    _section_header(
        "LSTM Price Forecasting",
        "Pretrained + Per-Ticker" if pretrained_lstm.available else "Per-Ticker LSTM",
        "green" if lstm_analysis.available else "amber",
    )

    pre_col, proj_col = st.columns([1.2, 2.3], gap="medium")
    with pre_col:
        if pretrained_lstm.available and pretrained_lstm.predicted_price is not None:
            delta_val = pretrained_lstm.predicted_change_pct or 0.0
            st.metric(
                "Pretrained Reliance LSTM (Next Session)",
                f"{currency}{pretrained_lstm.predicted_price:,.2f}",
                f"{delta_val:+.2f}% vs latest close",
            )
            st.caption(pretrained_lstm.reason)
        else:
            _unavailable_panel("Pretrained Saved LSTM (lstm_model.keras)", pretrained_lstm.reason)

    with proj_col:
        if lstm_analysis.available and lstm_analysis.result is not None:
            res = lstm_analysis.result
            final_price = float(res.future_prices[-1])
            final_delta = (final_price / base.quote.latest_close - 1.0) * 100.0
            c1, c2, c3 = st.columns(3)
            c1.metric(
                f"Per-Ticker LSTM ({len(res.future_prices)}D End)",
                f"{currency}{final_price:,.2f}",
                f"{final_delta:+.2f}%",
            )
            c2.metric("Training Sessions", f"{res.train_size:,}")
            c3.metric("Held-Out Sessions", f"{len(res.actual):,}")
            st.plotly_chart(
                build_lstm_projection_chart(base.stock_data, res, currency),
                width="stretch",
                theme=None,
                config={"displaylogo": False},
            )
            st.caption(
                "Per-ticker LSTM trains on the selected stock's own 80% time-ordered history "
                "using a leak-free scaler. Recursive multi-step projections carry compounding uncertainty."
            )
        else:
            _unavailable_panel("Per-Ticker LSTM Forecast", lstm_analysis.reason)


def _render_random_forest_section(
    base: BaseMarketStage,
    rf_risk_analysis: TickerRFRiskAnalysis,
) -> None:
    currency = base.quote.currency
    pretrained_rf = base.pretrained.rf_next_day
    pretrained_dir = base.pretrained.direction_next_day
    _section_header(
        "Random Forest Prediction & Volatility Classifier",
        "Pretrained + Walk-Forward" if pretrained_rf.available else "Walk-Forward Risk RF",
        "green" if (pretrained_rf.available or rf_risk_analysis.available) else "amber",
    )

    c_rf, c_dir = st.columns(2, gap="medium")
    with c_rf:
        if pretrained_rf.available and pretrained_rf.predicted_price is not None:
            st.metric(
                "Pretrained Random Forest (Next Session Close)",
                f"{currency}{pretrained_rf.predicted_price:,.2f}",
                f"{(pretrained_rf.predicted_change_pct or 0.0):+.2f}%",
            )
            st.caption(pretrained_rf.reason)
            if pretrained_rf.top_features:
                st.plotly_chart(
                    build_feature_importance_chart(
                        pretrained_rf.top_features,
                        "RF Regressor Top Drivers",
                    ),
                    width="stretch",
                    theme=None,
                    config={"displaylogo": False},
                )
        else:
            _unavailable_panel(
                "Pretrained RF Regressor (random_forest_improved.pkl)",
                pretrained_rf.reason,
            )

    with c_dir:
        if pretrained_dir.available and pretrained_dir.predicted_direction is not None:
            probs = pretrained_dir.probabilities
            up_p = probs.get("UP", 0.0)
            down_p = probs.get("DOWN", 0.0)
            st.metric(
                "Pretrained Direction Classifier",
                pretrained_dir.predicted_direction,
                f"UP {up_p:.1%} · DOWN {down_p:.1%}",
                delta_color="off",
            )
            st.caption(pretrained_dir.reason)
            if pretrained_dir.top_features:
                st.plotly_chart(
                    build_feature_importance_chart(
                        pretrained_dir.top_features,
                        "Direction Classifier Top Drivers",
                    ),
                    width="stretch",
                    theme=None,
                    config={"displaylogo": False},
                )
        else:
            _unavailable_panel(
                "Pretrained Direction Classifier (direction_model.pkl)",
                pretrained_dir.reason,
            )

    st.markdown("**Walk-Forward Random Forest Volatility Risk Classifier (Per-Ticker)**")
    if rf_risk_analysis.available and rf_risk_analysis.result is not None:
        rr = rf_risk_analysis.result
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted 20D Risk", rr.latest_prediction)
        m2.metric("Walk-Forward Accuracy", f"{rr.metrics['accuracy']:.1%}")
        m3.metric("Macro F1 Score", f"{rr.metrics['f1']:.1%}")
        m4.metric("Out-of-Fold Sessions", f"{rr.test_size:,}")

        left_rf, right_rf = st.columns([1.15, 1.0], gap="medium")
        with left_rf:
            prob_df = pd.DataFrame(
                [
                    {"Risk Band": cat, "Probability": f"{rr.latest_probabilities.get(cat, 0.0):.1%}"}
                    for cat in RISK_CATEGORIES
                ]
            )
            st.dataframe(prob_df, hide_index=True, width="stretch")
            st.caption(
                f"Purged {rr.fold_count}-fold TimeSeriesSplit · Tuned baseline macro F1 "
                f"({rr.baseline_metrics['f1']:.1%}) vs. tuned ({rr.metrics['f1']:.1%})."
            )
        with right_rf:
            st.plotly_chart(
                build_confusion_matrix_heatmap(rr.confusion, RISK_CATEGORIES),
                width="stretch",
                theme=None,
                config={"displaylogo": False},
            )
    else:
        _unavailable_panel("Walk-Forward Random Forest Risk Classifier", rf_risk_analysis.reason)


def _render_technical_indicators_section(base: BaseMarketStage, timeframe: str) -> None:
    _section_header("Technical Indicators", f"Window: {timeframe}", "muted")
    sliced = slice_timeframe(base.features, timeframe)
    latest = base.features.iloc[-1]
    currency = base.quote.currency

    k1, k2, k3, k4 = st.columns(4)
    rsi_val = latest.get("RSI_14")
    macd_val = latest.get("MACD")
    macd_sig = latest.get("MACD_Signal")
    sma_20 = latest.get("SMA_20")
    sma_50 = latest.get("SMA_50")

    k1.metric("RSI (14)", f"{rsi_val:.2f}" if pd.notna(rsi_val) else "N/A")
    k2.metric(
        "MACD",
        f"{macd_val:+.2f}" if pd.notna(macd_val) else "N/A",
        f"Signal {macd_sig:+.2f}" if pd.notna(macd_sig) else None,
        delta_color="off",
    )
    k3.metric("SMA 20", f"{currency}{sma_20:,.2f}" if pd.notna(sma_20) else "N/A")
    k4.metric("SMA 50", f"{currency}{sma_50:,.2f}" if pd.notna(sma_50) else "N/A")

    st.plotly_chart(
        build_technical_overlay_chart(sliced, currency),
        width="stretch",
        theme=None,
        config={"displaylogo": False},
    )
    col_rsi, col_macd = st.columns(2, gap="medium")
    with col_rsi:
        st.plotly_chart(
            build_rsi_chart(sliced),
            width="stretch",
            theme=None,
            config={"displaylogo": False},
        )
    with col_macd:
        st.plotly_chart(
            build_macd_chart(sliced),
            width="stretch",
            theme=None,
            config={"displaylogo": False},
        )


def _render_risk_analysis_section(base: BaseMarketStage) -> None:
    _section_header("Risk Analysis", "Realized Volatility & Drawdown", "muted")
    if base.statistical_risk is None:
        _unavailable_panel(
            "Statistical Risk Analysis",
            base.statistical_risk_error or "Insufficient history to calculate volatility.",
        )
        return

    risk = base.statistical_risk
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Near-Term Risk Band", str(risk["risk_level"]))
    r2.metric(
        "20D Annualized Volatility",
        f"{float(risk['recent_annualized_volatility']):.1%}",
    )
    r3.metric(
        "Full-Period Volatility",
        f"{float(risk['annualized_volatility']):.1%}",
    )
    r4.metric(
        "Max Observed Drawdown",
        f"{float(risk['maximum_drawdown']):.1%}",
    )

    col_dd, col_hist = st.columns(2, gap="medium")
    with col_dd:
        st.plotly_chart(
            build_drawdown_chart(base.stock_data["Close"]),
            width="stretch",
            theme=None,
            config={"displaylogo": False},
        )
    with col_hist:
        st.plotly_chart(
            build_return_histogram(base.features),
            width="stretch",
            theme=None,
            config={"displaylogo": False},
        )
    st.caption(
        "Volatility bands reflect realized historical standard deviation (<20% Lower, 20–40% Moderate, "
        "≥40% Higher annualized) and are not forward guarantees."
    )


def _render_evaluation_and_explainability(
    base: BaseMarketStage,
    lstm_analysis: TickerLSTMAnalysis,
    decision: DecisionSupportSummary,
) -> None:
    currency = base.quote.currency
    _section_header("Model Evaluation", "Time-Ordered Holdout", "muted")
    if lstm_analysis.available and lstm_analysis.result is not None and lstm_analysis.metrics is not None:
        metrics = lstm_analysis.metrics
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("MAE", f"{currency}{metrics['mae']:,.2f}")
        e2.metric("RMSE", f"{currency}{metrics['rmse']:,.2f}")
        e3.metric("MAPE", f"{metrics['mape']:.2f}%")
        e4.metric("R² Score", f"{metrics['r2']:.3f}" if pd.notna(metrics["r2"]) else "N/A")
        st.plotly_chart(
            build_lstm_holdout_chart(lstm_analysis.result, currency),
            width="stretch",
            theme=None,
            config={"displaylogo": False},
        )
    else:
        _unavailable_panel("LSTM Holdout Evaluation", lstm_analysis.reason)

    _section_header("Explainability", "Model & Feature Transparency", "muted")
    exp_cols = st.columns(2, gap="medium")
    with exp_cols[0]:
        if lstm_analysis.available and lstm_analysis.explanation is not None:
            exp = lstm_analysis.explanation
            st.markdown(
                f"""
                <div class="ss-panel">
                  <div class="ss-kpi-label">LSTM Trajectory Context</div>
                  <p style="margin:0.35rem 0 0;">{html_escape(str(exp['summary']))}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            _unavailable_panel("LSTM Forecast Context", lstm_analysis.reason)

    with exp_cols[1]:
        st.markdown(
            f"""
            <div class="ss-panel">
              <div class="ss-kpi-label">Compatibility &amp; Decision Rationale</div>
              <p style="margin:0.35rem 0 0;">{html_escape(decision.explanation)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _sync_chatbot_context(
    base: BaseMarketStage,
    lstm_analysis: TickerLSTMAnalysis,
    rf_risk_analysis: TickerRFRiskAnalysis,
    decision: DecisionSupportSummary,
) -> None:
    latest = base.features.iloc[-1]
    st.session_state["terminal_context"] = {
        "active_stock": {
            "symbol": base.quote.symbol,
            "name": base.quote.company_name,
            "currency": base.quote.currency,
            "as_of_date": str(base.quote.as_of_date),
            "latest_close": round(base.quote.latest_close, 4),
            "day_change_pct": round(base.quote.day_change_pct, 4),
            "open": round(base.quote.open_price, 4),
            "day_high": round(base.quote.day_high, 4),
            "day_low": round(base.quote.day_low, 4),
            "volume": base.quote.volume,
        },
        "indicators": {
            "rsi_14": float(latest["RSI_14"]) if pd.notna(latest.get("RSI_14")) else None,
            "macd": float(latest["MACD"]) if pd.notna(latest.get("MACD")) else None,
            "macd_signal": float(latest["MACD_Signal"]) if pd.notna(latest.get("MACD_Signal")) else None,
            "sma_20": float(latest["SMA_20"]) if pd.notna(latest.get("SMA_20")) else None,
            "sma_50": float(latest["SMA_50"]) if pd.notna(latest.get("SMA_50")) else None,
        },
        "risk": base.statistical_risk or {},
        "pretrained_models": {
            "is_ticker_compatible": base.pretrained.is_ticker_compatible,
            "trained_ticker": base.pretrained.trained_ticker,
            "lstm_price": base.pretrained.lstm_next_day.predicted_price,
            "rf_price": base.pretrained.rf_next_day.predicted_price,
            "direction": base.pretrained.direction_next_day.predicted_direction,
            "lstm_status": base.pretrained.lstm_next_day.reason,
            "rf_status": base.pretrained.rf_next_day.reason,
        },
        "ticker_lstm": {
            "available": lstm_analysis.available,
            "horizon": len(lstm_analysis.result.future_prices) if lstm_analysis.result else None,
            "rmse": (lstm_analysis.metrics or {}).get("rmse"),
            "mape": (lstm_analysis.metrics or {}).get("mape"),
            "r2": (lstm_analysis.metrics or {}).get("r2"),
            "reason": lstm_analysis.reason,
        },
        "ticker_rf_risk": {
            "available": rf_risk_analysis.available,
            "latest_prediction": rf_risk_analysis.result.latest_prediction if rf_risk_analysis.result else None,
            "accuracy": rf_risk_analysis.result.metrics.get("accuracy") if rf_risk_analysis.result else None,
        },
        "decision_support": {
            "signal_available": decision.signal_available,
            "recommendation": decision.recommendation,
            "explanation": decision.explanation,
        },
    }


def render_terminal_page(active_ticker: str | None) -> None:
    """Render the Company Dashboard with progressive automatic analysis."""
    if not active_ticker:
        st.info("Search or choose a featured company from **Discover** to open its Market Terminal.")
        return

    today = date.today()
    start_date = today - timedelta(days=5 * 365)

    try:
        with st.spinner(f"Loading cached market feed for {active_ticker}..."):
            base = load_base_market_stage(active_ticker, start_date=start_date, end_date=today)
    except (ValueError, RuntimeError) as exc:
        st.session_state.pop("terminal_context", None)
        st.error(str(exc))
        return
    except Exception as exc:
        st.session_state.pop("terminal_context", None)
        st.error(f"Could not load market data for {active_ticker}: {exc}")
        return

    horizon, lookback, epochs = _render_quote_header(base)
    active_tf = _render_price_chart_section(base)

    # Progressive placeholder for Decision Support + AI Models
    decision_placeholder = st.empty()
    lstm_placeholder = st.empty()
    rf_placeholder = st.empty()

    # Immediate Stage 1 sections render right away without waiting for ML training
    _render_technical_indicators_section(base, active_tf)
    _render_risk_analysis_section(base)
    eval_placeholder = st.empty()

    # Stage 2: Per-Ticker LSTM Forecast & Evaluation (cached after first run)
    with lstm_placeholder.container():
        with st.spinner("Running per-ticker LSTM forecasting & holdout evaluation..."):
            lstm_analysis = run_ticker_lstm_stage(
                base.quote.symbol,
                base.stock_data,
                lookback=lookback,
                horizon=horizon,
                epochs=epochs,
            )
        _render_lstm_section(base, lstm_analysis)

    # Stage 3: Per-Ticker Walk-Forward Random Forest Risk Classifier (cached after first run)
    with rf_placeholder.container():
        with st.spinner("Running Random Forest compatibility & volatility classification..."):
            rf_risk_analysis = run_ticker_rf_risk_stage(base.quote.symbol, base.features)
        _render_random_forest_section(base, rf_risk_analysis)

    decision = build_decision_support(
        quote=base.quote,
        features=base.features,
        statistical_risk=base.statistical_risk,
        pretrained=base.pretrained,
        lstm_analysis=lstm_analysis,
        rf_risk_analysis=rf_risk_analysis,
    )

    with decision_placeholder.container():
        _render_decision_support_section(decision)

    with eval_placeholder.container():
        _render_evaluation_and_explainability(base, lstm_analysis, decision)

    _sync_chatbot_context(base, lstm_analysis, rf_risk_analysis, decision)

    with st.expander("Recent Trading Sessions & Indicator Readings (Last 100 Sessions)"):
        cols = [
            col
            for col in (
                "Open",
                "High",
                "Low",
                "Close",
                "Volume",
                "Daily_Return",
                "SMA_20",
                "SMA_50",
                "RSI_14",
                "MACD",
                "MACD_Signal",
                "Volatility_20",
            )
            if col in base.features.columns
        ]
        recent_table = base.features[cols].tail(100).sort_index(ascending=False)
        st.dataframe(recent_table, width="stretch", height=320)
