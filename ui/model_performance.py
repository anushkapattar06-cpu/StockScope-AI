"""Model Performance — genuine untouched test-set evaluation for RF, LSTM & Hybrid."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from services.companies import FEATURED_COMPANIES
from services.hybrid_forecasting import load_company_hybrid_bundle
from ui.charts import _apply_terminal_layout, build_ensemble_weights_chart, build_hybrid_holdout_chart


def render_model_performance_page() -> None:
    st.markdown(
        '<div class="ss-section-header" style="margin-top:0.2rem;">'
        '<div class="ss-section-title">Model Performance &amp; Backtesting</div>'
        '<span class="ss-badge ss-badge-green">Untouched Test Split</span></div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Genuine historical backtest metrics from the saved Random Forest, LSTM, and Hybrid models. "
        "These represent past out-of-sample test performance — NOT future guaranteed accuracy."
    )

    symbols = [c.symbol for c in FEATURED_COMPANIES]
    default_sym = st.session_state.get("active_ticker") or symbols[0]
    chosen = st.selectbox(
        "Select company model suite",
        options=symbols,
        index=symbols.index(default_sym) if default_sym in symbols else 0,
        key="perf_symbol_select",
    )

    bundle = load_company_hybrid_bundle(chosen)
    if not bundle:
        st.warning(f"No trained hybrid model suite found for {chosen}.")
        return

    meta = bundle["metadata"]
    tm = meta.get("test_metrics", {})
    rf_m = tm.get("random_forest", {})
    lstm_m = tm.get("lstm", {})
    hyb_m = tm.get("hybrid", {})
    splits = meta.get("split_sizes", {})
    ts = meta.get("test_sample", {})

    st.markdown(
        f'<div class="ss-bento-grid-4">'
        f'<div class="ss-bento-card"><div class="ss-kpi-label">Evaluation Date</div>'
        f'<div class="ss-kpi-val" style="font-size:1.1rem;">{meta.get("trained_at", "N/A")[:10]}</div>'
        f'<div class="ss-kpi-sub">Data: {meta.get("data_start")} → {meta.get("data_end")}</div></div>'
        f'<div class="ss-bento-card"><div class="ss-kpi-label">Chronological Split</div>'
        f'<div class="ss-kpi-val" style="font-size:1.1rem;">{splits.get("train", 0)} / {splits.get("validation", 0)} / {splits.get("test", 0)}</div>'
        f'<div class="ss-kpi-sub">Train / Validation / Test sessions</div></div>'
        f'<div class="ss-bento-card highlight"><div class="ss-kpi-label">Hybrid Test RMSE</div>'
        f'<div class="ss-kpi-val pos" style="font-size:1.25rem;">₹{hyb_m.get("rmse", 0):,.2f}</div>'
        f'<div class="ss-kpi-sub">R² = {hyb_m.get("r2", 0):.3f}</div></div>'
        f'<div class="ss-bento-card"><div class="ss-kpi-label">Beats Both on RMSE?</div>'
        f'<div class="ss-kpi-val" style="font-size:1.1rem;">{"Yes" if meta.get("hybrid_beats_both_on_test_rmse") else "No (Honest Blend)"}</div>'
        f'<div class="ss-kpi-sub">Inverse-RMSE validation weighting</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    df_metrics = pd.DataFrame(
        [
            {"Model": "Random Forest Regressor", "MAE": f"₹{rf_m.get('mae', 0):,.2f}", "RMSE": f"₹{rf_m.get('rmse', 0):,.2f}", "R²": f"{rf_m.get('r2', 0):.3f}", "Weight": f"{meta.get('rf_weight', 0)*100:.1f}%"},
            {"Model": "LSTM Neural Network", "MAE": f"₹{lstm_m.get('mae', 0):,.2f}", "RMSE": f"₹{lstm_m.get('rmse', 0):,.2f}", "R²": f"{lstm_m.get('r2', 0):.3f}", "Weight": f"{meta.get('lstm_weight', 0)*100:.1f}%"},
            {"Model": "Final Hybrid Ensemble", "MAE": f"₹{hyb_m.get('mae', 0):,.2f}", "RMSE": f"₹{hyb_m.get('rmse', 0):,.2f}", "R²": f"{hyb_m.get('r2', 0):.3f}", "Weight": "100.0%"},
        ]
    )
    st.dataframe(df_metrics, hide_index=True, width="stretch")

    fig_cmp = go.Figure(
        data=[
            go.Bar(
                name="MAE (₹)",
                x=["Random Forest", "LSTM", "Hybrid"],
                y=[rf_m.get("mae", 0), lstm_m.get("mae", 0), hyb_m.get("mae", 0)],
                marker_color="#38BDF8",
            ),
            go.Bar(
                name="RMSE (₹)",
                x=["Random Forest", "LSTM", "Hybrid"],
                y=[rf_m.get("rmse", 0), lstm_m.get("rmse", 0), hyb_m.get("rmse", 0)],
                marker_color="#C5A253",
            ),
        ]
    )
    fig_cmp.update_layout(barmode="group")
    _apply_terminal_layout(fig_cmp, height=300, title="Error Comparison Across Models (Lower Is Better)")

    c1, c2 = st.columns([1.4, 1.0], gap="medium")
    with c1:
        st.plotly_chart(
            fig_cmp,
            key=f"mp_cmp_chart_{chosen}",
            width="stretch",
            theme=None,
            config={"displaylogo": False},
        )
    with c2:
        st.plotly_chart(
            build_ensemble_weights_chart(float(meta.get("rf_weight", 0.5)), float(meta.get("lstm_weight", 0.5))),
            key=f"mp_weights_chart_{chosen}",
            width="stretch",
            theme=None,
            config={"displaylogo": False},
        )

    if ts.get("dates"):
        st.plotly_chart(
            build_hybrid_holdout_chart(
                ts["dates"],
                ts["actual"],
                ts["rf"],
                ts["lstm"],
                ts["hybrid"],
                "₹",
            ),
            key=f"mp_holdout_chart_{chosen}",
            width="stretch",
            theme=None,
            config={"displaylogo": False},
        )

    is_beginner = str(st.session_state.get("experience_mode", "Beginner")) == "Beginner"
    with st.expander("What Do MAE, RMSE, and R² Mean? (Beginner Guide + Examples)", expanded=is_beginner):
        st.markdown(
            "- **MAE (Mean Absolute Error):** Average rupee difference between predicted and actual closing price on the untouched test split. Lower is better.  \n"
            "  *Example:* An MAE of ₹18 on a ₹1,250 stock means predictions were off by ₹18 on average (~1.4%).\n"
            "- **RMSE (Root Mean Squared Error):** Similar to MAE, but penalizes larger misses more heavily so big errors stand out. Lower is better.\n"
            "- **R² (Coefficient of Determination):** Indicates how well the model explains variation in the evaluated target data (`1.0` is perfect).  \n"
            "  *Example:* An R² of `0.85` means the model captured 85% of test-period price variation.\n"
            "- **Evaluation Period & Limitation:** Metrics above cover the historical out-of-sample test window shown in the cards above. **Good historical backtest performance does not guarantee future accuracy.**"
        )
