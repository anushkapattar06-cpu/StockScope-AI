"""Protected Admin Dashboard for StockScope (RBAC enforced on every render)."""

from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from data_collection import fetch_stock_data
from preprocessing import clean_stock_data
from services.auth import is_admin_user, require_admin
from services.database import (
    get_database_stats,
    get_recent_analyses,
    get_recommendation_counts,
    get_stock_data_status,
    get_system_logs,
    list_companies,
    list_contact_messages,
    list_users,
    log_system_event,
    save_historical_prices,
    set_user_active,
    update_contact_status,
    update_user_role,
    upsert_company,
)
from services.hybrid_forecasting import (
    SUPPORTED_HYBRID_TICKERS,
    company_model_dir,
    has_trained_hybrid_models,
)
from services.model_compatibility import _resolve_artifact_path


def render_admin_dashboard(current_user: dict | None) -> None:
    """Render real system statistics, monitoring, and admin operations."""
    if not is_admin_user(current_user):
        st.error("Access denied. Administrator privileges are required to view this page.")
        return

    assert current_user is not None
    db_stats = get_database_stats()
    counts = db_stats["table_counts"]
    rec_counts = get_recommendation_counts()
    error_logs = get_system_logs(level="ERROR", limit=20)

    st.markdown(
        """
        <div class="ss-section-header" style="margin-top:0.2rem;">
          <div class="ss-section-title">Admin Dashboard · System Overview</div>
          <span class="ss-badge ss-badge-green">Authenticated Admin</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="ss-bento-grid-4">
          <div class="ss-bento-card">
            <div class="ss-kpi-label">Registered Users</div>
            <div class="ss-kpi-val" style="font-size:1.45rem;">{counts['users']:,}</div>
            <div class="ss-kpi-sub">Active &amp; disabled accounts</div>
          </div>
          <div class="ss-bento-card">
            <div class="ss-kpi-label">Market Data Rows</div>
            <div class="ss-kpi-val" style="font-size:1.45rem;">{counts['historical_prices']:,}</div>
            <div class="ss-kpi-sub">{counts['companies']} supported companies</div>
          </div>
          <div class="ss-bento-card highlight">
            <div class="ss-kpi-label">Saved Forecasts</div>
            <div class="ss-kpi-val pos" style="font-size:1.45rem;">{counts['forecast_runs']:,}</div>
            <div class="ss-kpi-sub">{counts['recommendations']:,} recommendations logged</div>
          </div>
          <div class="ss-bento-card">
            <div class="ss-kpi-label">Database Health</div>
            <div class="ss-kpi-val pos" style="font-size:1.25rem;">Connected</div>
            <div class="ss-kpi-sub">SQLite {db_stats['sqlite_version']} · {db_stats['size_kb']:,.1f} KB</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs(
        [
            "Users",
            "Database",
            "Companies & Data",
            "AI Models",
            "Monitoring",
            "System Logs",
            "Contact Enquiries",
        ]
    )

    # 1. User Management
    with tabs[0]:
        st.markdown("**User Management**")
        users = list_users()
        if users:
            st.dataframe(pd.DataFrame(users), hide_index=True, width="stretch")
            selectable = [f"{u['username']} (id={u['id']}, {u['role']})" for u in users]
            picked = st.selectbox("Select account to manage", selectable, key="admin_user_pick")
            picked_user = users[selectable.index(picked)]

            c1, c2 = st.columns(2, gap="small")
            with c1:
                new_role = st.selectbox(
                    "Role",
                    ["user", "admin"],
                    index=0 if picked_user["role"] == "user" else 1,
                    key="admin_role_select",
                )
                if st.button("Update Role", key="admin_update_role_btn", type="primary", width="stretch"):
                    require_admin(current_user)
                    if picked_user["id"] == current_user["id"] and new_role != "admin":
                        st.warning("You cannot demote your own active admin account.")
                    else:
                        update_user_role(int(picked_user["id"]), new_role)
                        log_system_event("INFO", "admin", f"Changed role for '{picked_user['username']}' to {new_role}.")
                        st.success(f"Updated role for {picked_user['username']} to {new_role}.")
                        st.rerun()
            with c2:
                currently_active = bool(picked_user["is_active"])
                toggle_label = "Disable Account" if currently_active else "Enable Account"
                if st.button(toggle_label, key="admin_toggle_active_btn", type="secondary", width="stretch"):
                    require_admin(current_user)
                    if picked_user["id"] == current_user["id"] and currently_active:
                        st.warning("You cannot disable your own active admin account.")
                    else:
                        set_user_active(int(picked_user["id"]), not currently_active)
                        log_system_event("INFO", "admin", f"Set active={not currently_active} for '{picked_user['username']}'.")
                        st.success(f"Updated status for {picked_user['username']}.")
                        st.rerun()
        else:
            st.caption("No user records found yet.")

    # 2. Database Connection & Record Statistics
    with tabs[1]:
        st.markdown("**Database Connection & Record Statistics**")
        st.success(
            f"Connected to **{db_stats['engine']} {db_stats['sqlite_version']}** "
            f"(`{db_stats['db_filename']}`, **{db_stats['size_kb']:,.2f} KB**)"
        )
        stat_rows = [{"Table": k, "Row Count": v} for k, v in counts.items()]
        st.dataframe(pd.DataFrame(stat_rows), hide_index=True, width="stretch")

    # 3. Supported Company Management & Data Collection Status
    with tabs[2]:
        st.markdown("**Stock Data Collection Status (Live SQLite Coverage)**")
        data_status = get_stock_data_status()
        st.dataframe(pd.DataFrame(data_status), hide_index=True, width="stretch")

        if st.button("Refresh 5-Year Data for Selected Companies", key="admin_refresh_data_btn", type="secondary"):
            require_admin(current_user)
            today = date.today()
            start = today - timedelta(days=5 * 365)
            with st.spinner("Refreshing historical OHLCV from Yahoo Finance..."):
                for sym in SUPPORTED_HYBRID_TICKERS:
                    try:
                        raw = fetch_stock_data(sym, start, today)
                        cleaned = clean_stock_data(raw)
                        saved = save_historical_prices(sym, cleaned)
                        log_system_event("INFO", "data_refresh", f"Refreshed {saved} rows for {sym}.")
                    except Exception as exc:
                        log_system_event("ERROR", "data_refresh", f"Failed refresh for {sym}: {exc}")
                        st.warning(f"{sym}: {exc}")
            st.success("Data refresh cycle completed.")
            st.rerun()

        st.markdown("**Add / Update Supported Company**")
        with st.form("admin_company_form"):
            fc1, fc2, fc3 = st.columns([1.0, 1.5, 1.2])
            sym_in = fc1.text_input("Ticker Symbol", placeholder="e.g. HDFCBANK.NS")
            name_in = fc2.text_input("Company Name", placeholder="HDFC Bank")
            sector_in = fc3.text_input("Sector", placeholder="Banking & Financial Services")
            desc_in = st.text_input("Description", placeholder="Short plain-language description")
            if st.form_submit_button("Save Company", type="primary"):
                require_admin(current_user)
                try:
                    upsert_company(sym_in, name_in, sector_in, description=desc_in)
                    log_system_event("INFO", "admin", f"Upserted company record: {sym_in.strip().upper()}")
                    st.success(f"Saved {sym_in.strip().upper()} to SQLite.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    # 4. Random Forest, LSTM & Hybrid Model Status
    with tabs[3]:
        st.markdown("**Hybrid Random Forest + LSTM Status (All 4 Companies)**")
        model_rows = []
        for sym in SUPPORTED_HYBRID_TICKERS:
            folder = company_model_dir(sym)
            ready = has_trained_hybrid_models(sym)
            meta_path = folder / "metadata.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                tm = meta.get("test_metrics", {}).get("hybrid", {})
                model_rows.append(
                    {
                        "Symbol": sym,
                        "RF Artifact": "Ready" if (folder / "rf_model.pkl").exists() else "Missing",
                        "LSTM Artifact": "Ready" if (folder / "lstm_model.keras").exists() else "Missing",
                        "Scaler": "Ready" if (folder / "lstm_scaler.pkl").exists() else "Missing",
                        "Hybrid Ready": "Yes" if ready else "No",
                        "RF Weight": f"{meta.get('rf_weight', 0)*100:.1f}%",
                        "LSTM Weight": f"{meta.get('lstm_weight', 0)*100:.1f}%",
                        "Test RMSE": f"₹{tm.get('rmse', 0):,.2f}",
                        "Test R²": f"{tm.get('r2', 0):.3f}",
                        "Trained At": meta.get("trained_at", "N/A"),
                    }
                )
            else:
                model_rows.append(
                    {
                        "Symbol": sym,
                        "RF Artifact": "Missing",
                        "LSTM Artifact": "Missing",
                        "Scaler": "Missing",
                        "Hybrid Ready": "No",
                        "RF Weight": "-",
                        "LSTM Weight": "-",
                        "Test RMSE": "-",
                        "Test R²": "-",
                        "Trained At": "Not trained",
                    }
                )
        st.dataframe(pd.DataFrame(model_rows), hide_index=True, width="stretch")

        st.markdown("**Legacy Pretrained Reliance Artifacts (Preserved)**")
        legacy_rows = []
        for fname in ("lstm_model.keras", "lstm_scaler.pkl", "random_forest_improved.pkl", "direction_model.pkl"):
            resolved: Path | None = _resolve_artifact_path(fname)
            legacy_rows.append(
                {
                    "Artifact": fname,
                    "Status": "Present" if resolved else "Missing",
                    "Location": str(resolved.relative_to(Path(__file__).resolve().parent.parent)) if resolved else "N/A",
                    "Size (KB)": round(resolved.stat().st_size / 1024.0, 1) if resolved else 0.0,
                }
            )
        st.dataframe(pd.DataFrame(legacy_rows), hide_index=True, width="stretch")

    # 5. Prediction & Recommendation Monitoring
    with tabs[4]:
        st.markdown("**Recommendation Signal Distribution (Real SQLite Records)**")
        m1, m2, m3 = st.columns(3)
        m1.metric("BUY Signals", rec_counts.get("BUY", 0))
        m2.metric("HOLD Signals", rec_counts.get("HOLD", 0))
        m3.metric("SELL Signals", rec_counts.get("SELL", 0))

        st.markdown("**Recent Predictions & Recommendations**")
        recent = get_recent_analyses(limit=25)
        if recent:
            st.dataframe(pd.DataFrame(recent), hide_index=True, width="stretch")
        else:
            st.caption("No saved forecast runs yet.")

    # 6. Application Errors & System Logs
    with tabs[5]:
        st.markdown(f"**Application Events & Error Logs** (`{len(error_logs)}` recent errors)")
        lvl = st.selectbox("Filter level", ["ALL", "INFO", "WARNING", "ERROR"], key="admin_log_level")
        logs = get_system_logs(level=None if lvl == "ALL" else lvl, limit=100)
        if logs:
            st.dataframe(pd.DataFrame(logs), hide_index=True, width="stretch")
        else:
            st.caption("No matching log events recorded yet.")

    # 7. Contact Enquiries (Admin-only)
    with tabs[6]:
        st.markdown("**Submitted Contact Enquiries (Admin-Only)**")
        enquiries = list_contact_messages()
        if enquiries:
            st.dataframe(pd.DataFrame(enquiries), hide_index=True, width="stretch")
            opts = [f"#{e['id']} · {e['subject']} ({e['status']})" for e in enquiries]
            pick = st.selectbox("Select enquiry to update", opts, key="admin_enquiry_pick")
            chosen_e = enquiries[opts.index(pick)]
            sc1, sc2 = st.columns([1.4, 1.0], vertical_alignment="bottom")
            with sc1:
                new_status = st.selectbox(
                    "Status",
                    ["New", "Reviewed", "Resolved"],
                    index=["New", "Reviewed", "Resolved"].index(chosen_e["status"]),
                    key="admin_enquiry_status",
                )
            with sc2:
                if st.button("Update Status", key="admin_update_enquiry_btn", type="primary", width="stretch"):
                    require_admin(current_user)
                    update_contact_status(int(chosen_e["id"]), new_status)
                    log_system_event("INFO", "admin", f"Updated enquiry #{chosen_e['id']} status to {new_status}.")
                    st.success(f"Enquiry #{chosen_e['id']} marked as {new_status}.")
                    st.rerun()
        else:
            st.caption("No contact enquiries submitted yet.")
