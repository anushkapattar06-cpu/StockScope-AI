"""Professional downloadable PDF report generator using Matplotlib PdfPages.

Uses only already-installed dependencies (matplotlib, numpy, pandas) and
strictly real application data — zero fake figures or invented metrics.
"""

from __future__ import annotations

from datetime import datetime, timezone
import io
import textwrap
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd


def generate_stock_analysis_pdf(bundle: dict[str, Any]) -> bytes:
    """Build a crisp 2-page StockScope PDF analysis report and return raw PDF bytes."""
    quote = bundle["quote"]
    stock_data: pd.DataFrame = bundle["stock_data"]
    hybrid = bundle["hybrid"]
    risk = bundle.get("risk") or {}
    rec = bundle.get("recommendation") or {}
    currency = quote.currency
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # ------------------------------------------------------------ #
        #  Page 1: Executive Summary, Forecasts, Risk & Recommendation #
        # ------------------------------------------------------------ #
        fig = plt.figure(figsize=(8.27, 11.69), facecolor="#0B0F14")
        ax = fig.add_axes([0, 0, 1, 1], facecolor="#0B0F14")
        ax.axis("off")

        # Header band
        ax.text(0.06, 0.945, "STOCKSCOPE", color="#10B981", fontsize=12, fontweight="bold")
        ax.text(0.06, 0.915, f"{quote.company_name} ({quote.symbol})", color="#F1F5F9", fontsize=20, fontweight="bold")
        ax.text(
            0.06,
            0.892,
            f"Generated: {generated_at}   |   Latest Market Data: {quote.as_of_date}   |   Source: {bundle.get('data_source', 'Yahoo Finance')}",
            color="#94A3B8",
            fontsize=8.2,
        )
        ax.plot([0.06, 0.94], [0.875, 0.875], color="#10B981", linewidth=1.2)

        def _box(x: float, y: float, w: float, h: float, title: str, lines: list[tuple[str, str]]) -> None:
            rect = plt.Rectangle((x, y), w, h, facecolor="#11161D", edgecolor="#253041", linewidth=0.9, transform=ax.transAxes)
            ax.add_patch(rect)
            ax.text(x + 0.02, y + h - 0.028, title.upper(), color="#10B981", fontsize=8.5, fontweight="bold")
            curr_y = y + h - 0.058
            for k, v in lines:
                ax.text(x + 0.02, curr_y, k, color="#94A3B8", fontsize=9)
                ax.text(x + w - 0.02, curr_y, v, color="#F1F5F9", fontsize=9.5, fontweight="bold", ha="right")
                curr_y -= 0.032

        # Market Overview
        _box(
            0.06,
            0.68,
            0.42,
            0.17,
            "Market Snapshot",
            [
                ("Latest Close", f"{currency}{quote.latest_close:,.2f}"),
                ("Previous Close", f"{currency}{quote.previous_close:,.2f}"),
                ("Daily Change", f"{quote.day_change:+.2f} ({quote.day_change_pct:+.2f}%)"),
                ("Trading Volume", f"{quote.volume:,.0f}"),
            ],
        )

        # Hybrid Forecasts
        if hybrid.available:
            hyb_lines = [
                ("Random Forest (Next/Final)", f"{currency}{hybrid.rf_next_day:,.2f} / {currency}{hybrid.rf_horizon_final:,.2f}"),
                ("LSTM (Next/Final)", f"{currency}{hybrid.lstm_next_day:,.2f} / {currency}{hybrid.lstm_horizon_final:,.2f}"),
                ("Final Hybrid Forecast", f"{currency}{hybrid.hybrid_horizon_final:,.2f} ({hybrid.horizon_days}D)"),
                ("Validation Weights", f"RF {hybrid.rf_weight*100:.1f}% / LSTM {hybrid.lstm_weight*100:.1f}%"),
            ]
        else:
            hyb_lines = [("Status", "Unavailable for this ticker")]
        _box(0.52, 0.68, 0.42, 0.17, "AI Hybrid Forecast", hyb_lines)

        # Risk Analysis
        risk_lines = (
            [
                ("Risk Level", str(risk.get("risk_level", "N/A"))),
                ("20D Annualized Volatility", f"{float(risk.get('recent_annualized_volatility', 0))*100:.2f}%"),
                ("Full-Period Volatility", f"{float(risk.get('annualized_volatility', 0))*100:.2f}%"),
                ("Max Historical Drawdown", f"{float(risk.get('maximum_drawdown', 0))*100:.2f}%"),
            ]
            if risk
            else [("Status", "Insufficient price history")]
        )
        _box(0.06, 0.48, 0.42, 0.17, "Risk Analysis", risk_lines)

        # Recommendation
        rec_label = str(rec.get("recommendation", "UNAVAILABLE"))
        exp_pct = rec.get("expected_change_pct")
        rec_lines = [
            ("Decision Support Signal", rec_label),
            ("Reference Price", f"{currency}{rec.get('reference_price', quote.latest_close):,.2f}"),
            ("Predicted Target", f"{currency}{rec['predicted_price']:,.2f}" if rec.get("predicted_price") is not None else "N/A"),
            ("Expected Change", f"{exp_pct:+.2f}%" if exp_pct is not None else "N/A"),
        ]
        _box(0.52, 0.48, 0.42, 0.17, "Recommendation", rec_lines)

        # Reasoning text box
        reason_box = plt.Rectangle((0.06, 0.30), 0.88, 0.15, facecolor="#11161D", edgecolor="#253041", linewidth=0.9, transform=ax.transAxes)
        ax.add_patch(reason_box)
        ax.text(0.08, 0.422, "RECOMMENDATION EXPLANATION", color="#10B981", fontsize=8.5, fontweight="bold")
        wrapped = textwrap.fill(str(rec.get("explanation", "No recommendation explanation available.")), width=95)
        ax.text(0.08, 0.395, wrapped, color="#CBD5E1", fontsize=8.8, va="top", linespacing=1.45)

        # Model Performance Summary Table
        perf_box = plt.Rectangle((0.06, 0.12), 0.88, 0.155, facecolor="#11161D", edgecolor="#253041", linewidth=0.9, transform=ax.transAxes)
        ax.add_patch(perf_box)
        ax.text(0.08, 0.248, "UNTOUCHED TEST-SET MODEL EVALUATION (HISTORICAL BACKTEST)", color="#10B981", fontsize=8.5, fontweight="bold")
        if hybrid.available and hybrid.hybrid_metrics:
            meta = hybrid.metadata or {}
            splits = meta.get("split_sizes", {})
            ax.text(
                0.08,
                0.222,
                f"Training Period: {meta.get('data_start', 'N/A')} to {meta.get('data_end', 'N/A')}   |   Splits (Train/Val/Test): {splits.get('train', 0)}/{splits.get('validation', 0)}/{splits.get('test', 0)}",
                color="#94A3B8",
                fontsize=7.8,
            )
            row_y = 0.19
            ax.text(0.08, row_y, "Model", color="#94A3B8", fontsize=8.5, fontweight="bold")
            ax.text(0.42, row_y, "MAE", color="#94A3B8", fontsize=8.5, fontweight="bold")
            ax.text(0.60, row_y, "RMSE", color="#94A3B8", fontsize=8.5, fontweight="bold")
            ax.text(0.78, row_y, "R² Score", color="#94A3B8", fontsize=8.5, fontweight="bold")
            for label, mdict in (
                ("Random Forest Regressor", hybrid.rf_metrics),
                ("LSTM Neural Network", hybrid.lstm_metrics),
                ("Final Hybrid Ensemble", hybrid.hybrid_metrics),
            ):
                row_y -= 0.026
                ax.text(0.08, row_y, label, color="#F1F5F9", fontsize=8.5)
                ax.text(0.42, row_y, f"{currency}{mdict.get('mae', 0):,.2f}", color="#F1F5F9", fontsize=8.5)
                ax.text(0.60, row_y, f"{currency}{mdict.get('rmse', 0):,.2f}", color="#F1F5F9", fontsize=8.5)
                ax.text(0.78, row_y, f"{mdict.get('r2', 0):.3f}", color="#10B981" if "Hybrid" in label else "#F1F5F9", fontsize=8.5)
        else:
            ax.text(0.08, 0.19, "Untouched test-set metrics unavailable for this ticker.", color="#94A3B8", fontsize=8.8)

        # Disclaimer footer
        ax.text(
            0.06,
            0.065,
            "DISCLAIMER: This report is generated by StockScope for educational decision support only. "
            "Historical prices and financial statements reflect latest available Yahoo Finance data (not live exchange feeds). "
            "AI forecasts are statistical estimates and do not guarantee future returns or constitute financial advice.",
            color="#64748B",
            fontsize=7.3,
            wrap=True,
        )
        pdf.savefig(fig, facecolor=fig.get_facecolor())
        plt.close(fig)

        # ------------------------------------------------------------ #
        #  Page 2: Historical Price & Hybrid Forecast Chart            #
        # ------------------------------------------------------------ #
        fig2 = plt.figure(figsize=(8.27, 11.69), facecolor="#0B0F14")
        ax1 = fig2.add_axes([0.10, 0.56, 0.84, 0.34], facecolor="#11161D")
        recent_hist = stock_data["Close"].tail(180)
        ax1.plot(recent_hist.index, recent_hist.values, color="#F1F5F9", linewidth=1.8, label="Actual Close")
        if hybrid.available and hybrid.future_dates:
            fd = [pd.Timestamp(d) for d in hybrid.future_dates]
            bx = [recent_hist.index[-1]] + fd
            last_y = float(recent_hist.iloc[-1])
            ax1.plot(bx, [last_y] + list(hybrid.rf_series), color="#38BDF8", linestyle=":", linewidth=1.4, label="Random Forest")
            ax1.plot(bx, [last_y] + list(hybrid.lstm_series), color="#F59E0B", linestyle=":", linewidth=1.4, label="LSTM")
            ax1.plot(bx, [last_y] + list(hybrid.hybrid_series), color="#10B981", linestyle="--", linewidth=2.2, label="Final Hybrid")
        ax1.set_title(f"{quote.symbol} — Historical Close & Hybrid AI Forecast ({currency})", color="#F1F5F9", fontsize=12, pad=12)
        ax1.tick_params(colors="#94A3B8", labelsize=8)
        ax1.grid(color="#253041", linewidth=0.5, alpha=0.7)
        for spine in ax1.spines.values():
            spine.set_color("#253041")
        ax1.legend(facecolor="#0B0F14", edgecolor="#253041", labelcolor="#CBD5E1", fontsize=8)

        ax2 = fig2.add_axes([0.10, 0.14, 0.84, 0.32], facecolor="#11161D")
        drawdowns = (stock_data["Close"] / stock_data["Close"].cummax() - 1.0) * 100.0
        ax2.fill_between(drawdowns.index, drawdowns.values, 0, color="#EF4444", alpha=0.22)
        ax2.plot(drawdowns.index, drawdowns.values, color="#EF4444", linewidth=1.4)
        ax2.set_title("Historical Drawdown from Peak (%)", color="#F1F5F9", fontsize=12, pad=12)
        ax2.tick_params(colors="#94A3B8", labelsize=8)
        ax2.grid(color="#253041", linewidth=0.5, alpha=0.7)
        for spine in ax2.spines.values():
            spine.set_color("#253041")

        fig2.text(0.10, 0.945, f"STOCKSCOPE  ·  {quote.company_name} Visual Appendix", color="#10B981", fontsize=11, fontweight="bold")
        fig2.text(0.10, 0.065, f"Page 2  ·  Data through {quote.as_of_date}  ·  Educational prototype only", color="#64748B", fontsize=7.5)
        pdf.savefig(fig2, facecolor=fig2.get_facecolor())
        plt.close(fig2)

    return buf.getvalue()
