# AI-Powered Stock Market Analysis, Forecasting and Recommendation System

Day 1 Dashboard UI and Modular Integration Framework for **Reliance Industries (`RELIANCE.NS`)**, built with **Python**, **Streamlit**, **Pandas**, and **Plotly**.

## Project Structure

```text
stock_market_dashboard/
├── app.py                  # Main Streamlit application & sidebar navigation
├── requirements.txt        # Python dependencies (streamlit, pandas, plotly)
├── README.md               # Setup and run instructions
├── assets/
│   └── styles.css          # Dark financial dashboard CSS theme
├── components/
│   ├── __init__.py
│   ├── theme.py            # Dark theme loader, KPI cards, and Plotly placeholders
│   ├── data_loader.py      # Team CSV integration contracts & status checks
│   ├── overview.py         # Dashboard Overview page
│   ├── historical.py       # Historical price (line) & trading volume (bar) charts
│   ├── forecast.py         # Combined Actual vs Predicted comparison view
│   ├── random_forest.py    # Random Forest results integration page (Anushka)
│   ├── lstm.py             # LSTM results integration page (Swaroop)
│   ├── sentiment.py        # News sentiment cards & distribution pie chart (Swaroop)
│   └── recommendation.py   # Buy/Sell/Hold demo signal placeholder
└── data/
    └── README.md           # Expected CSV schemas for teammate outputs
```

## Features Included (Day 1)

- Dark financial theme (`assets/styles.css` + dark Plotly templates).
- Sidebar navigation across all 7 sections:
  1. Dashboard Overview
  2. Historical Stock Analysis
  3. Stock Price Forecast
  4. Random Forest Results
  5. LSTM Results
  6. News Sentiment Analysis
  7. Buy/Sell/Hold Recommendation
- Honest placeholder cards and Plotly charts (no fake predictions or synthetic market values).
- Live integration status tracking:
  - `Historical Dataset: Awaiting Bharathi`
  - `Random Forest: Awaiting Anushka`
  - `LSTM and Sentiment: Awaiting Swaroop`

## How to Run the Dashboard

1. Open a terminal inside `stock_market_dashboard/`:
   ```powershell
   cd stock_market_dashboard
   ```
2. Create and activate a virtual environment (or use the pre-created `.venv`):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
4. Launch the Streamlit application:
   ```powershell
   streamlit run app.py
   ```
5. Open the local URL printed in the terminal (by default `http://localhost:8501`).
