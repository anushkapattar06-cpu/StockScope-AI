# Data Integration Directory

Place teammate output files in this folder once available (Days 2–3). No synthetic or sample market files are bundled on Day 1.

## Expected Integration Files

1. **Historical Stock Dataset (`historical_reliance.csv`)** — *Owner: Bharathi*
   - Columns: `Date`, `Open`, `High`, `Low`, `Close`, `Volume`

2. **Random Forest Predictions (`random_forest_predictions.csv`)** — *Owner: Anushka*
   - Columns: `Date`, `Actual_Close`, `Predicted_Close`

3. **LSTM Predictions (`lstm_predictions.csv`)** — *Owner: Swaroop*
   - Columns: `Date`, `Actual_Close`, `Predicted_Close`

4. **News Sentiment Results (`news_sentiment.csv`)** — *Owner: Swaroop*
   - Columns: `Date`, `Headline`, `Sentiment` (`Positive`, `Negative`, or `Neutral`), `Score`
