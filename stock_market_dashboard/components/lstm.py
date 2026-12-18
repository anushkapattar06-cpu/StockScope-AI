"""LSTM results integration view (owner: Swaroop)."""

from components.data_loader import load_lstm_results
from components.forecast import render_model_results_section


def render_lstm_page() -> None:
    """Render the LSTM Results navigation page."""
    lstm_df = load_lstm_results()
    render_model_results_section(
        title="LSTM Results — RELIANCE.NS",
        model_label="LSTM",
        owner="Swaroop",
        expected_file="data/lstm_predictions.csv",
        df=lstm_df,
    )
