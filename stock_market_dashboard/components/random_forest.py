"""Random Forest results integration view (owner: Anushka)."""

from components.data_loader import load_random_forest_results
from components.forecast import render_model_results_section


def render_random_forest_page() -> None:
    """Render the Random Forest Results navigation page."""
    rf_df = load_random_forest_results()
    render_model_results_section(
        title="Random Forest Results — RELIANCE.NS",
        model_label="Random Forest",
        owner="Anushka",
        expected_file="data/random_forest_predictions.csv",
        df=rf_df,
    )
