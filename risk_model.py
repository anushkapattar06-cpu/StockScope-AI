"""Random Forest classification of forward realized-volatility risk bands."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit


RISK_CATEGORIES = ("Lower", "Moderate", "Higher")
RISK_HORIZON = 20
BASELINE_FEATURE_COLUMNS = (
    "Daily_Return",
    "Log_Return",
    "SMA_20",
    "SMA_50",
    "EMA_20",
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "BB_Upper",
    "BB_Lower",
    "Volatility_20",
)
FEATURE_COLUMNS = (
    "daily_return",
    "log_return",
    "volatility_5",
    "volatility_20",
    "momentum_5",
    "momentum_20",
    "rsi_centered",
    "trend_gap_20",
    "trend_gap_50",
    "macd_gap",
    "band_width",
)


@dataclass
class RiskModelResult:
    """Walk-forward metrics and latest risk classification from a trained forest."""

    latest_prediction: str
    latest_probabilities: dict[str, float]
    as_of: pd.Timestamp
    horizon: int
    test_dates: pd.DatetimeIndex
    actual: np.ndarray
    predicted: np.ndarray
    confusion: np.ndarray
    metrics: dict[str, float]
    per_class_metrics: dict[str, dict[str, float | int]]
    baseline_metrics: dict[str, float]
    selected_parameters: dict[str, int | str | None]
    training_distribution: dict[str, int]
    distribution: dict[str, int]
    train_sizes: tuple[int, ...]
    fold_count: int
    test_size: int


def _risk_category(annualized_volatility: float) -> str:
    if annualized_volatility < 0.20:
        return "Lower"
    if annualized_volatility < 0.40:
        return "Moderate"
    return "Higher"


def _engineered_features(features: pd.DataFrame) -> pd.DataFrame:
    """Build stationary, trailing-only predictors from existing indicators."""
    close = pd.to_numeric(features["Close"], errors="coerce")
    daily_returns = pd.to_numeric(features["Daily_Return"], errors="coerce")
    return pd.DataFrame(
        {
            "daily_return": daily_returns,
            "log_return": pd.to_numeric(features["Log_Return"], errors="coerce"),
            "volatility_5": (
                daily_returns.rolling(5, min_periods=5).std() * np.sqrt(252)
            ),
            "volatility_20": pd.to_numeric(
                features["Volatility_20"], errors="coerce"
            ),
            "momentum_5": close.pct_change(5),
            "momentum_20": close.pct_change(20),
            "rsi_centered": (
                pd.to_numeric(features["RSI_14"], errors="coerce") - 50
            )
            / 50,
            "trend_gap_20": close / features["SMA_20"] - 1,
            "trend_gap_50": close / features["SMA_50"] - 1,
            "macd_gap": (
                features["MACD"] - features["MACD_Signal"]
            )
            / close,
            "band_width": (
                features["BB_Upper"] - features["BB_Lower"]
            )
            / close,
        },
        index=features.index,
    )


def _macro_f1_scorer(estimator: RandomForestClassifier, x: np.ndarray, y: np.ndarray) -> float:
    """Score all risk categories, including any absent in a validation fold."""
    return float(
        f1_score(
            y,
            estimator.predict(x),
            labels=list(RISK_CATEGORIES),
            average="macro",
            zero_division=0,
        )
    )


def _metric_summary(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> tuple[dict[str, float], dict[str, dict[str, float | int]]]:
    precision, recall, f1, support = precision_recall_fscore_support(
        actual,
        predicted,
        labels=list(RISK_CATEGORIES),
        average=None,
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(np.mean(precision)),
        "recall": float(np.mean(recall)),
        "f1": float(np.mean(f1)),
    }
    per_class_metrics = {
        category: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, category in enumerate(RISK_CATEGORIES)
    }
    return metrics, per_class_metrics


def _search(horizon: int, folds: int) -> GridSearchCV:
    return GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid={
            "class_weight": ["balanced", "balanced_subsample"],
            "max_depth": [8, None],
            "min_samples_leaf": [5],
            "max_features": ["sqrt"],
            "n_estimators": [100],
        },
        scoring=_macro_f1_scorer,
        cv=TimeSeriesSplit(n_splits=folds, gap=horizon),
        n_jobs=1,
        refit=True,
    )


def train_random_forest_risk(
    features: pd.DataFrame,
    horizon: int = RISK_HORIZON,
) -> RiskModelResult:
    """Tune and evaluate risk classification with nested, purged time folds.

    Each label is the annualized volatility category of the next ``horizon``
    observed returns. Labels use the existing 20% and 40% cutoffs. The evaluation
    uses outer walk-forward folds; each fold tunes parameters only on earlier
    observations, with a second purged time split for inner validation.
    """
    if horizon < 2:
        raise ValueError("Risk prediction horizon must be at least two sessions.")
    if features.empty or "Close" not in features.columns:
        raise ValueError("Closing prices are required to create risk labels.")
    missing_features = [
        name for name in BASELINE_FEATURE_COLUMNS if name not in features.columns
    ]
    if missing_features:
        raise ValueError(
            "Technical indicators are missing: " + ", ".join(missing_features) + "."
        )
    if not features.index.is_monotonic_increasing or features.index.has_duplicates:
        raise ValueError("Risk model data must have unique, chronological dates.")

    prices = pd.to_numeric(features["Close"], errors="coerce").to_numpy(dtype=float)
    if (
        len(prices) <= horizon
        or not np.isfinite(prices).all()
        or np.any(prices <= 0)
    ):
        raise ValueError(
            f"At least {horizon + 1} finite, positive closing prices are required."
        )

    baseline_frame = features.loc[:, list(BASELINE_FEATURE_COLUMNS)].apply(
        pd.to_numeric, errors="coerce"
    )
    engineered_frame = _engineered_features(features)
    if not np.isfinite(engineered_frame.to_numpy(dtype=float)[-1]).all():
        raise ValueError(
            "The latest technical indicators are incomplete; load more history."
        )

    target_count = len(prices) - horizon
    labels = np.empty(target_count, dtype=object)
    for position in range(target_count):
        forward_prices = prices[position : position + horizon + 1]
        forward_returns = forward_prices[1:] / forward_prices[:-1] - 1
        annualized_volatility = float(
            np.std(forward_returns, ddof=1) * np.sqrt(252)
        )
        labels[position] = _risk_category(annualized_volatility)

    baseline_values = baseline_frame.to_numpy(dtype=float)[:target_count]
    engineered_values = engineered_frame.to_numpy(dtype=float)[:target_count]
    valid_rows = (
        np.isfinite(baseline_values).all(axis=1)
        & np.isfinite(engineered_values).all(axis=1)
    )
    baseline_values = baseline_values[valid_rows]
    engineered_values = engineered_values[valid_rows]
    sample_labels = labels[valid_rows]
    sample_dates = features.index[:target_count][valid_rows]

    if len(sample_labels) < 480:
        raise ValueError(
            "At least 480 complete labeled sessions are required for purged "
            "walk-forward tuning. Choose a longer date range."
        )

    baseline_actual: list[str] = []
    baseline_predicted: list[str] = []
    tuned_actual: list[str] = []
    tuned_predicted: list[str] = []
    validation_dates: list[pd.Timestamp] = []
    train_sizes: list[int] = []
    outer_folds = TimeSeriesSplit(n_splits=3, gap=horizon)

    for train_indices, test_indices in outer_folds.split(engineered_values):
        baseline_model = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )
        baseline_model.fit(
            baseline_values[train_indices],
            sample_labels[train_indices],
        )
        baseline_predictions = baseline_model.predict(baseline_values[test_indices])

        tuned_search = _search(horizon, folds=2)
        tuned_search.fit(
            engineered_values[train_indices],
            sample_labels[train_indices],
        )
        tuned_predictions = tuned_search.predict(engineered_values[test_indices])

        baseline_actual.extend(sample_labels[test_indices].tolist())
        baseline_predicted.extend(baseline_predictions.tolist())
        tuned_actual.extend(sample_labels[test_indices].tolist())
        tuned_predicted.extend(tuned_predictions.tolist())
        validation_dates.extend(sample_dates[test_indices].tolist())
        train_sizes.append(len(train_indices))

    baseline_actual_values = np.asarray(baseline_actual, dtype=object)
    baseline_predicted_values = np.asarray(baseline_predicted, dtype=object)
    actual_values = np.asarray(tuned_actual, dtype=object)
    predicted_values = np.asarray(tuned_predicted, dtype=object)
    baseline_metrics, _ = _metric_summary(
        baseline_actual_values,
        baseline_predicted_values,
    )
    metrics, per_class_metrics = _metric_summary(actual_values, predicted_values)
    matrix = confusion_matrix(
        actual_values,
        predicted_values,
        labels=list(RISK_CATEGORIES),
    )

    final_search = _search(horizon, folds=3)
    final_search.fit(engineered_values, sample_labels)
    final_model = final_search.best_estimator_
    latest_features = engineered_frame.iloc[[-1]].to_numpy(dtype=float)
    latest_prediction = str(final_model.predict(latest_features)[0])
    latest_probabilities = {
        str(category): float(probability)
        for category, probability in zip(
            final_model.classes_,
            final_model.predict_proba(latest_features)[0],
        )
    }

    distribution = {
        category: int(np.count_nonzero(actual_values == category))
        for category in RISK_CATEGORIES
    }
    training_distribution = {
        category: int(np.count_nonzero(sample_labels == category))
        for category in RISK_CATEGORIES
    }
    return RiskModelResult(
        latest_prediction=latest_prediction,
        latest_probabilities=latest_probabilities,
        as_of=pd.Timestamp(features.index[-1]),
        horizon=horizon,
        test_dates=pd.DatetimeIndex(validation_dates),
        actual=actual_values,
        predicted=predicted_values,
        confusion=matrix,
        metrics=metrics,
        per_class_metrics=per_class_metrics,
        baseline_metrics=baseline_metrics,
        selected_parameters=final_search.best_params_,
        training_distribution=training_distribution,
        distribution=distribution,
        train_sizes=tuple(train_sizes),
        fold_count=len(train_sizes),
        test_size=len(actual_values),
    )
