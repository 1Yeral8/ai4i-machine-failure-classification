"""Data preparation, model evaluation, and report plots for the AI4I project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"
FEATURE_COLUMNS = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)
TARGET_COLUMN = "Machine failure"
RANDOM_STATE = 42
FINAL_THRESHOLD = 0.50
VALIDATION_THRESHOLDS = (0.50, 0.40, 0.30)


def resolve_project_path(path: str | Path) -> Path:
    """Resolve absolute paths directly and relative paths from the repository root."""

    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


@dataclass(frozen=True)
class DataSplits:
    """Stratified train, validation, and test partitions."""

    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series


def load_dataset(data_path: str | Path | None = None) -> pd.DataFrame:
    """Load the bundled dataset, independent of the current working directory."""

    path = (
        resolve_project_path(data_path)
        if data_path is not None
        else DEFAULT_DATA_PATH
    )
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    dataframe = pd.read_csv(path)
    required_columns = {*FEATURE_COLUMNS, TARGET_COLUMN}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return dataframe


def split_dataset(dataframe: pd.DataFrame) -> DataSplits:
    """Create the original stratified 60/20/20 train/validation/test split."""

    X = dataframe.loc[:, FEATURE_COLUMNS]
    y = dataframe[TARGET_COLUMN]

    X_train_validation, X_test, y_train_validation, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_validation,
        y_train_validation,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_train_validation,
    )

    return DataSplits(
        X_train=X_train,
        X_validation=X_validation,
        X_test=X_test,
        y_train=y_train,
        y_validation=y_validation,
        y_test=y_test,
    )


def evaluate_predictions(
    y_true: pd.Series,
    probabilities: Any,
    threshold: float = FINAL_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate positive-class predictions at a fixed threshold."""

    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    return {
        "threshold": threshold,
        "confusion_matrix": matrix.tolist(),
        "accuracy": accuracy_score(y_true, predictions) * 100,
        "precision": precision_score(y_true, predictions) * 100,
        "recall": recall_score(y_true, predictions) * 100,
        "f1": f1_score(y_true, predictions) * 100,
    }


def _train_models(
    splits: DataSplits,
) -> tuple[dict[str, Any], dict[str, tuple[Any, Any]]]:
    """Fit the three existing estimators using training data only."""

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(splits.X_train)
    X_validation_scaled = scaler.transform(splits.X_validation)
    X_test_scaled = scaler.transform(splits.X_test)

    logistic_regression = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
    )
    logistic_regression.fit(X_train_scaled, splits.y_train)

    decision_tree = DecisionTreeClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    decision_tree.fit(splits.X_train, splits.y_train)

    random_forest = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    random_forest.fit(splits.X_train, splits.y_train)

    models = {
        "Logistic Regression": logistic_regression,
        "Decision Tree": decision_tree,
        "Random Forest": random_forest,
    }
    evaluation_features = {
        "Logistic Regression": (X_validation_scaled, X_test_scaled),
        "Decision Tree": (splits.X_validation, splits.X_test),
        "Random Forest": (splits.X_validation, splits.X_test),
    }
    return models, evaluation_features


def _evaluate_model(
    model: Any,
    features: Any,
    labels: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    probabilities = model.predict_proba(features)[:, 1]
    return evaluate_predictions(labels, probabilities, threshold)


def _print_evaluation(
    model_name: str,
    evaluation: dict[str, Any],
    dataset_name: str,
) -> None:
    print(
        f"{dataset_name} — {model_name} "
        f"(threshold={evaluation['threshold']:.2f})"
    )
    print("Confusion matrix [ [TN, FP], [FN, TP] ]:")
    print(evaluation["confusion_matrix"])
    print(
        "Accuracy: {accuracy:.2f}% | Precision: {precision:.2f}% | "
        "Recall: {recall:.2f}% | F1: {f1:.2f}%".format(**evaluation)
    )


def plot_failure_distribution(
    dataframe: pd.DataFrame,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    show: bool = False,
) -> Path:
    """Save the class distribution chart, creating its output directory."""

    destination = resolve_project_path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    counts = dataframe[TARGET_COLUMN].value_counts().reindex([0, 1], fill_value=0)

    figure, axis = plt.subplots(figsize=(7, 5))
    bars = axis.bar(
        ["No failure", "Failure"],
        counts.values,
        color=["#3478a8", "#e07a32"],
    )
    axis.set_title("Machine Failure Distribution")
    axis.set_xlabel("Failure status")
    axis.set_ylabel("Number of records")
    axis.grid(axis="y", alpha=0.25)
    axis.bar_label(bars, fmt="%.0f", padding=3)
    figure.tight_layout()

    output_path = destination / "machine_failure_distribution.png"
    figure.savefig(output_path, dpi=300)
    if show:
        plt.show()
    plt.close(figure)
    return output_path


def plot_model_comparison(
    comparison: pd.DataFrame,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    show: bool = False,
) -> Path:
    """Save the metric comparison chart under the correctly spelled name."""

    destination = resolve_project_path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    metrics = comparison.set_index("Model")[
        ["Precision (%)", "Recall (%)", "F1-Score (%)"]
    ]

    axis = metrics.plot(kind="bar", figsize=(10, 6))
    axis.set_title("Model Performance Comparison")
    axis.set_xlabel("Models")
    axis.set_ylabel("Score (%)")
    axis.set_ylim(0, 100)
    axis.tick_params(axis="x", labelrotation=0)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(title="Metrics")
    for bars in axis.containers:
        axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    figure = axis.get_figure()
    figure.tight_layout()

    output_path = destination / "model_metrics_comparison.png"
    figure.savefig(output_path, dpi=300)
    if show:
        plt.show()
    plt.close(figure)
    return output_path


def run_analysis(
    data_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    show_plots: bool = False,
) -> dict[str, Any]:
    """Run the original experiment without selecting models on the test set.

    Threshold checks are performed on the validation set. Final test metrics
    are calculated only afterward at the unchanged 0.50 threshold.
    """

    dataframe = load_dataset(data_path)
    splits = split_dataset(dataframe)
    models, evaluation_features = _train_models(splits)

    validation_evaluations: dict[str, dict[str, Any]] = {}
    logistic_features, _ = evaluation_features["Logistic Regression"]
    for threshold in VALIDATION_THRESHOLDS:
        evaluation = _evaluate_model(
            models["Logistic Regression"],
            logistic_features,
            splits.y_validation,
            threshold,
        )
        validation_evaluations[
            f"Logistic Regression @ {threshold:.2f}"
        ] = evaluation
        _print_evaluation("Logistic Regression", evaluation, "Validation")

    for model_name in ("Decision Tree", "Random Forest"):
        validation_features, _ = evaluation_features[model_name]
        evaluation = _evaluate_model(
            models[model_name],
            validation_features,
            splits.y_validation,
            FINAL_THRESHOLD,
        )
        validation_evaluations[model_name] = evaluation
        _print_evaluation(model_name, evaluation, "Validation")

    test_evaluations: dict[str, dict[str, Any]] = {}
    for model_name, model in models.items():
        _, test_features = evaluation_features[model_name]
        evaluation = _evaluate_model(
            model,
            test_features,
            splits.y_test,
            FINAL_THRESHOLD,
        )
        test_evaluations[model_name] = evaluation
        _print_evaluation(model_name, evaluation, "Test (fixed threshold)")

    comparison = pd.DataFrame(
        [
            {
                "Model": model_name,
                "Accuracy (%)": evaluation["accuracy"],
                "Precision (%)": evaluation["precision"],
                "Recall (%)": evaluation["recall"],
                "F1-Score (%)": evaluation["f1"],
            }
            for model_name, evaluation in test_evaluations.items()
        ]
    )
    print("\nTest-set model comparison (threshold fixed at 0.50):")
    print(comparison.round(2).to_string(index=False))

    destination = (
        resolve_project_path(output_dir)
        if output_dir is not None
        else DEFAULT_OUTPUT_DIR
    )
    destination.mkdir(parents=True, exist_ok=True)
    artifacts = (
        plot_failure_distribution(dataframe, destination, show=show_plots),
        plot_model_comparison(comparison, destination, show=show_plots),
    )
    print("\nFigures saved to:")
    for artifact in artifacts:
        print(f"- {artifact}")

    return {
        "comparison": comparison,
        "validation_evaluations": validation_evaluations,
        "test_evaluations": test_evaluations,
        "artifacts": artifacts,
    }
