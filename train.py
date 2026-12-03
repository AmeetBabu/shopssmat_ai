"""Training and evaluation pipeline for the ShopSmart purchase prediction project."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DATA_PATH = Path("data/online_shoppers_intention.csv")
OUTPUT_DIR = Path("outputs")
MODEL_PATH = OUTPUT_DIR / "shopsmart_pruned_dt.joblib"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
BENCHMARK_F1 = 0.55
RANDOM_STATE = 42

CATEGORICAL_FEATURES = [
    "Month",
    "VisitorType",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    """Load the ShopSmart dataset, convert booleans, and drop exact duplicates."""
    raw_df = pd.read_csv(csv_path)
    summary = {
        "raw_rows": int(len(raw_df)),
        "raw_columns": int(raw_df.shape[1]),
        "missing_values": int(raw_df.isnull().sum().sum()),
        "duplicate_rows_removed": int(raw_df.duplicated().sum()),
    }

    clean_df = raw_df.drop_duplicates().reset_index(drop=True)
    clean_df["Weekend"] = clean_df["Weekend"].astype(int)
    clean_df["Revenue"] = clean_df["Revenue"].astype(int)

    summary["clean_rows"] = int(len(clean_df))
    summary["positive_class_count"] = int(clean_df["Revenue"].sum())
    summary["negative_class_count"] = int((clean_df["Revenue"] == 0).sum())

    X = clean_df.drop(columns=["Revenue"])
    y = clean_df["Revenue"]
    return X, y, summary


def build_preprocessor(feature_columns: pd.Index) -> ColumnTransformer:
    """Create a ColumnTransformer encoding nominal features and passing numeric ones."""
    numerical_features = [col for col in feature_columns if col not in CATEGORICAL_FEATURES]
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numerical", "passthrough", numerical_features),
        ]
    )


def evaluate_classifier(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float | int | list[list[int]]]:
    """Evaluate a fitted classification pipeline on train and test splits."""
    train_preds = pipeline.predict(X_train)
    test_preds = pipeline.predict(X_test)
    test_probs = pipeline.predict_proba(X_test)[:, 1]
    tree = pipeline.named_steps["classifier"]

    return {
        "train_f1": round(float(f1_score(y_train, train_preds)), 4),
        "test_f1": round(float(f1_score(y_test, test_preds)), 4),
        "test_precision": round(float(precision_score(y_test, test_preds)), 4),
        "test_recall": round(float(recall_score(y_test, test_preds)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "tree_depth": int(tree.get_depth()),
        "tree_leaves": int(tree.get_n_leaves()),
        "confusion_matrix": confusion_matrix(y_test, test_preds).tolist(),
    }


def compute_pruning_alphas(
    X_train_encoded: np.ndarray,
    y_train: pd.Series,
    max_candidates: int = 20,
) -> list[float]:
    """Compute representative cost-complexity pruning alphas from encoded training data."""
    path = DecisionTreeClassifier(random_state=RANDOM_STATE).cost_complexity_pruning_path(
        X_train_encoded, y_train
    )
    alphas = np.unique(path.ccp_alphas)
    alphas = alphas[(alphas >= 0.0) & (alphas <= 0.005)]
    if len(alphas) == 0:
        return [0.0]
    indices = np.linspace(0, len(alphas) - 1, min(max_candidates, len(alphas)), dtype=int)
    return [float(a) for a in alphas[indices]]


def save_diagnostic_plots(
    pruned_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_results: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Save confusion matrix, pruning curve, feature importance, and tree diagram."""
    output_dir.mkdir(parents=True, exist_ok=True)
    y_pred = pruned_pipeline.predict(X_test)

    # 1. Confusion matrix
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["No Purchase", "Purchase"],
        cmap="Blues",
        ax=ax,
    )
    ax.set_title("Pruned Decision Tree - Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. Cost-complexity pruning curve (best CV F1 per ccp_alpha)
    alpha_curve = (
        cv_results.groupby("param_ccp_alpha")["mean_test_score"]
        .max()
        .reset_index()
        .sort_values("param_ccp_alpha")
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(
        alpha_curve["param_ccp_alpha"],
        alpha_curve["mean_test_score"],
        marker="o",
        linewidth=1.5,
    )
    ax.axhline(BENCHMARK_F1, color="crimson", linestyle="--", label=f"Benchmark F1 ({BENCHMARK_F1})")
    ax.set_xlabel("Cost-Complexity Alpha (ccp_alpha)")
    ax.set_ylabel("5-Fold CV F1 Score")
    ax.set_title("Effect of Post-Pruning (ccp_alpha) on Validation F1")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "pruning_curve.png", dpi=150)
    plt.close(fig)

    # 3. Top feature importances
    preprocessor = pruned_pipeline.named_steps["preprocessor"]
    tree = pruned_pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    importances = (
        pd.Series(tree.feature_importances_, index=feature_names)
        .sort_values(ascending=False)
        .head(12)
        .iloc[::-1]
    )
    fig, ax = plt.subplots(figsize=(7.5, 5))
    importances.plot(kind="barh", color="teal", ax=ax)
    ax.set_xlabel("Gini Importance")
    ax.set_title("Top 12 Feature Importances (Pruned Decision Tree)")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close(fig)

    # 4. Visualized pruned tree (top levels for readability)
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        tree,
        feature_names=list(feature_names),
        class_names=["No Purchase", "Purchase"],
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Pruned Decision Tree (Top 3 Levels Shown)")
    fig.tight_layout()
    fig.savefig(output_dir / "decision_tree_top3.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """Run the full training, pruning, evaluation, and artifact export pipeline."""
    X, y, data_summary = load_and_clean_data(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # Baseline unpruned Decision Tree
    baseline_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X.columns)),
            ("classifier", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ]
    )
    baseline_pipeline.fit(X_train, y_train)
    baseline_metrics = evaluate_classifier(baseline_pipeline, X_train, y_train, X_test, y_test)

    # Tuned & pruned Decision Tree (pre-pruning + post-pruning via ccp_alpha)
    preprocessor = build_preprocessor(X.columns)
    X_train_encoded = preprocessor.fit_transform(X_train)
    candidate_alphas = compute_pruning_alphas(X_train_encoded, y_train)

    param_grid = {
        "ccp_alpha": candidate_alphas,
        "max_depth": [4, 5, 6, 8, None],
        "min_samples_leaf": [10, 20, 30],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid_search = GridSearchCV(
        estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=1,
    )
    grid_search.fit(X_train_encoded, y_train)

    best_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", grid_search.best_estimator_),
        ]
    )
    pruned_metrics = evaluate_classifier(best_pipeline, X_train, y_train, X_test, y_test)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    save_diagnostic_plots(
        pruned_pipeline=best_pipeline,
        X_test=X_test,
        y_test=y_test,
        cv_results=pd.DataFrame(grid_search.cv_results_),
        output_dir=OUTPUT_DIR,
    )

    best_params = {
        k: float(v) if isinstance(v, (np.floating, float)) else v
        for k, v in grid_search.best_params_.items()
    }
    report_summary = {
        "data_summary": data_summary,
        "benchmark_f1": BENCHMARK_F1,
        "baseline_unpruned": baseline_metrics,
        "pruned_best_params": best_params,
        "pruned_cv_f1": round(float(grid_search.best_score_), 4),
        "pruned_model": pruned_metrics,
        "meets_benchmark": bool(pruned_metrics["test_f1"] >= BENCHMARK_F1),
    }
    METRICS_PATH.write_text(json.dumps(report_summary, indent=2), encoding="utf-8")

    print("=== ShopSmart Purchase Prediction Summary ===")
    print(f"Dataset: {data_summary['raw_rows']} raw -> {data_summary['clean_rows']} unique sessions")
    print(
        f"Baseline (Unpruned) -> Train F1: {baseline_metrics['train_f1']:.4f}, "
        f"Test F1: {baseline_metrics['test_f1']:.4f}, "
        f"Depth: {baseline_metrics['tree_depth']}, Leaves: {baseline_metrics['tree_leaves']}"
    )
    print(f"Best Pruning Params -> {best_params} (5-fold CV F1: {grid_search.best_score_:.4f})")
    print(
        f"Pruned Decision Tree -> Train F1: {pruned_metrics['train_f1']:.4f}, "
        f"Test F1: {pruned_metrics['test_f1']:.4f}, "
        f"Depth: {pruned_metrics['tree_depth']}, Leaves: {pruned_metrics['tree_leaves']}"
    )
    print(f"Benchmark Target (F1 >= {BENCHMARK_F1}): {'PASSED' if report_summary['meets_benchmark'] else 'FAILED'}")
    print("\nClassification Report (Pruned Model on Test Set):")
    print(
        classification_report(
            y_test,
            best_pipeline.predict(X_test),
            target_names=["No Purchase", "Purchase"],
        )
    )


if __name__ == "__main__":
    main()
