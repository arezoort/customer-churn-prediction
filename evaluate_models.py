import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

from data_preprocessing import load_data, clean_data
from feature_engineering import prepare_training_data

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

sns.set_theme(style="whitegrid")


def evaluate_models():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = clean_data(load_data())

    _, X_test, _, y_test = prepare_training_data(df)

    model_names = {
        "Logistic Regression": "logistic_regression",
        "Random Forest": "random_forest",
        "XGBoost": "xgboost"
    }

    cv_results = pd.read_csv(
        OUTPUT_DIR / "cross_validation_results.csv"
    )

    best_model = cv_results.sort_values(
        "roc_auc", ascending=False
    ).iloc[0]["Model"]

    results = []

    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
    fig_pr, ax_pr = plt.subplots(figsize=(8, 6))

    for name, filename in model_names.items():

        model = joblib.load(
            MODEL_DIR / f"{filename}.joblib"
        )

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, probabilities)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(y_test, predictions),
            "F1": f1_score(y_test, predictions),
            "ROC_AUC": auc,
            "Average_Precision": average_precision_score(
                y_test, probabilities
            ),
            "Selected_by_CV": name == best_model
        })

        cm = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        )

        plt.figure(figsize=(6, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Retained", "Churned"],
            yticklabels=["Retained", "Churned"]
        )

        plt.title(f"Confusion Matrix - {name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{filename}_confusion_matrix.png",
            dpi=150
        )

        plt.close()

        fpr, tpr, _ = roc_curve(y_test, probabilities)

        ax_roc.plot(
            fpr, tpr,
            label=f"{name} (AUC={auc:.3f})"
        )

        precision, recall, _ = precision_recall_curve(
            y_test, probabilities
        )

        ax_pr.plot(recall, precision, label=name)

    ax_roc.plot([0, 1], [0, 1], "--")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve Comparison")
    ax_roc.legend()

    fig_roc.tight_layout()
    fig_roc.savefig(
        OUTPUT_DIR / "roc_curve_comparison.png",
        dpi=150
    )

    ax_pr.axhline(
        y_test.mean(),
        linestyle="--",
        label="Baseline"
    )

    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Comparison")
    ax_pr.legend()

    fig_pr.tight_layout()
    fig_pr.savefig(
        OUTPUT_DIR / "precision_recall_comparison.png",
        dpi=150
    )

    plt.close("all")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "model_evaluation_results.csv",
        index=False
    )

    print("\nTest set evaluation:")
    print(results_df.round(4))

    print(f"\nSelected model based on CV: {best_model}")


if __name__ == "__main__":
    evaluate_models()
