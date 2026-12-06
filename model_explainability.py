import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.inspection import permutation_importance

from data_preprocessing import load_data, clean_data
from feature_engineering import prepare_training_data

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

sns.set_theme(style="whitegrid")


def explain_model():
    """Explain the selected model using permutation importance."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = clean_data(load_data())

    _, X_test, _, y_test = prepare_training_data(df)

    cv_results = pd.read_csv(
        OUTPUT_DIR / "cross_validation_results.csv"
    )

    best_model = cv_results.sort_values(
        "roc_auc", ascending=False
    ).iloc[0]["Model"]

    filename = best_model.lower().replace(" ", "_")

    model = joblib.load(
        MODEL_DIR / f"{filename}.joblib"
    )

    importance = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=20,
        random_state=42,
        n_jobs=2
    )

    results = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": importance.importances_mean,
        "Std": importance.importances_std
    })

    results = results.sort_values(
        "Importance",
        ascending=False
    )

    results.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False
    )

    top_features = results.head(15).sort_values(
        "Importance"
    )

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.barh(
        top_features["Feature"],
        top_features["Importance"],
        xerr=top_features["Std"],
        color="steelblue",
        capsize=3
    )

    ax.axvline(0, color="gray", linestyle="--")

    ax.set_title(
        f"Feature Importance - {best_model}"
    )

    ax.set_xlabel("Mean Decrease in ROC-AUC")
    ax.set_ylabel("Customer Features")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "feature_importance.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nSelected model: {best_model}")

    print("\nTop 10 predictive features:")
    print(results.head(10).to_string(index=False))


if __name__ == "__main__":
    explain_model()
