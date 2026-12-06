import pandas as pd
import joblib
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

from xgboost import XGBClassifier

from data_preprocessing import load_data, clean_data
from feature_engineering import (
    prepare_training_data,
    build_preprocessor
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

RANDOM_STATE = 42


def get_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }


def train_models():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = clean_data(load_data())

    X_train, X_test, y_train, y_test = (
        prepare_training_data(df)
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision"
    }

    results = []

    for name, model in get_models().items():

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", model)
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            error_score="raise"
        )

        result = {"Model": name}

        for metric in scoring:
            values = scores[f"test_{metric}"]
            result[metric] = values.mean()
            result[f"{metric}_std"] = values.std()

        results.append(result)

        pipeline.fit(X_train, y_train)

        filename = name.lower().replace(" ", "_")

        joblib.dump(
            pipeline,
            MODEL_DIR / f"{filename}.joblib"
        )

        print(f"{name} trained successfully.")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "roc_auc",
        ascending=False
    )

    results_df.to_csv(
        OUTPUT_DIR / "cross_validation_results.csv",
        index=False
    )

    best_model = results_df.iloc[0]["Model"]

    print("\nCross-validation results:")
    print(results_df.round(4))

    print(f"\nBest model by ROC-AUC: {best_model}")


if __name__ == "__main__":
    train_models()
