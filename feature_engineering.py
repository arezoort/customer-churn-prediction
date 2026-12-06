import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split


def create_features(df):
    """Create business-oriented customer features."""

    df = df.copy()

    df["AverageMonthlySpend"] = (
        df["TotalCharges"] / df["tenure"].clip(lower=1)
    )

    service_columns = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    df["TotalServices"] = (
        df[service_columns].eq("Yes").sum(axis=1)
    )

    df["IsNewCustomer"] = (
        df["tenure"] <= 12
    ).astype(int)

    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, float("inf")],
        labels=[
            "0-12 months",
            "13-24 months",
            "25-48 months",
            "49+ months"
        ]
    ).astype(str)

    return df


def build_preprocessor(X):
    """Build a reusable preprocessing pipeline."""

    numeric_features = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude="number"
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline,
         categorical_features)
    ])


def prepare_training_data(df):
    """Create stratified training and testing datasets."""

    df = create_features(df)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
