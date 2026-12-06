import pandas as pd
from pathlib import Path

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/"
    "data/Telco-Customer-Churn.csv"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def load_data():
    """Load the IBM Telco Customer Churn dataset."""
    df = pd.read_csv(DATA_URL)
    print(f"Original dataset shape: {df.shape}")
    return df


def clean_data(df):
    """Clean and validate customer data."""
    df = df.copy()

    df.columns = df.columns.str.strip()

    df = df.drop_duplicates()

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    df.loc[
        (df["tenure"] == 0) &
        (df["TotalCharges"].isna()),
        "TotalCharges"
    ] = 0

    df = df.dropna(subset=["TotalCharges"])

    df["Churn"] = df["Churn"].map({
        "Yes": 1,
        "No": 0
    })

    assert df["customerID"].is_unique
    assert df["Churn"].isin([0, 1]).all()

    df = df.drop(columns=["customerID"])

    return df


def main():
    df = load_data()
    df = clean_data(df)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = DATA_DIR / "cleaned_churn.csv"

    df.to_csv(output_path, index=False)

    print(f"Cleaned dataset shape: {df.shape}")
    print(f"Missing values: {df.isna().sum().sum()}")
    print(f"Churn rate: {df['Churn'].mean():.2%}")
    print(f"Dataset saved to: {output_path}")


if __name__ == "__main__":
    main()

