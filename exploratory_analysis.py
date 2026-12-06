import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from data_preprocessing import load_data, clean_data

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

sns.set_theme(style="whitegrid")


def analyze_churn(df):
    """Analyze customer churn across key features."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nDataset summary:")
    print(df.describe(include="all"))

    print(f"\nOverall churn rate: {df['Churn'].mean():.2%}")

    features = [
        "Contract",
        "InternetService",
        "PaymentMethod",
        "SeniorCitizen",
        "TechSupport",
        "OnlineSecurity"
    ]

    for feature in features:
        summary = (
            df.groupby(feature)["Churn"]
            .agg(["count", "sum", "mean"])
            .rename(columns={
                "count": "customers",
                "sum": "churned_customers",
                "mean": "churn_rate"
            })
            .sort_values("churn_rate", ascending=False)
        )

        summary.to_csv(
            OUTPUT_DIR / f"churn_by_{feature.lower()}.csv"
        )

        plt.figure(figsize=(10, 5))

        sns.barplot(
            x=summary.index.astype(str),
            y=summary["churn_rate"] * 100
        )

        plt.title(f"Customer Churn by {feature}")
        plt.xlabel(feature)
        plt.ylabel("Churn Rate (%)")
        plt.xticks(rotation=20)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"churn_by_{feature.lower()}.png",
            dpi=150
        )

        plt.close()

    for feature in ["tenure", "MonthlyCharges", "TotalCharges"]:
        plt.figure(figsize=(9, 5))

        sns.histplot(
            data=df,
            x=feature,
            hue="Churn",
            stat="density",
            common_norm=False,
            element="step",
            bins=30
        )

        plt.title(f"{feature} Distribution by Churn")
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{feature.lower()}_distribution.png",
            dpi=150
        )

        plt.close()

    print("\nExploratory analysis completed.")
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    data = clean_data(load_data())
    analyze_churn(data)
