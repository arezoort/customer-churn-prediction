# Customer Churn Prediction & Analytics

An end-to-end machine learning project focused on predicting customer churn, identifying key retention factors, and supporting data-driven business decisions.

## Live Interactive Dashboard

[View Customer Churn Dashboard](https://arezoort.github.io/customer-churn-prediction/churn_dashboard.html)

The dashboard provides:

- Customer churn and retention KPIs
- Interactive machine learning model comparison
- Feature importance analysis
- Customer churn analysis
- Business recommendations

## Business Objectives

- Identify customers at risk of churn.
- Understand key factors associated with customer retention.
- Compare multiple machine learning algorithms.
- Support targeted customer retention strategies.
- Translate analytical findings into actionable business insights.

## Dataset

This project uses the publicly available IBM Telco Customer Churn dataset.

[Original Dataset](https://github.com/IBM/telco-customer-churn-on-icp4d)

| Metric | Value |
|---|---:|
| Total Customers | 7,043 |
| Churned Customers | 1,869 |
| Retained Customers | 5,174 |
| Churn Rate | 26.54% |

## Technologies & Tools

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Joblib
- GitHub Actions
- GitHub Pages
- HTML, CSS and JavaScript

## Project Workflow

1. Data Collection
2. Data Cleaning and Validation
3. Exploratory Data Analysis
4. Feature Engineering
5. Data Preprocessing Pipeline
6. Machine Learning Model Training
7. Stratified Cross-Validation
8. Model Evaluation
9. Model Explainability
10. Business Insights and Visualization
11. Automated Pipeline Execution

## Feature Engineering

Additional customer features were created to capture customer behavior and service usage:

- Average Monthly Spend
- Total Services
- New Customer Indicator
- Customer Tenure Group

The preprocessing pipeline includes missing value imputation, numerical feature scaling, and one-hot encoding.

Preprocessing is fitted within the training pipeline to prevent data leakage.

## Machine Learning Models

Three classification algorithms were implemented and evaluated:

- Logistic Regression
- Random Forest
- XGBoost

The dataset was divided into stratified training and testing sets using an 80/20 split.

Five-fold stratified cross-validation was applied to the training data.

## Model Performance

### Test Set Results

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Accuracy | 73.31% | 76.86% | 79.28% |
| Precision | 49.83% | 54.63% | 63.95% |
| Recall | 79.14% | 75.67% | 50.27% |
| F1-Score | 61.16% | 63.45% | 56.29% |
| ROC-AUC | 84.20% | 84.30% | 84.33% |
| Average Precision | 63.61% | 64.95% | 64.79% |

### Cross-Validation ROC-AUC

| Model | Mean ROC-AUC |
|---|---:|
| Logistic Regression | 84.58% |
| Random Forest | 84.63% |
| XGBoost | 84.39% |

## Selected Model: Random Forest

Random Forest was selected based on its mean cross-validation ROC-AUC.

Key results:

- Cross-validation ROC-AUC: 84.63%
- Test ROC-AUC: 84.30%
- Recall: 75.67%
- F1-Score: 63.45%

The model identifies approximately 76% of actual churned customers in the test dataset.

The differences in ROC-AUC between the three models are small. Model selection should also consider business costs and retention objectives.

## Model Explainability

Permutation Importance was applied to the selected model to identify influential predictive features.

The most important features include:

1. Contract Type
2. Customer Tenure
3. Internet Service
4. Total Charges
5. Customer Tenure Group
6. Online Security
7. New Customer Indicator
8. Technical Support

Feature importance indicates predictive relevance rather than causal relationships.

## Key Business Insights

- Month-to-month customers exhibit higher churn rates than customers with long-term contracts.
- Customers without technical support show higher churn rates.
- Fiber optic customers exhibit higher churn rates than DSL customers.
- Customers without online security services are associated with higher churn rates.
- Customer tenure is an important predictor of churn.

## Business Recommendations

- Develop targeted retention campaigns for high-risk customers.
- Offer incentives for long-term contracts.
- Investigate service quality and customer satisfaction.
- Improve customer onboarding and early-stage engagement.
- Promote technical support and online security services.
- Evaluate retention strategies through controlled A/B testing.

These recommendations are hypotheses based on observed associations and require business validation.

## Automated Machine Learning Pipeline

GitHub Actions automates:

- Dependency installation
- Data preprocessing
- Exploratory data analysis
- Model training
- Model evaluation
- Feature importance analysis
- Artifact generation

The pipeline generates trained models, statistical reports, and analytical visualizations.

[View Pipeline Executions](https://github.com/arezoort/customer-churn-prediction/actions)

Generated artifacts are available for 30 days after each successful workflow execution.

## Repository Structure

    customer-churn-prediction/
    ├── .github/workflows/
    │   └── ml_pipeline.yml
    ├── data_preprocessing.py
    ├── exploratory_analysis.py
    ├── feature_engineering.py
    ├── train_models.py
    ├── evaluate_models.py
    ├── model_explainability.py
    ├── churn_dashboard.html
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## How to Run

Clone the repository:

    git clone https://github.com/arezoort/customer-churn-prediction.git
    cd customer-churn-prediction

Install dependencies:

    pip install -r requirements.txt

Execute the pipeline:

    python data_preprocessing.py
    python exploratory_analysis.py
    python train_models.py
    python evaluate_models.py
    python model_explainability.py

Alternatively, run the automated workflow through GitHub Actions.

## Project Limitations

- The dataset represents a historical customer snapshot.
- Model performance may differ on new customer populations.
- Predictive associations do not establish causality.
- Production deployment would require monitoring, threshold optimization, and periodic model retraining.

## Skills Demonstrated

- Data Science
- Machine Learning
- Predictive Analytics
- Data Mining
- Statistical Analysis
- Feature Engineering
- Exploratory Data Analysis
- Explainable AI
- Data Visualization
- Business Analytics
- Workflow Automation

## Author

**Arezoo Zare**

Software Engineer | Data Science & Analytics | Business Intelligence

[GitHub Profile](https://github.com/arezoort)
