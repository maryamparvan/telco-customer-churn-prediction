# Telco Customer Churn Prediction

## Project Overview

This project focuses on predicting customer churn using Machine Learning techniques. The goal is to identify customers who are likely to leave a telecommunications company by analyzing their service usage, account information, and customer characteristics.

Several classification models were implemented and evaluated to compare their performance, with particular attention to the F1-score and Recall metrics.

## Dataset

The dataset contains 7,043 customer records with information about:

- Customer demographics
- Services subscribed to
- Account information
- Contract details
- Monthly and total charges

The target variable is Churn, which indicates whether a customer has left the company (`Yes` or `No`).

## Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset and identify patterns related to customer churn.

Key findings:

- The dataset contains 1,869 customers who churned and 5,174 customers who stayed.
- Customers with month-to-month contracts showed a higher churn rate than customers with longer-term contracts.
- Fiber optic internet customers had a higher churn rate compared to DSL and customers without internet service.
- Customer tenure and contract type were among the important features related to churn prediction.

## Data Preprocessing

The following preprocessing steps were performed:

- Removed the `customerID` column.
- Converted `TotalCharges` to numeric format.
- Handled missing values.
- Separated features and target variable.
- Split the dataset into training and testing sets using an 80/20 ratio with stratification.
- Applied One-Hot Encoding to categorical features.
- Applied Standard Scaling to numerical features in the relevant models.

## Models and Evaluation

The following models and configurations were implemented and compared:

- Logistic Regression (Baseline)
- Logistic Regression + Scaling
- Logistic Regression + Balanced Class Weights
- Decision Tree (Baseline)
- Random Forest (Baseline)
- Decision Tree (Tuned)
- Random Forest (Tuned)
- Logistic Regression (Tuned)

Model performance was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Model Comparison

| Model | Accuracy | Precision | Recall | F1-score |
| Logistic Regression (Baseline) | 80.34% | 65.20% | 55.62% | 60.03% |
| Logistic Regression + Scaling | 80.20% | 64.89% | 55.35% | 59.74% |
| Logistic Regression + Balanced | 75.09% | 51.99% | 80.48% | 63.17% |
| Decision Tree (Baseline) | 79.77% | 66.79% | 47.33% | 55.40% |
| Random Forest (Baseline) | 78.64% | 61.81% | 51.07% | 55.93% |
| Decision Tree (Tuned) | 79.70% | 66.54% | 47.33% | 55.31% |
| Random Forest (Tuned) | 80.20% | 66.10% | 52.14% | 58.30% |
| Logistic Regression (Tuned) | 75.30% | 52.25% | 80.75% | 63.45% |

## Best Performing Model

The best F1-score was achieved by the tuned Logistic Regression model using balanced class weights and standardized numerical features.

Results:

- Accuracy: 75.30%
- Precision: 52.25%
- Recall: 80.75%
- F1-score: 63.45%

This model achieved the highest Recall and F1-score among the evaluated configurations, making it more effective at identifying customers who are likely to churn.

## Feature Importance

Feature importance was examined using the Decision Tree model.

The analysis highlighted features such as contract type, customer tenure, internet service, and billing-related information as important predictors in the model.

## Hyperparameter Tuning

GridSearchCV was used to optimize the Random Forest and Decision Tree models by testing different hyperparameter combinations and selecting the best configuration based on the F1-score.

Logistic Regression was also evaluated using different configurations, including class balancing and feature scaling.

## Project Structure


telco-customer-churn-prediction/
│
├── CustomerChurnPrediction.py
├── EDA.ipynb
├── churn.csv
├── results.csv
└── requirements.txt


## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Jupyter Notebook

## Future Improvements

- Further feature engineering.
- Experimenting with additional classification algorithms.
- Improving model performance through advanced hyperparameter tuning.
- Exploring additional techniques for handling class imbalance.

## Author

**Maryam Parvan**
