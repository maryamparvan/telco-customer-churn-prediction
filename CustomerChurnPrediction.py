import pandas as pd
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

data = pd.read_csv("./churn.csv")
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
data["TotalCharges"] = data["TotalCharges"].fillna(0)

data = data.drop(columns="customerID")
x = data.drop(columns="Churn")
y = data["Churn"]

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2, random_state=4, stratify=y)


categorical_cols = x_train.select_dtypes(include=["object", "string", "category"]).columns
numerical_cols = x_train.select_dtypes(include=["number"]).columns


encoder = OneHotEncoder(handle_unknown="ignore")
x_train_encoded = encoder.fit_transform(x_train[categorical_cols])
x_test_encoded = encoder.transform(x_test[categorical_cols])

X_train_final = hstack([x_train[numerical_cols].values, x_train_encoded])
X_test_final = hstack([ x_test[numerical_cols].values, x_test_encoded])


logistic = LogisticRegression(max_iter=5000)
logistic.fit(X_train_final, y_train)
y_pred_logistic = logistic.predict(X_test_final)

Dtree = DecisionTreeClassifier(criterion="entropy",max_depth=6)
Dtree.fit(X_train_final,y_train)
y_pred_Dtree = Dtree.predict(X_test_final)

rf = RandomForestClassifier(n_estimators=100, random_state=4)
rf.fit(X_train_final, y_train)
y_pred_rf = rf.predict(X_test_final)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train[numerical_cols])
x_test_scaled = scaler.transform(x_test[numerical_cols])
X_train_scaled_final = hstack([x_train_scaled, x_train_encoded])
X_test_scaled_final = hstack([x_test_scaled, x_test_encoded])

logistic_scaled = LogisticRegression(max_iter=5000)
logistic_scaled.fit(X_train_scaled_final, y_train)
y_pred_scaled = logistic_scaled.predict(X_test_scaled_final)

logistic_balanced = LogisticRegression(max_iter=5000, class_weight="balanced")
logistic_balanced.fit(X_train_final, y_train)
y_pred_balanced = logistic_balanced.predict(X_test_final)

f1_scorer = make_scorer(metrics.f1_score, pos_label="Yes")

param_grid_logistic = {
    "C": [0.1, 1, 10, 100],
    "solver": ["liblinear", "lbfgs"]
}
grid_logistic = GridSearchCV(
    estimator=logistic,
    param_grid=param_grid_logistic,
    cv=3,
    scoring=f1_scorer,
    n_jobs=3,
    verbose=1
)
grid_logistic.fit(X_train_final, y_train)
best_logistic = grid_logistic.best_estimator_
y_pred_best_logistic = best_logistic.predict(X_test_final)

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=3,
    scoring=f1_scorer,
    n_jobs=3,
    verbose=1
)
grid_search.fit(X_train_final, y_train)
best_rf = grid_search.best_estimator_
y_pred_best_rf = best_rf.predict(X_test_final)

param_grid_Dtree = {
    "criterion": ["entropy"],
    "max_depth": [6, 10, 15]
}
grid_Dtree = GridSearchCV(
    estimator=Dtree,
    param_grid=param_grid_Dtree,
    cv=3,
    scoring=f1_scorer,
    n_jobs=3,
    verbose=1
)
grid_Dtree.fit(X_train_final, y_train)
best_Dtree = grid_Dtree.best_estimator_
y_pred_best_Dtree = best_Dtree.predict(X_test_final)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", logistic)
])
param_grid_logistic = {
    "preprocessor__num": [StandardScaler(), "passthrough"],
    "model__C": [0.1, 1, 10, 100],
    "model__class_weight": [None, "balanced"],
    "model__solver" : ["lbfgs","liblinear"]
}
grid_logistic = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid_logistic,
    cv=3,
    scoring=f1_scorer,
    n_jobs=3,
    verbose=1
)
grid_logistic.fit(x_train, y_train)

best_logistic = grid_logistic.best_estimator_
y_pred_best_logistic = best_logistic.predict(x_test)

results = pd.DataFrame([
    {
        "Model": "Logistic Regression (Baseline)",
        "Accuracy": metrics.accuracy_score(y_test,y_pred_logistic),
        "Precision":metrics.precision_score(y_test, y_pred_logistic, pos_label="Yes"),
        "Recall":metrics.recall_score(y_test, y_pred_logistic, pos_label="Yes"),
        "F1": metrics.f1_score(y_test, y_pred_logistic, pos_label="Yes")
    },
    {
        "Model": "Logistic Regression + Scaling",
        "Accuracy":  metrics.accuracy_score(y_test, y_pred_scaled),
        "Precision":  metrics.precision_score(y_test, y_pred_scaled, pos_label="Yes"),
        "Recall":  metrics.recall_score(y_test, y_pred_scaled, pos_label="Yes"),
        "F1":  metrics.f1_score(y_test, y_pred_scaled, pos_label="Yes")
    },
    {
        "Model": "Logistic Regression + Balanced",
        "Accuracy": metrics.accuracy_score(y_test, y_pred_balanced),
        "Precision": metrics.precision_score(y_test, y_pred_balanced, pos_label="Yes"),
        "Recall": metrics.recall_score(y_test, y_pred_balanced, pos_label="Yes"),
        "F1": metrics.f1_score(y_test, y_pred_balanced, pos_label="Yes")
    },
    {
        "Model": "Decision Tree (Baseline)",
        "Accuracy": metrics.accuracy_score(y_test, y_pred_Dtree),
        "Precision": metrics.precision_score(y_test, y_pred_Dtree, pos_label="Yes"),
        "Recall": metrics.recall_score(y_test, y_pred_Dtree, pos_label="Yes"),
        "F1": metrics.f1_score(y_test, y_pred_Dtree, pos_label="Yes")
    },
    {
        "Model": "Random Forest (Baseline)",
        "Accuracy": metrics.accuracy_score(y_test, y_pred_rf),
        "Precision": metrics.precision_score(y_test, y_pred_rf, pos_label="Yes"),
        "Recall": metrics.recall_score(y_test, y_pred_rf, pos_label="Yes"),
        "F1": metrics.f1_score(y_test, y_pred_rf, pos_label="Yes")
    },
    {
        "Model": "Decision Tree (Tuned)",
        "Accuracy": metrics.accuracy_score(y_test, y_pred_best_Dtree),
        "Precision": metrics.precision_score(y_test, y_pred_best_Dtree, pos_label="Yes"),
        "Recall": metrics.recall_score(y_test, y_pred_best_Dtree, pos_label="Yes"),
        "F1": metrics.f1_score(y_test, y_pred_best_Dtree, pos_label="Yes")
    },
    {
        "Model": "Random Forest (Tuned)",
        "Accuracy": metrics.accuracy_score(y_test, y_pred_best_rf),
        "Precision": metrics.precision_score(y_test, y_pred_best_rf, pos_label="Yes"),
        "Recall": metrics.recall_score(y_test, y_pred_best_rf, pos_label="Yes"),
        "F1": metrics.f1_score(y_test, y_pred_best_rf, pos_label="Yes")
    },
    {
        "Model": "Tuned Logistic Regression (Balanced + Standardized)",
        "Accuracy": metrics.accuracy_score(y_test, y_pred_best_logistic),
        "Precision": metrics.precision_score(y_test, y_pred_best_logistic, pos_label="Yes"),
        "Recall": metrics.recall_score(y_test, y_pred_best_logistic, pos_label="Yes"),
        "F1": metrics.f1_score(y_test, y_pred_best_logistic, pos_label="Yes")
    }
])

results.to_csv("results.csv", index=False)

print(results)
print("\nConfusion Matrices")

print("Logistic Regression:")
print(metrics.confusion_matrix(y_test, y_pred_logistic))

print("Decision Tree:")
print(metrics.confusion_matrix(y_test, y_pred_Dtree))

print("Random Forest:")
print(metrics.confusion_matrix(y_test, y_pred_rf))

print("Logistic Regression + Scaling:")
print(metrics.confusion_matrix(y_test, y_pred_scaled))

print("Logistic Regression + Balanced:")
print(metrics.confusion_matrix(y_test, y_pred_balanced))

print("Tuned Decision Tree:")
print(metrics.confusion_matrix(y_test, y_pred_best_Dtree))

print("Tuned Random Forest:")
print(metrics.confusion_matrix(y_test, y_pred_best_rf))

print("Final Logistic Regression:")
print(metrics.confusion_matrix(y_test, y_pred_best_logistic))

