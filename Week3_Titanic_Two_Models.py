# WEEK 3 - MACHINE LEARNING WINTER INTERNSHIP
# Titanic Survival Prediction: Logistic Regression vs Random Forest
# Dataset: Kaggle Titanic train.csv (upload this file in Google Colab)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from google.colab import files
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, ConfusionMatrixDisplay
)

# 1. Upload the Titanic training dataset (train.csv)
uploaded = files.upload()
csv_name = next(iter(uploaded))
df = pd.read_csv(csv_name)

print("Dataset shape:", df.shape)
print(df.head())
print("\nMissing values:\n", df.isnull().sum())

# 2. Select five useful input features and the target
# Pclass, Sex, Age, SibSp and Fare are used as predictors.
# Survived is the target (0 = did not survive, 1 = survived).
features = ["Pclass", "Sex", "Age", "SibSp", "Fare"]
target = "Survived"

missing = [c for c in features + [target] if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}. Please upload Kaggle Titanic train.csv.")

X = df[features].copy()
y = df[target].copy()

# 3. Preprocess missing values and categorical data
numeric_features = ["Pclass", "Age", "SibSp", "Fare"]
categorical_features = ["Sex"]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 4. Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))

# 5. Create and train two classification models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, random_state=42, class_weight="balanced"
    )
}

results = []
fitted_models = {}

for name, estimator in models.items():
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    fitted_models[name] = pipeline

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1-score": f1_score(y_test, predictions, zero_division=0)
    })

    print(f"\n===== {name} =====")
    print(classification_report(y_test, predictions, zero_division=0))
    cm = confusion_matrix(y_test, predictions)
    ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Did not survive", "Survived"]
    ).plot()
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    plt.show()

# 6. Compare models in a table
results_df = pd.DataFrame(results).set_index("Model")
print("\nMODEL COMPARISON")
print(results_df.round(3))

# 7. Identify the model with the highest accuracy (on this test split)
best_model = results_df["Accuracy"].idxmax()
print("\nHigher test accuracy on this split:", best_model)
print("Use precision, recall and F1-score as well when deciding which model is more suitable.")

# 8. Save the comparison table for the report
results_df.round(4).to_csv("week3_model_comparison.csv")
files.download("week3_model_comparison.csv")

# Optional: save the test predictions for inspection
prediction_output = pd.DataFrame({
    "Actual_Survived": y_test.reset_index(drop=True),
    "Predicted_Survived_Logistic": fitted_models["Logistic Regression"].predict(X_test),
    "Predicted_Survived_RandomForest": fitted_models["Random Forest"].predict(X_test)
})
prediction_output.to_csv("week3_test_predictions.csv", index=False)
files.download("week3_test_predictions.csv")
