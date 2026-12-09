
import pandas as pd
import numpy as np
import joblib
import os
import time

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)

# Load preprocessed data

print("Loading preprocessed data...")

data = joblib.load("models/preprocessed_data.pkl")

X_train = data["X_train"]
X_test = data["X_test"]

y_train = data["y_train"]
y_test = data["y_test"]

print("Data loaded successfully!")

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Define machine learning models

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )
}

print("\nThree machine learning models created successfully!")

# Train all machine learning models

trained_models = {}

for name, model in models.items():

    print("\nTraining", name, "...")

    start_time = time.time()

    model.fit(X_train, y_train)

    end_time = time.time()

    trained_models[name] = model

    print(name, "training completed!")

    print("Training time:",
          round(end_time - start_time, 2), "seconds")

# Evaluate all trained models

results = []

for name, model in trained_models.items():

    print("\nEvaluating", name, "...")

    # Predict transaction classes
    y_pred = model.predict(X_test)

    # Predict fraud probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    pr_auc = average_precision_score(
        y_test, y_prob
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "PR-AUC": pr_auc
    })

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

# Create model comparison table

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="PR-AUC",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")

print(results_df.to_string(index=False))

# Save comparison results
results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully!")

# Save all trained models

os.makedirs("models", exist_ok=True)

for name, model in trained_models.items():

    filename = name.lower().replace(" ", "_")

    joblib.dump(
        model,
        f"models/{filename}.pkl"
    )

print("\nAll trained models saved successfully!")

# Select best model based on PR-AUC

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

# Save best model
joblib.dump(
    best_model,
    "models/best_model.pkl"
)

print("\n========== BEST MODEL ==========")

print("Best Model:", best_model_name)

print("Best PR-AUC:",
      round(results_df.iloc[0]["PR-AUC"], 4))

print("\nBest model saved successfully!")
