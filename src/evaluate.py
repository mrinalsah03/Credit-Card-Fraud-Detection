
import pandas as pd
import numpy as np
import joblib
import os

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    roc_curve
)

# Load the best trained model

print("Loading best model...")

model = joblib.load("models/best_model.pkl")

# Load testing data
data = joblib.load("models/preprocessed_data.pkl")

X_test = data["X_test"]
y_test = data["y_test"]

print("Model loaded successfully!")

print("Testing data:", X_test.shape)

# Predict transaction classes

y_pred = model.predict(X_test)

# Predict fraud probabilities
y_prob = model.predict_proba(X_test)[:, 1]

print("\nPredictions completed successfully!")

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

pr_auc = average_precision_score(y_test, y_prob)

roc_auc = roc_auc_score(y_test, y_prob)


print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("PR-AUC:", round(pr_auc, 4))
print("ROC-AUC:", round(roc_auc, 4))

# Display classification report

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Legitimate", "Fraudulent"],
        zero_division=0
    )
)

# Create confusion matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Legitimate", "Fraudulent"],
    yticklabels=["Legitimate", "Fraudulent"]
)

plt.title("Confusion Matrix - Credit Card Fraud Detection")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()
plt.savefig("screenshots/confusion_matrix.png")

plt.show()

# Precision-Recall Curve

precision_values, recall_values, thresholds = (
    precision_recall_curve(y_test, y_prob)
)

plt.figure(figsize=(8, 5))

plt.plot(
    recall_values,
    precision_values,
    label=f"PR-AUC = {pr_auc:.4f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.title("Precision-Recall Curve")

plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig("screenshots/precision_recall_curve.png")

plt.show()

# ROC Curve

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(8, 5))

plt.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {roc_auc:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig("screenshots/roc_curve.png")

plt.show()

# Save evaluation results

evaluation_results = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "PR-AUC",
        "ROC-AUC"
    ],
    "Score": [
        accuracy,
        precision,
        recall,
        f1,
        pr_auc,
        roc_auc
    ]
})

evaluation_results.to_csv(
    "models/evaluation_results.csv",
    index=False
)

print("\nEvaluation results saved successfully!")
os.makedirs("screenshots", exist_ok=True)