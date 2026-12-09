
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


# Step 1: Load dataset
df = pd.read_csv("data/creditcard.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# Step 2: Separate input and output
X = df.drop("Class", axis=1)
y = df["Class"]

print("\nInput features shape:", X.shape)
print("Output variable shape:", y.shape)


# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# Step 4: Scale Time and Amount
scaler = StandardScaler()

columns_to_scale = ["Time", "Amount"]

X_train.loc[:, columns_to_scale] = scaler.fit_transform(
    X_train[columns_to_scale]
)

X_test.loc[:, columns_to_scale] = scaler.transform(
    X_test[columns_to_scale]
)

print("\nFeature scaling completed!")


# Step 5: Handle class imbalance using SMOTE
smote = SMOTE(random_state=42)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train,
    y_train
)

print("\nBefore SMOTE:")
print(y_train.value_counts())

print("\nAfter SMOTE:")
print(y_train_resampled.value_counts())


# Step 6: Display final dataset information
print("\nFinal Dataset Information")

print("Original training records:", len(X_train))
print("Training records after SMOTE:", len(X_train_resampled))
print("Testing records:", len(X_test))


# Step 7: Save processed data
os.makedirs("models", exist_ok=True)

processed_data = {
    "X_train": X_train_resampled,
    "X_test": X_test,
    "y_train": y_train_resampled,
    "y_test": y_test,
    "scaler": scaler,
    "feature_names": X_train.columns.tolist()
}

joblib.dump(
    processed_data,
    "models/preprocessed_data.pkl",
    compress=3
)

print("\nPreprocessed data saved successfully!")
