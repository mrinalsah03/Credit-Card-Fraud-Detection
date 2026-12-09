
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
df = pd.read_csv("data/creditcard.csv")

# Display first five rows
print("First 5 rows:")
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns)

# Dataset information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Transaction distribution
print("\nTransaction Class Distribution:")
print(df['Class'].value_counts())

legitimate = (df['Class'] == 0).sum()
fraudulent = (df['Class'] == 1).sum()

print("\nLegitimate Transactions:", legitimate)
print("Fraudulent Transactions:", fraudulent)

# Transaction percentages
total = len(df)

print("\nLegitimate Percentage:",
      round((legitimate / total) * 100, 2), "%")

print("Fraudulent Percentage:",
      round((fraudulent / total) * 100, 2), "%")

# Amount statistics
print("\nTransaction Amount Statistics:")
print(df['Amount'].describe())

# Fraud distribution graph
plt.figure(figsize=(7, 5))
sns.countplot(x='Class', data=df)
plt.title("Legitimate vs Fraudulent Transactions")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")
plt.xticks([0, 1], ['Legitimate', 'Fraudulent'])
plt.tight_layout()
plt.show()

# Transaction amount graph
plt.figure(figsize=(8, 5))
sns.histplot(df['Amount'], bins=50, kde=True)
plt.title("Distribution of Transaction Amounts")
plt.xlabel("Transaction Amount (EUR)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()
