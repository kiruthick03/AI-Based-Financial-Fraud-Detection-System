
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset FIRST
data = pd.read_csv("dataset/creditcard.csv")

# Dataset information
print("\n--- DATASET INFORMATION ---")
data.info()

# Missing values
print("\n--- MISSING VALUES ---")
print(data.isnull().sum().sum())

# Duplicate records
print("\n--- DUPLICATE RECORDS ---")
print(data.duplicated().sum())

# Transaction count
print("\n--- TRANSACTION COUNT ---")
print(data["Class"].value_counts())

# Fraud percentage
print("\n--- FRAUD PERCENTAGE ---")
print(data["Class"].value_counts(normalize=True) * 100)

# Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(data[["Time", "Amount"]].describe())


# GRAPH 1: Fraud vs Genuine Transactions
plt.figure(figsize=(7, 5))
sns.countplot(x="Class", data=data)
plt.title("Fraud vs Genuine Transactions")
plt.xlabel("Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.show()


# GRAPH 2: Transaction Amount Distribution
plt.figure(figsize=(8, 5))
sns.histplot(data["Amount"], bins=50)
plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

print("\nEDA completed successfully!")
