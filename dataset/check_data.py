import pandas as pd

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

print("Dataset loaded successfully!")

print("\nDataset Shape:")
print(data.shape)

print("\nFirst 5 Transactions:")
print(data.head())

print("\nFraud Distribution:")
print(data["Class"].value_counts())