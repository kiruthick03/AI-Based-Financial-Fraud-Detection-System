
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

print("Original dataset shape:", data.shape)

# Remove duplicate records
print("Duplicate records:", data.duplicated().sum())
data = data.drop_duplicates()

print("After removing duplicates:", data.shape)

# Separate input features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Scale Amount and Time using training data only
scaler = StandardScaler()

X_train[["Amount", "Time"]] = scaler.fit_transform(
    X_train[["Amount", "Time"]]
)

X_test[["Amount", "Time"]] = scaler.transform(
    X_test[["Amount", "Time"]]
)

print("\nData preprocessing completed successfully!")
print("Training fraud cases:", y_train.sum())
print("Testing fraud cases:", y_test.sum())
