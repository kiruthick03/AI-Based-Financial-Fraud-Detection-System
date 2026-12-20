
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

# Remove duplicates
data = data.drop_duplicates()

# Separate genuine and fraud transactions
genuine = data[data["Class"] == 0]
fraud = data[data["Class"] == 1]

print("Original distribution:")
print(data["Class"].value_counts())

# Split dataset first
X = data.drop("Class", axis=1)
y = data["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale Amount and Time
scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train[["Amount", "Time"]] = scaler.fit_transform(
    X_train[["Amount", "Time"]]
)

X_test[["Amount", "Time"]] = scaler.transform(
    X_test[["Amount", "Time"]]
)

# Combine training features and target
train_data = X_train.copy()
train_data["Class"] = y_train

# Separate training classes
genuine_train = train_data[train_data["Class"] == 0]
fraud_train = train_data[train_data["Class"] == 1]

# Undersample genuine transactions
genuine_under = resample(
    genuine_train,
    replace=False,
    n_samples=len(fraud_train),
    random_state=42
)

# Create balanced training dataset
balanced_train = pd.concat(
    [genuine_under, fraud_train]
).sample(frac=1, random_state=42)

# Separate features and target
X_train_balanced = balanced_train.drop("Class", axis=1)
y_train_balanced = balanced_train["Class"]

print("\nAfter under-sampling:")
print(y_train_balanced.value_counts())

print("\nTesting data remains unchanged:")
print(y_test.value_counts())

print("\nUnder-sampling completed successfully!")
