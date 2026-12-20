
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

# 1. Load dataset
data = pd.read_csv("dataset/creditcard.csv")
data = data.drop_duplicates()

# 2. Separate features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# 3. Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Combine training data for balancing
train_data = X_train.copy()
train_data["Class"] = y_train

# 5. Separate genuine and fraud transactions
genuine = train_data[train_data["Class"] == 0]
fraud = train_data[train_data["Class"] == 1]

# 6. Under-sample genuine transactions
genuine_sample = resample(
    genuine,
    replace=False,
    n_samples=len(fraud),
    random_state=42
)

# 7. Create balanced training data
balanced_data = pd.concat([genuine_sample, fraud])

X_balanced = balanced_data.drop("Class", axis=1)
y_balanced = balanced_data["Class"]

# 8. Scale Amount and Time
scaler = StandardScaler()

X_balanced = X_balanced.copy()
X_test = X_test.copy()

X_balanced[["Amount", "Time"]] = scaler.fit_transform(
    X_balanced[["Amount", "Time"]]
)

X_test[["Amount", "Time"]] = scaler.transform(
    X_test[["Amount", "Time"]]
)

# 9. Train Logistic Regression
model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

model.fit(X_balanced, y_balanced)

# 10. Make predictions
y_pred = model.predict(X_test)

# 11. Evaluate the model
print("\nIMPROVED MODEL RESULTS")
print("----------------------")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_pred, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nModel improvement completed!")
