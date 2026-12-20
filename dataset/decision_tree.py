
import pandas as pd
import numpy as np

from collections import Counter
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

# Remove duplicates
data = data.drop_duplicates()

# Separate input and output
X = data.drop("Class", axis=1).to_numpy()
y = data["Class"].to_numpy()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Simple Decision Tree implementation
class DecisionTree:

    def __init__(self, max_depth=5):
        self.max_depth = max_depth
        self.tree = None

    def train(self, X, y, depth=0):

        majority_class = Counter(y).most_common(1)[0][0]

        if depth >= self.max_depth or len(set(y)) == 1:
            return majority_class

        best_feature = None
        best_threshold = None
        best_score = float("inf")

        for feature in range(X.shape[1]):

            threshold = np.median(X[:, feature])

            left = y[X[:, feature] <= threshold]
            right = y[X[:, feature] > threshold]

            if len(left) == 0 or len(right) == 0:
                continue

            score = (
                len(left) * np.var(left) +
                len(right) * np.var(right)
            ) / len(y)

            if score < best_score:
                best_score = score
                best_feature = feature
                best_threshold = threshold

        if best_feature is None:
            return majority_class

        left_mask = X[:, best_feature] <= best_threshold
        right_mask = ~left_mask

        return (
            best_feature,
            best_threshold,
            self.train(X[left_mask], y[left_mask], depth + 1),
            self.train(X[right_mask], y[right_mask], depth + 1)
        )

    def fit(self, X, y):
        self.tree = self.train(X, y)

    def predict_one(self, row, node):
        if not isinstance(node, tuple):
            return node

        feature, threshold, left, right = node

        if row[feature] <= threshold:
            return self.predict_one(row, left)

        return self.predict_one(row, right)

    def predict(self, X):
        return np.array([
            self.predict_one(row, self.tree)
            for row in X
        ])


# Train Decision Tree
model = DecisionTree(max_depth=5)
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Evaluate model
accuracy = np.mean(y_pred == y_test)

tp = np.sum((y_test == 1) & (y_pred == 1))
tn = np.sum((y_test == 0) & (y_pred == 0))
fp = np.sum((y_test == 0) & (y_pred == 1))
fn = np.sum((y_test == 1) & (y_pred == 0))

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

print("DECISION TREE RESULTS")
print("---------------------")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nConfusion Matrix:")
print([[tn, fp], [fn, tp]])
