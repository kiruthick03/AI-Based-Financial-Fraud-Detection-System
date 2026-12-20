
import pandas as pd
import numpy as np
from collections import Counter

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

# Remove duplicates
data = data.drop_duplicates()

# Separate input and output
X = data.drop("Class", axis=1).to_numpy()
y = data["Class"].to_numpy()

# Split dataset into training and testing
rng = np.random.default_rng(42)

train_indices = []

for class_value in [0, 1]:
    indices = np.where(y == class_value)[0]
    rng.shuffle(indices)
    split = int(len(indices) * 0.8)
    train_indices.extend(indices[:split])

train_indices = np.array(train_indices)
rng.shuffle(train_indices)

test_indices = np.setdiff1d(
    np.arange(len(y)), train_indices
)

X_train = X[train_indices]
X_test = X[test_indices]
y_train = y[train_indices]
y_test = y[test_indices]


# Simple Decision Tree
class DecisionTree:

    def __init__(self, max_depth=5):
        self.max_depth = max_depth
        self.tree = None

    def train(self, X, y, depth=0):

        majority = Counter(y).most_common(1)[0][0]

        if depth >= self.max_depth or len(set(y)) == 1:
            return majority

        best_score = float("inf")
        best_feature = None
        best_threshold = None

        features = np.random.choice(
            X.shape[1],
            size=max(1, int(np.sqrt(X.shape[1]))),
            replace=False
        )

        for feature in features:

            threshold = np.median(X[:, feature])

            left_mask = X[:, feature] <= threshold
            right_mask = ~left_mask

            left_y = y[left_mask]
            right_y = y[right_mask]

            if len(left_y) == 0 or len(right_y) == 0:
                continue

            score = (
                len(left_y) * np.var(left_y)
                + len(right_y) * np.var(right_y)
            ) / len(y)

            if score < best_score:
                best_score = score
                best_feature = feature
                best_threshold = threshold

        if best_feature is None:
            return majority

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


# Random Forest model
class RandomForest:

    def __init__(self, n_trees=5, max_depth=5):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.trees = []

    def fit(self, X, y):

        self.trees = []

        rng = np.random.default_rng(42)

        for i in range(self.n_trees):

            indices = rng.choice(
                len(X),
                size=len(X),
                replace=True
            )

            tree = DecisionTree(self.max_depth)
            tree.fit(X[indices], y[indices])

            self.trees.append(tree)

        print("Random Forest training completed!")

    def predict(self, X):

        predictions = np.array([
            tree.predict(X) for tree in self.trees
        ])

        return np.array([
            Counter(row).most_common(1)[0][0]
            for row in predictions.T
        ])


# Train Random Forest
model = RandomForest(n_trees=5, max_depth=5)
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Evaluation
tp = np.sum((y_test == 1) & (y_pred == 1))
tn = np.sum((y_test == 0) & (y_pred == 0))
fp = np.sum((y_test == 0) & (y_pred == 1))
fn = np.sum((y_test == 1) & (y_pred == 0))

accuracy = (tp + tn) / len(y_test)
precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

print("\nRANDOM FOREST RESULTS")
print("---------------------")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nConfusion Matrix:")
print([[tn, fp], [fn, tp]])
