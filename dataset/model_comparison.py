
import pandas as pd

# Enter the results obtained from your model training files
models = {
    "Logistic Regression": {
        "Accuracy": 0,       # Replace with your actual result
        "Precision": 0,      # Replace with your actual result
        "Recall": 0,         # Replace with your actual result
        "F1 Score": 0        # Replace with your actual result
    },

    "Decision Tree": {
        "Accuracy": 0.998325873,
        "Precision": 0,
        "Recall": 0,
        "F1 Score": 0
    },

    "Random Forest": {
        "Accuracy": 0.998325873,
        "Precision": 0,
        "Recall": 0,
        "F1 Score": 0
    }
}

# Create comparison table
comparison = pd.DataFrame(models).T

print("\nMACHINE LEARNING MODEL COMPARISON")
print("--------------------------------")
print(comparison)

# Find model with highest recall
best_model = comparison["Recall"].idxmax()

print("\nBest model based on fraud recall:", best_model)

print("\nModel comparison completed!")
