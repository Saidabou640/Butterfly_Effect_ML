
import pandas as pd
import joblib

from pathlib import Path
from sklearn.linear_model import Perceptron
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent

data_dir = PROJECT_DIR / "data" / "standardized"
model_dir = PROJECT_DIR / "results" / "models"
result_dir = PROJECT_DIR / "results" / "baseline"

model_dir.mkdir(parents=True, exist_ok=True)
result_dir.mkdir(parents=True, exist_ok=True)

# Datasets
datasets = [
    "linear",
    "two_moons",
    "circles",
    "breast_cancer"
]

# Algorithms
models = {
    "Perceptron": Perceptron(
        max_iter=1000,
        random_state=42
    ),

    "SVM": SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    ),

    "MLP": MLPClassifier(
        hidden_layer_sizes=(100,),
        activation="relu",
        solver="adam",
        max_iter=2000,
        random_state=42
    )
}

# Store all evaluation results
all_results = []

# Train and evaluate
for dataset_name in datasets:

    print(f"\n{'='*50}")
    print(f"DATASET: {dataset_name}")
    print(f"{'='*50}")

    # Load standardized data
    train_data = pd.read_csv(
        data_dir / f"{dataset_name}_train_scaled.csv"
    )

    test_data = pd.read_csv(
        data_dir / f"{dataset_name}_test_scaled.csv"
    )

    # Separate features and labels
    X_train = train_data.drop(columns=["label"])
    y_train = train_data["label"]

    X_test = test_data.drop(columns=["label"])
    y_test = test_data["label"]

    # Train each algorithm
    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)

        # Predict on clean test data
        y_pred = model.predict(X_test)

        # Calculate evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test, y_pred, average="macro", zero_division=0
        )

        recall = recall_score(
            y_test, y_pred, average="macro", zero_division=0
        )

        f1 = f1_score(
            y_test, y_pred, average="macro", zero_division=0
        )

        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-score:  {f1:.4f}")

        # Save model
        joblib.dump(
            model,
            model_dir / f"{dataset_name}_{model_name.lower()}.joblib"
        )

        # Save confusion matrix
        cm = confusion_matrix(y_test, y_pred)

        pd.DataFrame(cm).to_csv(
            result_dir / f"{dataset_name}_{model_name.lower()}_confusion_matrix.csv",
            index=False
        )

        # Store metrics
        all_results.append({
            "Dataset": dataset_name,
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1
        })

# Save all baseline results
results_df = pd.DataFrame(all_results)

results_df.to_csv(
    result_dir / "baseline_results.csv",
    index=False
)

print("\n" + "="*50)
print("ALL MODELS TRAINED SUCCESSFULLY!")
print("="*50)

print("\nBaseline comparison:")
print(results_df.round(4).to_string(index=False))
