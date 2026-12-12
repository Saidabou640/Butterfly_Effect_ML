
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import accuracy_score

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent

data_dir = PROJECT_DIR / "data" / "standardized"
model_dir = PROJECT_DIR / "results" / "models"
output_dir = PROJECT_DIR / "results" / "perturbations"

output_dir.mkdir(parents=True, exist_ok=True)

datasets = [
    "linear",
    "two_moons",
    "circles",
    "breast_cancer"
]

models = [
    "perceptron",
    "svm",
    "mlp"
]

# Perturbation strengths
epsilon_values = [0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]

# Number of independent experiments per strength
n_trials = 20

all_results = []

# Process each dataset
for dataset_name in datasets:

    print(f"\n{'='*55}")
    print(f"DATASET: {dataset_name}")
    print(f"{'='*55}")

    # Load standardized test data
    test_data = pd.read_csv(
        data_dir / f"{dataset_name}_test_scaled.csv"
    )

    X_test = test_data.drop(columns=["label"])
    y_test = test_data["label"]

    # Process each model
    for model_name in models:

        print(f"\nModel: {model_name}")

        # Load previously trained model
        model = joblib.load(
            model_dir / f"{dataset_name}_{model_name}.joblib"
        )

        # Predictions on clean test data
        clean_predictions = model.predict(X_test)

        clean_accuracy = accuracy_score(
            y_test, clean_predictions
        )

        print(f"Clean accuracy: {clean_accuracy:.4f}")

        # Test every perturbation strength
        for epsilon in epsilon_values:

            for trial in range(n_trials):

                # Reproducible random noise
                rng = np.random.default_rng(
                    42 + trial
                )

                noise = rng.normal(
                    loc=0,
                    scale=1,
                    size=X_test.shape
                )

                # Apply perturbation
                X_perturbed = X_test + epsilon * noise

                # Predictions after perturbation
                perturbed_predictions = model.predict(
                    X_perturbed
                )

                # Accuracy after perturbation
                perturbed_accuracy = accuracy_score(
                    y_test,
                    perturbed_predictions
                )

                # Fraction of predictions that changed
                flip_rate = np.mean(
                    perturbed_predictions != clean_predictions
                )

                all_results.append({
                    "Dataset": dataset_name,
                    "Model": model_name,
                    "Epsilon": epsilon,
                    "Trial": trial + 1,
                    "Clean_Accuracy": clean_accuracy,
                    "Perturbed_Accuracy": perturbed_accuracy,
                    "Flip_Rate": flip_rate
                })

            print(f"Completed epsilon = {epsilon}")

# Save individual trial results
results_df = pd.DataFrame(all_results)

results_df.to_csv(
    output_dir / "perturbation_results.csv",
    index=False
)

# Calculate average and standard deviation across trials
summary_df = (
    results_df
    .groupby(["Dataset", "Model", "Epsilon"])
    .agg(
        Mean_Accuracy=("Perturbed_Accuracy", "mean"),
        Std_Accuracy=("Perturbed_Accuracy", "std"),
        Mean_Flip_Rate=("Flip_Rate", "mean"),
        Std_Flip_Rate=("Flip_Rate", "std")
    )
    .reset_index()
)

summary_df.to_csv(
    output_dir / "perturbation_summary.csv",
    index=False
)

print("\n" + "="*55)
print("ALL PERTURBATION EXPERIMENTS COMPLETED!")
print("="*55)

print("\nSummary of results:")
print(summary_df.round(4).to_string(index=False))
