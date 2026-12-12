
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import accuracy_score

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "standardized"
MODEL_DIR = PROJECT_DIR / "results" / "models"

OUTPUT_DIR = PROJECT_DIR / "results" / "uniform_perturbations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

datasets = ["linear", "two_moons", "circles", "breast_cancer"]
models = ["perceptron", "svm", "mlp"]

epsilon_values = [0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
n_trials = 20

all_results = []

for dataset_name in datasets:
    print(f"\n{'=' * 55}")
    print(f"DATASET: {dataset_name}")
    print(f"{'=' * 55}")

    test_data = pd.read_csv(
        DATA_DIR / f"{dataset_name}_test_scaled.csv"
    )

    X_test = test_data.drop(columns=["label"])
    y_test = test_data["label"].to_numpy()

    for model_name in models:
        print(f"\nModel: {model_name}")

        model = joblib.load(
            MODEL_DIR / f"{dataset_name}_{model_name}.joblib"
        )

        clean_predictions = model.predict(X_test)
        clean_correct = clean_predictions == y_test

        clean_accuracy = accuracy_score(y_test, clean_predictions)

        for epsilon in epsilon_values:
            for trial in range(n_trials):

                rng = np.random.default_rng(42 + trial)

                # Uniform noise with zero mean and unit variance
                noise = rng.uniform(
                    -np.sqrt(3),
                    np.sqrt(3),
                    size=X_test.shape
                )

                X_perturbed = X_test + epsilon * noise

                perturbed_predictions = model.predict(X_perturbed)
                perturbed_correct = perturbed_predictions == y_test

                robust_accuracy = accuracy_score(
                    y_test, perturbed_predictions
                )

                prediction_changed = (
                    perturbed_predictions != clean_predictions
                )

                harmful_flip = clean_correct & ~perturbed_correct
                beneficial_flip = ~clean_correct & perturbed_correct

                all_results.append({
                    "Dataset": dataset_name,
                    "Model": model_name,
                    "Epsilon": epsilon,
                    "Trial": trial + 1,
                    "Clean_Accuracy": clean_accuracy,
                    "Robust_Accuracy": robust_accuracy,
                    "Harmful_Flip_Rate": np.mean(harmful_flip),
                    "Beneficial_Flip_Rate": np.mean(beneficial_flip),
                    "Total_Flip_Rate": np.mean(prediction_changed)
                })

            print(f"Completed epsilon = {epsilon}")

results_df = pd.DataFrame(all_results)

results_file = OUTPUT_DIR / "uniform_noise_results.csv"
results_df.to_csv(results_file, index=False)

summary_df = (
    results_df
    .groupby(["Dataset", "Model", "Epsilon"])
    .agg(
        Mean_Robust_Accuracy=("Robust_Accuracy", "mean"),
        Std_Robust_Accuracy=("Robust_Accuracy", "std"),
        Mean_Harmful_Flip_Rate=("Harmful_Flip_Rate", "mean"),
        Mean_Beneficial_Flip_Rate=("Beneficial_Flip_Rate", "mean"),
        Mean_Total_Flip_Rate=("Total_Flip_Rate", "mean")
    )
    .reset_index()
)

summary_file = OUTPUT_DIR / "uniform_noise_summary.csv"
summary_df.to_csv(summary_file, index=False)

print("\n" + "=" * 55)
print("UNIFORM-NOISE EXPERIMENT COMPLETED")
print("=" * 55)
print(f"Detailed results: {results_file}")
print(f"Summary results: {summary_file}")
print(summary_df.round(4).to_string(index=False))
