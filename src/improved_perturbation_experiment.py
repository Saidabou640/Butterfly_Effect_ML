
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import accuracy_score

# ==========================================
# 1. PROJECT DIRECTORIES
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

data_dir = PROJECT_DIR / "data" / "standardized"
model_dir = PROJECT_DIR / "results" / "models"

# Save improved results separately
output_dir = PROJECT_DIR / "results" / "improved_perturbations"
output_dir.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. EXPERIMENT SETTINGS
# ==========================================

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

epsilon_values = [0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]

n_trials = 20

all_results = []

# ==========================================
# 3. RUN IMPROVED EXPERIMENT
# ==========================================

for dataset_name in datasets:

    print("\n" + "=" * 55)
    print(f"DATASET: {dataset_name}")
    print("=" * 55)

    # Load standardized test data
    test_data = pd.read_csv(
        data_dir / f"{dataset_name}_test_scaled.csv"
    )

    X_test = test_data.drop(columns=["label"])
    y_test = test_data["label"].to_numpy()

    # Store model predictions and clean correctness
    for model_name in models:

        print(f"\nModel: {model_name}")

        model = joblib.load(
            model_dir / f"{dataset_name}_{model_name}.joblib"
        )

        clean_predictions = model.predict(X_test)

        clean_correct = (clean_predictions == y_test)

        clean_accuracy = accuracy_score(
            y_test, clean_predictions
        )

        print(f"Clean accuracy: {clean_accuracy:.4f}")

        for epsilon in epsilon_values:

            for trial in range(n_trials):

                # Preserve the original matched-noise design
                rng = np.random.default_rng(42 + trial)

                noise = rng.normal(
                    0, 1, size=X_test.shape
                )

                X_perturbed = X_test + epsilon * noise

                perturbed_predictions = model.predict(
                    X_perturbed
                )

                perturbed_correct = (
                    perturbed_predictions == y_test
                )

                # ==================================
                # 4. CALCULATE IMPROVED METRICS
                # ==================================

                robust_accuracy = accuracy_score(
                    y_test,
                    perturbed_predictions
                )

                prediction_changed = (
                    perturbed_predictions != clean_predictions
                )

                harmful_flip = (
                    clean_correct & ~perturbed_correct
                )

                beneficial_flip = (
                    ~clean_correct & perturbed_correct
                )

                total_flip_rate = np.mean(
                    prediction_changed
                )

                harmful_flip_rate = np.mean(
                    harmful_flip
                )

                beneficial_flip_rate = np.mean(
                    beneficial_flip
                )

                # ==================================
                # 5. SAVE TRIAL RESULTS
                # ==================================

                all_results.append({
                    "Dataset": dataset_name,
                    "Model": model_name,
                    "Epsilon": epsilon,
                    "Trial": trial + 1,
                    "Clean_Accuracy": clean_accuracy,
                    "Robust_Accuracy": robust_accuracy,
                    "Harmful_Flip_Rate": harmful_flip_rate,
                    "Beneficial_Flip_Rate": beneficial_flip_rate,
                    "Total_Flip_Rate": total_flip_rate
                })

            print(f"Completed epsilon = {epsilon}")

# ==========================================
# 6. SAVE DETAILED RESULTS
# ==========================================

results_df = pd.DataFrame(all_results)

results_file = (
    output_dir / "improved_perturbation_results.csv"
)

results_df.to_csv(results_file, index=False)

# ==========================================
# 7. CREATE SUMMARY TABLE
# ==========================================

summary_df = (
    results_df
    .groupby(["Dataset", "Model", "Epsilon"])
    .agg(
        Mean_Robust_Accuracy=("Robust_Accuracy", "mean"),
        Std_Robust_Accuracy=("Robust_Accuracy", "std"),

        Mean_Harmful_Flip_Rate=("Harmful_Flip_Rate", "mean"),
        Std_Harmful_Flip_Rate=("Harmful_Flip_Rate", "std"),

        Mean_Beneficial_Flip_Rate=("Beneficial_Flip_Rate", "mean"),
        Std_Beneficial_Flip_Rate=("Beneficial_Flip_Rate", "std"),

        Mean_Total_Flip_Rate=("Total_Flip_Rate", "mean"),
        Std_Total_Flip_Rate=("Total_Flip_Rate", "std")
    )
    .reset_index()
)

summary_file = (
    output_dir / "improved_perturbation_summary.csv"
)

summary_df.to_csv(summary_file, index=False)

# ==========================================
# 8. DISPLAY SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("IMPROVED PERTURBATION EXPERIMENT COMPLETED")
print("=" * 65)

print("\nSummary of improved metrics:")
print(summary_df.round(4).to_string(index=False))

print("\nFiles saved:")
print(results_file)
print(summary_file)
