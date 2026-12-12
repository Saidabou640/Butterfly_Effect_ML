
import pandas as pd
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR
    / "results"
    / "perturbations"
    / "perturbation_summary.csv"
)

OUTPUT_DIR = PROJECT_DIR / "results" / "perturbations"
OUTPUT_FILE = OUTPUT_DIR / "key_results_comparison.csv"

# Load experiment results
results = pd.read_csv(INPUT_FILE)

# Select clean results (epsilon = 0)
clean = results[results["Epsilon"] == 0].copy()

# Select strongest perturbation (epsilon = 0.5)
perturbed = results[results["Epsilon"] == 0.5].copy()

# Keep only the columns needed
clean = clean[
    ["Dataset", "Model", "Mean_Accuracy"]
].rename(columns={
    "Mean_Accuracy": "Clean_Accuracy"
})

perturbed = perturbed[
    ["Dataset", "Model", "Mean_Accuracy", "Mean_Flip_Rate"]
].rename(columns={
    "Mean_Accuracy": "Accuracy_at_0.5",
    "Mean_Flip_Rate": "Flip_Rate_at_0.5"
})

# Combine clean and perturbed results
comparison = pd.merge(
    clean,
    perturbed,
    on=["Dataset", "Model"]
)

# Calculate accuracy decrease in percentage points
comparison["Accuracy_Drop"] = (
    comparison["Clean_Accuracy"] -
    comparison["Accuracy_at_0.5"]
) * 100

# Convert proportions into percentages
percentage_columns = [
    "Clean_Accuracy",
    "Accuracy_at_0.5",
    "Flip_Rate_at_0.5"
]

comparison[percentage_columns] *= 100

# Sort results for easier reading
dataset_order = [
    "linear",
    "two_moons",
    "circles",
    "breast_cancer"
]

model_order = ["perceptron", "svm", "mlp"]

comparison["Dataset"] = pd.Categorical(
    comparison["Dataset"],
    categories=dataset_order,
    ordered=True
)

comparison["Model"] = pd.Categorical(
    comparison["Model"],
    categories=model_order,
    ordered=True
)

comparison = comparison.sort_values(
    ["Dataset", "Model"]
)

# Round numerical values
numeric_columns = comparison.select_dtypes(
    include="number"
).columns

comparison[numeric_columns] = comparison[numeric_columns].round(2)

# Save results
comparison.to_csv(OUTPUT_FILE, index=False)

print("\nKEY RESULTS: CLEAN DATA VS. STRONGEST PERTURBATION")
print("=" * 85)
print(comparison.to_string(index=False))
print("\nResults saved to:")
print(OUTPUT_FILE)
