
import numpy as np
import pandas as pd
import joblib

import matplotlib.pyplot as plt

from pathlib import Path

# ==========================================
# 1. PATHS AND SETTINGS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

data_dir = PROJECT_DIR / "data" / "standardized"
model_dir = PROJECT_DIR / "results" / "models"

output_dir = PROJECT_DIR / "results" / "improved_perturbations"
output_dir.mkdir(parents=True, exist_ok=True)

datasets = ["linear", "two_moons", "circles", "breast_cancer"]
models = ["perceptron", "svm", "mlp"]

epsilon_values = [0.1, 0.2, 0.5]
n_trials = 20

all_results = []

# ==========================================
# 2. ANALYZE EACH DATASET AND MODEL
# ==========================================

for dataset_name in datasets:

    print("\n" + "=" * 60)
    print("DATASET:", dataset_name)
    print("=" * 60)

    test_data = pd.read_csv(
        data_dir / f"{dataset_name}_test_scaled.csv"
    )

    X_test = test_data.drop(columns=["label"])
    y_test = test_data["label"].to_numpy()

    for model_name in models:

        print("Analyzing:", model_name)

        model = joblib.load(
            model_dir / f"{dataset_name}_{model_name}.joblib"
        )

        # ======================================
        # 3. CALCULATE DECISION MARGINS
        # ======================================

        if model_name in ["perceptron", "svm"]:
            scores = model.decision_function(X_test)

        else:
            scores = model.predict_proba(X_test)[:, 1]

        # Distance-like margin: smaller = closer to boundary
        if model_name == "mlp":
         margins = np.abs(scores - 0.5)
        else:
         margins = np.abs(scores)

        clean_predictions = model.predict(X_test)
        clean_correct = clean_predictions == y_test

        # Divide samples into five equal-sized margin groups
        margin_percentiles = pd.Series(margins).rank(
            method="first",
            pct=True
        )

        margin_groups = pd.cut(
            margin_percentiles,
            bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
            labels=[
                "G1 - Closest",
                "G2",
                "G3",
                "G4",
                "G5 - Farthest"
            ],
            include_lowest=True
        )

        # ======================================
        # 4. APPLY PERTURBATIONS
        # ======================================

        for epsilon in epsilon_values:

            trial_results = []

            for trial in range(n_trials):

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

                prediction_changed = (
                    perturbed_predictions != clean_predictions
                )

                harmful = clean_correct & ~perturbed_correct
                beneficial = ~clean_correct & perturbed_correct

                for group in [
                    "G1 - Closest",
                    "G2",
                    "G3",
                    "G4",
                    "G5 - Farthest"
                ]:

                    mask = np.asarray(margin_groups == group)

                    if mask.sum() == 0:
                        continue

                    trial_results.append({
                        "Dataset": dataset_name,
                        "Model": model_name,
                        "Epsilon": epsilon,
                        "Trial": trial + 1,
                        "Margin_Group": group,
                        "Mean_Absolute_Margin": margins[mask].mean(),
                        "Sample_Count": mask.sum(),
                        "Flip_Rate": prediction_changed[mask].mean(),
                        "Harmful_Flip_Rate": harmful[mask].mean(),
                        "Beneficial_Flip_Rate": beneficial[mask].mean(),
                        "Perturbed_Accuracy": perturbed_correct[mask].mean()
                    })

            all_results.extend(trial_results)

# ==========================================
# 5. SUMMARIZE RESULTS
# ==========================================

raw_df = pd.DataFrame(all_results)

summary_df = (
    raw_df.groupby(
        ["Dataset", "Model", "Epsilon", "Margin_Group"],
        observed=True
    )
    .agg(
        Mean_Absolute_Margin=("Mean_Absolute_Margin", "mean"),
        Sample_Count=("Sample_Count", "first"),
        Mean_Flip_Rate=("Flip_Rate", "mean"),
        Std_Flip_Rate=("Flip_Rate", "std"),
        Mean_Harmful_Flip_Rate=("Harmful_Flip_Rate", "mean"),
        Mean_Beneficial_Flip_Rate=("Beneficial_Flip_Rate", "mean"),
        Mean_Perturbed_Accuracy=("Perturbed_Accuracy", "mean")
    )
    .reset_index()
)

output_csv = output_dir / "margin_sensitivity_summary.csv"

summary_df.to_csv(output_csv, index=False)

# ==========================================
# 6. CREATE ONE REPORT FIGURE
# ==========================================

fig, axes = plt.subplots(
    4, 3,
    figsize=(17, 15),
    sharey=True
)

group_order = [
    "G1 - Closest",
    "G2",
    "G3",
    "G4",
    "G5 - Farthest"
]

for row, dataset_name in enumerate(datasets):

    for col, model_name in enumerate(models):

        ax = axes[row, col]

        subset = summary_df[
            (summary_df["Dataset"] == dataset_name) &
            (summary_df["Model"] == model_name)
        ]

        for epsilon in epsilon_values:

            epsilon_data = subset[
                subset["Epsilon"] == epsilon
            ].set_index("Margin_Group").reindex(group_order)

            ax.plot(
                range(1, 6),
                epsilon_data["Mean_Flip_Rate"] * 100,
                marker="o",
                label=f"Epsilon = {epsilon}"
            )

        ax.set_title(
            f"{dataset_name.replace('_', ' ').title()} - {model_name.upper()}"
        )

        ax.set_xticks(range(1, 6))
        ax.set_xticklabels(["G1", "G2", "G3", "G4", "G5"])

        ax.set_xlabel("Margin Group (closest to farthest)")
        ax.set_ylabel("Prediction Flip Rate (%)")

        ax.grid(True, alpha=0.3)

        if row == 0 and col == 0:
            ax.legend()

fig.suptitle(
    "Prediction Instability and Decision-Boundary Proximity",
    fontsize=16
)

plt.tight_layout()

output_figure = output_dir / "margin_sensitivity_analysis.png"

plt.savefig(
    output_figure,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 7. DISPLAY IMPORTANT RESULTS
# ==========================================

print("\n" + "=" * 65)
print("MARGIN SENSITIVITY ANALYSIS COMPLETED")
print("=" * 65)

print("\nResults at epsilon = 0.5:")

print(
    summary_df[
        summary_df["Epsilon"] == 0.5
    ].round(4).to_string(index=False)
)

print("\nCSV saved:", output_csv)
print("Figure saved:", output_figure)
