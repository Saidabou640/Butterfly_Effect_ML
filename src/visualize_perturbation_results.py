
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.ticker import PercentFormatter
import numpy as np

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

RESULTS_FILE = (
    PROJECT_DIR
    / "results"
    / "perturbations"
    / "perturbation_summary.csv"
)

FIGURES_DIR = PROJECT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD EXPERIMENTAL RESULTS
# ==========================================

results = pd.read_csv(RESULTS_FILE)

datasets = [
    "linear",
    "two_moons",
    "circles",
    "breast_cancer"
]

models = ["perceptron", "svm", "mlp"]

dataset_titles = {
    "linear": "Linear",
    "two_moons": "Two Moons",
    "circles": "Circles",
    "breast_cancer": "Breast Cancer"
}

model_titles = {
    "perceptron": "Perceptron",
    "svm": "SVM",
    "mlp": "MLP"
}

# Check required columns
required_columns = [
    "Dataset",
    "Model",
    "Epsilon",
    "Mean_Accuracy",
    "Std_Accuracy",
    "Mean_Flip_Rate",
    "Std_Flip_Rate"
]

missing_columns = [
    column for column in required_columns
    if column not in results.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in CSV: {missing_columns}"
    )


# ==========================================
# 3. PREPARE EQUALLY SPACED EPSILON POSITIONS
# ==========================================

epsilon_values = sorted(
    results["Epsilon"].unique()
)

# Map actual epsilon values to equally spaced positions
epsilon_positions = {
    value: index
    for index, value in enumerate(epsilon_values)
}

# Generate readable labels automatically
epsilon_labels = [
    f"{value:.2f}".rstrip("0").rstrip(".")
    if value != 0 else "0"
    for value in epsilon_values
]


# ==========================================
# 4. DETERMINE FLIP-RATE AXIS SCALE
# ==========================================

max_flip = (
    results["Mean_Flip_Rate"] +
    results["Std_Flip_Rate"]
).max()

flip_upper = max(
    0.25,
    np.ceil(max_flip / 0.05) * 0.05
)


# ==========================================
# 5. CREATE FIGURE
# ==========================================

fig, axes = plt.subplots(
    nrows=4,
    ncols=2,
    figsize=(15, 18)
)


# ==========================================
# 6. PLOT RESULTS FOR EACH DATASET
# ==========================================

for row, dataset in enumerate(datasets):

    for model in models:

        subset = results[
            (results["Dataset"] == dataset) &
            (results["Model"] == model)
        ].sort_values("Epsilon")

        if subset.empty:
            print(
                f"WARNING: No data for {dataset} - {model}"
            )
            continue

        # Convert epsilon values to equally spaced positions
        x_positions = (
            subset["Epsilon"]
            .map(epsilon_positions)
        )

        # --------------------------------------
        # Accuracy
        # --------------------------------------

        axes[row, 0].errorbar(
            x_positions,
            subset["Mean_Accuracy"],
            yerr=subset["Std_Accuracy"],
            marker="o",
            markersize=5,
            capsize=3,
            linewidth=1.8,
            label=model_titles[model]
        )

        # --------------------------------------
        # Prediction Flip Rate
        # --------------------------------------

        axes[row, 1].errorbar(
            x_positions,
            subset["Mean_Flip_Rate"],
            yerr=subset["Std_Flip_Rate"],
            marker="o",
            markersize=5,
            capsize=3,
            linewidth=1.8,
            label=model_titles[model]
        )

    # ======================================
    # 7. ACCURACY SUBPLOT SETTINGS
    # ======================================

    ax_acc = axes[row, 0]

    ax_acc.set_title(
        f"{dataset_titles[dataset]} - Accuracy",
        fontsize=13,
        fontweight="bold"
    )

    ax_acc.set_xlabel(
        "Perturbation Strength ($\\epsilon$)",
        fontsize=11
    )

    ax_acc.set_ylabel(
        "Accuracy",
        fontsize=11
    )

    ax_acc.set_ylim(0, 1.05)

    ax_acc.yaxis.set_major_formatter(
        PercentFormatter(1.0)
    )

    # Equally spaced x-axis positions and labels
    ax_acc.set_xticks(
        range(len(epsilon_values))
    )

    ax_acc.set_xticklabels(
        epsilon_labels,
        fontsize=10
    )

    ax_acc.set_xlim(
        -0.3,
        len(epsilon_values) - 0.7
    )

    ax_acc.grid(
        True,
        alpha=0.3
    )

    ax_acc.tick_params(
        axis="both",
        labelsize=10
    )

    # ======================================
    # 8. FLIP-RATE SUBPLOT SETTINGS
    # ======================================

    ax_flip = axes[row, 1]

    ax_flip.set_title(
        f"{dataset_titles[dataset]} - Prediction Flip Rate",
        fontsize=13,
        fontweight="bold"
    )

    ax_flip.set_xlabel(
        "Perturbation Strength ($\\epsilon$)",
        fontsize=11
    )

    ax_flip.set_ylabel(
        "Prediction Flip Rate",
        fontsize=11
    )

    ax_flip.set_ylim(
        0,
        flip_upper
    )

    ax_flip.yaxis.set_major_formatter(
        PercentFormatter(1.0)
    )

    # Same equally spaced positions and labels
    ax_flip.set_xticks(
        range(len(epsilon_values))
    )

    ax_flip.set_xticklabels(
        epsilon_labels,
        fontsize=10
    )

    ax_flip.set_xlim(
        -0.3,
        len(epsilon_values) - 0.7
    )

    ax_flip.grid(
        True,
        alpha=0.3
    )

    ax_flip.tick_params(
        axis="both",
        labelsize=10
    )


# ==========================================
# 9. SHARED LEGEND
# ==========================================

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=3,
    fontsize=12,
    frameon=False,
    bbox_to_anchor=(0.5, 0.995)
)


# ==========================================
# 10. FIGURE TITLE AND LAYOUT
# ==========================================

fig.suptitle(
    "Effect of Input Perturbations on Machine Learning Models",
    fontsize=16,
    fontweight="bold",
    y=1.02
)

fig.tight_layout(
    rect=[0, 0, 1, 0.97]
)


# ==========================================
# 11. SAVE HIGH-QUALITY FIGURES
# ==========================================

png_path = FIGURES_DIR / "perturbation_analysis.png"

pdf_path = FIGURES_DIR / "perturbation_analysis.pdf"

# High-resolution PNG
fig.savefig(
    png_path,
    dpi=600,
    bbox_inches="tight"
)

# Vector PDF for publication
fig.savefig(
    pdf_path,
    bbox_inches="tight"
)


# ==========================================
# 12. DISPLAY RESULTS
# ==========================================

print("\nVisualization saved successfully!")

print(f"PNG file: {png_path}")
print(f"PDF file: {pdf_path}")

print("\nDisplayed perturbation levels:")

for value in epsilon_values:
    print(f"  {value}")

plt.show()
