
import pandas as pd
import matplotlib.pyplot as plt

# Load the datasets
linear = pd.read_csv("data/linear.csv")
moons = pd.read_csv("data/two_moons.csv")
circles = pd.read_csv("data/circles.csv")
cancer = pd.read_csv("data/breast_cancer.csv")

# Create a figure with four plots
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# 1. Linear dataset
axes[0, 0].scatter(
    linear["feature_1"],
    linear["feature_2"],
    c=linear["label"],
    cmap="coolwarm",
    alpha=0.7
)
axes[0, 0].set_title("Linear Dataset")

# 2. Two Moons dataset
axes[0, 1].scatter(
    moons["feature_1"],
    moons["feature_2"],
    c=moons["label"],
    cmap="coolwarm",
    alpha=0.7
)
axes[0, 1].set_title("Two Moons Dataset")

# 3. Circles dataset
axes[1, 0].scatter(
    circles["feature_1"],
    circles["feature_2"],
    c=circles["label"],
    cmap="coolwarm",
    alpha=0.7
)
axes[1, 0].set_title("Circles Dataset")

# 4. Breast Cancer dataset
axes[1, 1].scatter(
    cancer["mean radius"],
    cancer["mean texture"],
    c=cancer["label"],
    cmap="coolwarm",
    alpha=0.7
)
axes[1, 1].set_title("Breast Cancer Dataset")
axes[1, 1].set_xlabel("Mean Radius")
axes[1, 1].set_ylabel("Mean Texture")

# Improve layout
for ax in axes.flat:
    if ax != axes[1, 1]:
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
    ax.grid(alpha=0.2)

plt.tight_layout()

# Save the figure
plt.savefig(
    "figures/all_datasets.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
