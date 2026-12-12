import numpy as np
import pandas as pd

from sklearn.datasets import (
    make_classification,
    make_moons,
    make_circles,
    load_breast_cancer
)

print("Libraries imported successfully!")
# ==========================================
# 1. Generate Linear Classification Dataset
# ==========================================

print("\nGenerating Linear Dataset...")

# Reproducibility
RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

# Number of samples
N_SAMPLES = 1000

# Generate two-dimensional input features
X = rng.uniform(-2, 2, size=(N_SAMPLES, 2))

# Define a linear decision boundary
# x2 = 0.6 * x1 + 0.2

y = (X[:, 1] > 0.6 * X[:, 0] + 0.2).astype(int)

# Create a DataFrame
linear_df = pd.DataFrame({
    "feature_1": X[:, 0],
    "feature_2": X[:, 1],
    "label": y
})

# Save dataset
linear_df.to_csv("data/linear.csv", index=False)

# Display information
print("Linear dataset generated successfully!")
print("Dataset shape:", linear_df.shape)
print("\nClass distribution:")
print(linear_df["label"].value_counts())
print("\nFirst five rows:")
print(linear_df.head())


# ==========================================
# 2. Generate Two Moons Dataset
# ==========================================

print("\nGenerating Two Moons Dataset...")

X_moons, y_moons = make_moons(
    n_samples=1000,
    noise=0.10,
    random_state=42
)

moons_df = pd.DataFrame({
    "feature_1": X_moons[:, 0],
    "feature_2": X_moons[:, 1],
    "label": y_moons
})

moons_df.to_csv("data/two_moons.csv", index=False)

print("Two Moons dataset generated successfully!")
print("Dataset shape:", moons_df.shape)
print("Class distribution:")
print(moons_df["label"].value_counts())


# ==========================================
# 3. Generate Circles Dataset
# ==========================================

print("\nGenerating Circles Dataset...")

X_circles, y_circles = make_circles(
    n_samples=1000,
    noise=0.10,
    factor=0.5,
    random_state=42
)

circles_df = pd.DataFrame({
    "feature_1": X_circles[:, 0],
    "feature_2": X_circles[:, 1],
    "label": y_circles
})

circles_df.to_csv("data/circles.csv", index=False)

print("Circles dataset generated successfully!")
print("Dataset shape:", circles_df.shape)
print("Class distribution:")
print(circles_df["label"].value_counts())

# ==========================================
# 4. Load Breast Cancer Wisconsin Dataset
# ==========================================

print("\nLoading Breast Cancer Dataset...")

# Load the real-world dataset from Scikit-learn
cancer = load_breast_cancer()

# Create a DataFrame with the original feature names
cancer_df = pd.DataFrame(
    cancer.data,
    columns=cancer.feature_names
)

# Add the target labels
cancer_df["label"] = cancer.target

# Save the dataset
cancer_df.to_csv("data/breast_cancer.csv", index=False)

# Display information
print("Breast Cancer dataset loaded successfully!")
print("Dataset shape:", cancer_df.shape)

print("\nClass distribution:")
print(cancer_df["label"].value_counts())

print("\nTarget names:")
print(cancer.target_names)

print("\nFirst five rows:")
print(cancer_df.head())
