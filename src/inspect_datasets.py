
import pandas as pd

# ==========================================
# Load all four datasets
# ==========================================

datasets = {
    "Linear": pd.concat([
        pd.read_csv("data/splits/linear_train.csv"),
        pd.read_csv("data/splits/linear_test.csv")
    ], ignore_index=True),

    "Two Moons": pd.concat([
        pd.read_csv("data/splits/two_moons_train.csv"),
        pd.read_csv("data/splits/two_moons_test.csv")
    ], ignore_index=True),

    "Circles": pd.concat([
        pd.read_csv("data/splits/circles_train.csv"),
        pd.read_csv("data/splits/circles_test.csv")
    ], ignore_index=True),

    "Breast Cancer": pd.concat([
        pd.read_csv("data/splits/breast_cancer_train.csv"),
        pd.read_csv("data/splits/breast_cancer_test.csv")
    ], ignore_index=True)
}

# ==========================================
# Inspect dataset quality
# ==========================================

for name, df in datasets.items():

    print("\n" + "=" * 50)
    print(f"DATASET: {name}")
    print("=" * 50)

    print("Shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nData types:")
    print(df.dtypes.value_counts())

    print("\nClass distribution:")
    print(df["label"].value_counts())

# ==========================================
# Feature Scale Analysis
# ==========================================

for name, df in datasets.items():

    print("\n" + "=" * 60)
    print(f"FEATURE STATISTICS: {name}")
    print("=" * 60)

    # Exclude the target label
    features = df.drop(columns=["label"])

    # Calculate statistical measurements
    statistics = features.describe().loc[
        ["min", "max", "mean", "std"]
    ]

    print(statistics.T.round(3))
