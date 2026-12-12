
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Input and output folders
input_dir = PROJECT_DIR / "data" / "splits"
output_dir = PROJECT_DIR / "data" / "standardized"
scaler_dir = PROJECT_DIR / "results" / "scalers"

output_dir.mkdir(parents=True, exist_ok=True)
scaler_dir.mkdir(parents=True, exist_ok=True)

datasets = [
    "linear",
    "two_moons",
    "circles",
    "breast_cancer"
]

for name in datasets:

    print(f"\nStandardizing {name} dataset...")

    # Load training and testing data
    train_data = pd.read_csv(input_dir / f"{name}_train.csv")
    test_data = pd.read_csv(input_dir / f"{name}_test.csv")

    # Separate features and labels
    X_train = train_data.drop(columns=["label"])
    y_train = train_data["label"]

    X_test = test_data.drop(columns=["label"])
    y_test = test_data["label"]

    # Create the scaler
    scaler = StandardScaler()

    # Fit ONLY on training data
    X_train_scaled = scaler.fit_transform(X_train)

    # Transform testing data using training parameters
    X_test_scaled = scaler.transform(X_test)

    # Convert back to DataFrames
    X_train_scaled = pd.DataFrame(
        X_train_scaled,
        columns=X_train.columns
    )

    X_test_scaled = pd.DataFrame(
        X_test_scaled,
        columns=X_test.columns
    )

    # Restore labels
    X_train_scaled["label"] = y_train.to_numpy()
    X_test_scaled["label"] = y_test.to_numpy()

    # Save standardized datasets
    X_train_scaled.to_csv(
        output_dir / f"{name}_train_scaled.csv",
        index=False
    )

    X_test_scaled.to_csv(
        output_dir / f"{name}_test_scaled.csv",
        index=False
    )

    # Save the fitted scaler for future experiments
    joblib.dump(
        scaler,
        scaler_dir / f"{name}_scaler.joblib"
    )

    # Display verification
    print("Training observations:", len(X_train_scaled))
    print("Testing observations:", len(X_test_scaled))
    print("Training feature means (first 3):")
    print(X_train_scaled.drop(columns=["label"]).mean().head(3).round(4))

print("\nAll datasets standardized successfully!")
