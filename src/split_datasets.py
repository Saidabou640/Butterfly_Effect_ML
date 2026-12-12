
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Create a folder to save the splits
output_dir = PROJECT_DIR / "data" / "splits"
output_dir.mkdir(parents=True, exist_ok=True)

# Our four datasets
datasets = [
    "linear",
    "two_moons",
    "circles",
    "breast_cancer"
]

# Split each dataset
for name in datasets:

    print(f"\nProcessing {name} dataset...")

    # Load dataset
    file_path = PROJECT_DIR / "data" / f"{name}.csv"
    df = pd.read_csv(file_path)

    # Separate features (X) and target (y)
    X = df.drop(columns=["label"])
    y = df["label"]

    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Combine features and labels
    train_data = X_train.copy()
    train_data["label"] = y_train

    test_data = X_test.copy()
    test_data["label"] = y_test

    # Save the datasets
    train_data.to_csv(output_dir / f"{name}_train.csv", index=False)
    test_data.to_csv(output_dir / f"{name}_test.csv", index=False)

    # Display results
    print("Original observations:", len(df))
    print("Training observations:", len(train_data))
    print("Testing observations:", len(test_data))

print("\nAll datasets successfully split!")
