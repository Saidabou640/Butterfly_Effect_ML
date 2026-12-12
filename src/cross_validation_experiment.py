
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RESULT_DIR = PROJECT_DIR / "results" / "cross_validation"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

datasets = [
    "linear",
    "two_moons",
    "circles",
    "breast_cancer"
]

models = {
    "Perceptron": Perceptron(max_iter=1000, random_state=42),
    "SVM": SVC(kernel="rbf", C=1.0, gamma="scale"),
    "MLP": MLPClassifier(
        hidden_layer_sizes=(100,),
        activation="relu",
        solver="adam",
        max_iter=2000,
        random_state=42
    )
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision_macro",
    "recall": "recall_macro",
    "f1": "f1_macro"
}

all_results = []

for dataset_name in datasets:
    print(f"\n{'=' * 50}")
    print(f"DATASET: {dataset_name}")
    print(f"{'=' * 50}")

    df = pd.read_csv(DATA_DIR / f"{dataset_name}.csv")

    X = df.drop(columns=["label"])
    y = df["label"]

    for model_name, model in models.items():
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", model)
        ])

        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=1
        )

        result = {
            "Dataset": dataset_name,
            "Model": model_name
        }

        for metric in scoring:
            values = scores[f"test_{metric}"]
            result[f"{metric.capitalize()}_Mean"] = values.mean()
            result[f"{metric.capitalize()}_Std"] = values.std()

        all_results.append(result)

        print(
            f"{model_name}: "
            f"Accuracy = {result['Accuracy_Mean']:.4f} "
            f"+/- {result['Accuracy_Std']:.4f}"
        )

results_df = pd.DataFrame(all_results)

output_file = RESULT_DIR / "cross_validation_results.csv"
results_df.to_csv(output_file, index=False)

print("\nCross-validation completed!")
print(f"Results saved to: {output_file}")
print(results_df.round(4).to_string(index=False))
