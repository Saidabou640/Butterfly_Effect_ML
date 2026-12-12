
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

data_dir = PROJECT_DIR / "data" / "splits"
output_dir = PROJECT_DIR / "results" / "threshold_analysis_corrected"
output_dir.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. SETTINGS
# ==========================================

datasets = ["linear", "two_moons", "circles", "breast_cancer"]

epsilon_values = [0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]

n_trials = 20

threshold_quantiles = np.linspace(0.01, 0.99, 99)

all_results = []
selected_thresholds = []


# ==========================================
# 3. MODEL DEFINITIONS
# ==========================================

def create_models():
    return {
        "perceptron": Perceptron(
            max_iter=1000,
            random_state=42
        ),
        "svm": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale"
        ),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(100,),
            activation="relu",
            solver="adam",
            max_iter=2000,
            random_state=42
        )
    }


# ==========================================
# 4. DECISION SCORES
# ==========================================

def get_scores(model, X, model_name):

    if model_name in ["perceptron", "svm"]:
        return model.decision_function(X)

    return model.predict_proba(X)[:, 1]


def predict_with_threshold(model, scores, threshold):

    return np.where(
        scores >= threshold,
        model.classes_[1],
        model.classes_[0]
    )


# ==========================================
# 5. EXPERIMENT
# ==========================================

for dataset_name in datasets:

    print("\n" + "=" * 60)
    print("DATASET:", dataset_name)
    print("=" * 60)

    # Load original, unstandardized data
    train_data = pd.read_csv(
        data_dir / f"{dataset_name}_train.csv"
    )

    test_data = pd.read_csv(
        data_dir / f"{dataset_name}_test.csv"
    )

    X_train_full = train_data.drop(columns=["label"])
    y_train_full = train_data["label"].to_numpy()

    X_test_raw = test_data.drop(columns=["label"])
    y_test = test_data["label"].to_numpy()

    # Split training data into subtraining and validation
    X_subtrain_raw, X_val_raw, y_subtrain, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        random_state=123,
        stratify=y_train_full
    )

    # Fit scaler ONLY on subtraining data
    scaler = StandardScaler()

    X_subtrain = scaler.fit_transform(X_subtrain_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)

    for model_name, model in create_models().items():

        print("\nModel:", model_name)

        # Train model
        model.fit(X_subtrain, y_subtrain)

        # Default threshold
        default_threshold = (
            0.5 if model_name == "mlp" else 0.0
        )

        # ======================================
        # 6. VALIDATION THRESHOLD CANDIDATES
        # ======================================

        validation_scores = get_scores(
            model, X_val, model_name
        )

        candidate_thresholds = np.unique(
            np.append(
                np.quantile(
                    validation_scores,
                    threshold_quantiles
                ),
                default_threshold
            )
        )

        # ======================================
        # 7. VALIDATION PERTURBATIONS
        # ======================================

        validation_perturbations = []

        for epsilon in epsilon_values:

            for trial in range(n_trials):

                rng = np.random.default_rng(42 + trial)

                noise = rng.normal(
                    0, 1, size=X_val.shape
                )

                X_perturbed = X_val + epsilon * noise

                scores = get_scores(
                    model, X_perturbed, model_name
                )

                validation_perturbations.append(
                    (scores, y_val)
                )

        # ======================================
        # 8. SELECT BEST THRESHOLD
        # ======================================

        best_threshold = None
        best_validation_accuracy = -1

        for threshold in candidate_thresholds:

            accuracies = []

            for scores, true_labels in validation_perturbations:

                predictions = predict_with_threshold(
                    model, scores, threshold
                )

                accuracies.append(
                    accuracy_score(true_labels, predictions)
                )

            mean_accuracy = np.mean(accuracies)

            if mean_accuracy > best_validation_accuracy:

                best_validation_accuracy = mean_accuracy
                best_threshold = threshold

        selected_thresholds.append({
            "Dataset": dataset_name,
            "Model": model_name,
            "Default_Threshold": default_threshold,
            "Selected_Threshold": best_threshold,
            "Best_Validation_Mean_Accuracy": best_validation_accuracy
        })

        print("Default threshold:", default_threshold)
        print("Selected threshold:", round(best_threshold, 6))
        print(
            "Best validation mean accuracy:",
            round(best_validation_accuracy, 4)
        )

        # ======================================
        # 9. TEST EVALUATION
        # ======================================

        for threshold_type, threshold in [
            ("Default", default_threshold),
            ("Selected", best_threshold)
        ]:

            for epsilon in epsilon_values:

                trial_accuracies = []

                for trial in range(n_trials):

                    rng = np.random.default_rng(42 + trial)

                    noise = rng.normal(
                        0, 1, size=X_test.shape
                    )

                    X_perturbed = X_test + epsilon * noise

                    scores = get_scores(
                        model, X_perturbed, model_name
                    )

                    predictions = predict_with_threshold(
                        model, scores, threshold
                    )

                    trial_accuracies.append(
                        accuracy_score(y_test, predictions)
                    )

                all_results.append({
                    "Dataset": dataset_name,
                    "Model": model_name,
                    "Threshold_Type": threshold_type,
                    "Threshold": threshold,
                    "Epsilon": epsilon,
                    "Mean_Test_Accuracy": np.mean(trial_accuracies),
                    "Std_Test_Accuracy": np.std(
                        trial_accuracies,
                        ddof=1
                    )
                })


# ==========================================
# 10. SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(all_results)
thresholds_df = pd.DataFrame(selected_thresholds)

results_df.to_csv(
    output_dir / "threshold_test_results.csv",
    index=False
)

thresholds_df.to_csv(
    output_dir / "selected_thresholds.csv",
    index=False
)

# ==========================================
# 11. DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 65)
print("CORRECTED THRESHOLD EXPERIMENT COMPLETED")
print("=" * 65)

print("\nSelected thresholds:")
print(thresholds_df.round(4).to_string(index=False))

print("\nTest results at epsilon = 0 and 0.5:")

print(
    results_df[
        results_df["Epsilon"].isin([0, 0.5])
    ].round(4).to_string(index=False)
)

print("\nFiles saved in:")
print(output_dir)
