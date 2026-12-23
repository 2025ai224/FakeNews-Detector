import json
from pathlib import Path

import mlflow
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from src.data_loader import load_processed_data
from src.model import create_pipeline
from src.tracking import connect_mlflow


def compare_models():

    project_folder = Path(__file__).resolve().parent.parent

    connect_mlflow()

    # Compare on training data only, the test data stays untouched
    X_train, _, y_train, _ = load_processed_data()

    models = {
        # Always answers with the bigger class
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),
        # Default C = 1
        "Untuned Logistic Regression": LogisticRegression(max_iter=1000)
    }

    results = []

    for name, model in models.items():

        print(f"Checking {name}, please wait...")

        scores = cross_val_score(
            create_pipeline(model),
            X_train,
            y_train,
            cv=5,
            scoring="f1_macro"
        )

        results.append({"Model": name, "CV F1": scores.mean()})

    # Tuned model: its score is already saved by train.py
    params_file = project_folder / "artifacts" / "best_params.json"

    with open(params_file, "r") as file:
        best_params = json.load(file)

    results.append({
        "Model": "Tuned Logistic Regression",
        "CV F1": best_params["best_score"]
    })

    # Create comparison table
    comparison = pd.DataFrame(results)

    print("\n===== Model Comparison =====")
    print(comparison.to_string(index=False, float_format="%.4f"))

    # Save comparison results
    output_file = project_folder / "artifacts" / "model_comparison.csv"
    comparison.to_csv(output_file, index=False)

    print(f"\nComparison saved: {output_file}")

    # Record every model in Databricks MLflow
    with mlflow.start_run(run_name="model-comparison"):

        for result in results:

            with mlflow.start_run(run_name=result["Model"], nested=True):
                mlflow.log_param("model", result["Model"])
                mlflow.log_metric("cv_f1", result["CV F1"])

        mlflow.log_artifact(output_file)

    print("Comparison logged in MLflow!")


if __name__ == "__main__":
    compare_models()
