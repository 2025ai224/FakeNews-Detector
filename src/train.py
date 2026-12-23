import json
import warnings
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

from src.data_loader import load_processed_data
from src.model import create_pipeline
from src.tracking import connect_mlflow


# scikit-learn 1.10 warns that C will be renamed in the future.
# C still works the same, so hide this message
warnings.filterwarnings("ignore", category=FutureWarning)


# Search settings
PARAM_GRID = {"model__C": [0.1, 1, 10, 100]}
FOLDS = 5
SCORING = "f1_macro"


def train_model():

    project_folder = Path(__file__).resolve().parent.parent

    # Connect first, so a wrong token stops here and not after training
    connect_mlflow()

    # Load data (the test part is not used here)
    X_train, _, y_train, _ = load_processed_data()

    # Create pipeline
    pipeline = create_pipeline(LogisticRegression(max_iter=1000))

    # Try every C with cross-validation, on training data only
    print("\nSearching best parameters, please wait...")

    search = GridSearchCV(
        pipeline,
        PARAM_GRID,
        cv=FOLDS,
        scoring=SCORING,
        verbose=2
    )

    search.fit(X_train, y_train)

    # Score of every C
    results = pd.DataFrame({
        "C": PARAM_GRID["model__C"],
        "CV F1": search.cv_results_["mean_test_score"]
    })

    print("\n===== Search Results =====")
    print(results.to_string(index=False))
    print(f"\nBest parameters: {search.best_params_}")
    print(f"Best CV F1: {search.best_score_:.4f}")

    # Prepare folders
    models_folder = project_folder / "models"
    models_folder.mkdir(parents=True, exist_ok=True)

    output_folder = project_folder / "artifacts"
    output_folder.mkdir(parents=True, exist_ok=True)

    # Save the best pipeline (already trained on all training data)
    model_path = models_folder / "fake_news_pipeline.joblib"
    joblib.dump(search.best_estimator_, model_path)
    print(f"Best pipeline saved: {model_path}")

    # Save search results
    results.to_csv(output_folder / "search_results.csv", index=False)

    with open(output_folder / "best_params.json", "w") as file:
        json.dump(
            {
                "best_params": search.best_params_,
                "best_score": search.best_score_,
                "folds": FOLDS,
                "scoring": SCORING,
                "training_records": len(X_train)
            },
            file,
            indent=4
        )

    # Record everything in Databricks MLflow
    print("\nSaving results in MLflow, please wait...")

    with mlflow.start_run(run_name="final-model") as run:

        mlflow.log_params(search.best_params_)
        mlflow.log_param("folds", FOLDS)
        mlflow.log_param("scoring", SCORING)
        mlflow.log_param("training_records", len(X_train))
        mlflow.log_metric("cv_f1", search.best_score_)

        # One run for every C, with the score of each fold
        for i, params in enumerate(search.cv_results_["params"]):

            with mlflow.start_run(
                run_name=f"C-{params['model__C']}",
                nested=True
            ):

                mlflow.log_params(params)

                for fold in range(FOLDS):
                    mlflow.log_metric(
                        f"fold_{fold + 1}_f1",
                        search.cv_results_[f"split{fold}_test_score"][i]
                    )

                mlflow.log_metric(
                    "cv_f1",
                    search.cv_results_["mean_test_score"][i]
                )

        # Files and the final pipeline
        mlflow.log_artifact(output_folder / "search_results.csv")
        mlflow.log_artifact(output_folder / "best_params.json")

        model_info = mlflow.sklearn.log_model(
            search.best_estimator_,
            name="model",
            input_example=pd.DataFrame([{
                "title": "News title",
                "text": "News text"
            }])
        )

    # Remember the run, so evaluate.py can add the test score to it
    info_file = output_folder / "mlflow_model.json"

    with open(info_file, "w") as file:
        json.dump(
            {
                "run_id": run.info.run_id,
                "model_uri": model_info.model_uri
            },
            file,
            indent=4
        )

    print("Final model logged in MLflow!")
    print(f"Model URI: {model_info.model_uri}")


if __name__ == "__main__":
    train_model()
