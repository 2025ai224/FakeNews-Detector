from pathlib import Path

import mlflow

from dotenv import load_dotenv


EXPERIMENT_NAME = (
    "/Users/2025ai224@student.uet.edu.pk/"
    "FakeNews-Detector-Experiments"
)


def connect_mlflow():

    project_folder = Path(__file__).resolve().parent.parent

    # Load Databricks host and token from .env
    load_dotenv(project_folder / ".env")

    # Connect MLflow to Databricks
    mlflow.set_tracking_uri("databricks")
    mlflow.set_experiment(EXPERIMENT_NAME)

    print("Connected to Databricks MLflow!")
    print(f"Experiment: {EXPERIMENT_NAME}")


