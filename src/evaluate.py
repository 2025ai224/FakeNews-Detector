import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import pandas as pd

from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.metrics import precision_score, recall_score

from src.data_loader import load_processed_data
from src.tracking import connect_mlflow


def evaluate_model(actual, predicted):

    # Rows = actual class, columns = predicted class
    matrix = confusion_matrix(actual, predicted)

    # Precision and recall are for class 1 (fake)
    results = {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted),
        "recall": recall_score(actual, predicted),
        "f1_macro": f1_score(actual, predicted, average="macro"),
        "confusion_matrix": matrix.tolist()
    }

    print("\n===== Model Evaluation =====")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Precision (fake): {results['precision']:.4f}")
    print(f"Recall (fake): {results['recall']:.4f}")
    print(f"F1 macro: {results['f1_macro']:.4f}")
    print("Confusion matrix:")
    print(matrix)

    return results


def test_model():

    project_folder = Path(__file__).resolve().parent.parent

    connect_mlflow()

    # Load test data
    _, X_test, _, y_test = load_processed_data()

    # Load the saved pipeline
    model = joblib.load(
        project_folder / "models" / "fake_news_pipeline.joblib"
    )

    # Generate test predictions
    predicted = model.predict(X_test)
    results = evaluate_model(y_test, predicted)

    # Save test results
    output_folder = project_folder / "artifacts"

    with open(output_folder / "test_results.json", "w") as file:
        json.dump(results, file, indent=4)

    # Save the title, actual and predicted class of every test article
    predictions_df = pd.DataFrame({
        "Title": X_test["title"],
        "Actual": y_test,
        "Predicted": predicted
    })

    output_file = output_folder / "test_predictions.csv"
    predictions_df.to_csv(output_file, index=False)

    print(f"\nTest predictions saved: {output_file}")

    # Save 40 random test articles for the game on the dashboard
    word_count = X_test["text"].str.split().str.len()

    samples_df = X_test.assign(label=y_test)
    samples_df = samples_df[word_count.between(50, 250)]
    samples_df = samples_df.sample(40, random_state=42)
    samples_df.to_csv(output_folder / "test_samples.csv", index=False)

    # Save the confusion matrix as a picture
    plot_path = output_folder / "confusion_matrix.png"

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predicted,
        display_labels=["Real", "Fake"]
    )
    plt.title("Confusion Matrix on Test Data")
    plt.savefig(plot_path)
    plt.close()

    # Add the test score to the final-model run made by train.py
    with open(output_folder / "mlflow_model.json", "r") as file:
        model_info = json.load(file)

    with mlflow.start_run(run_id=model_info["run_id"]):

        mlflow.log_param("test_records", len(X_test))
        mlflow.log_metrics({
            "test_accuracy": results["accuracy"],
            "test_precision": results["precision"],
            "test_recall": results["recall"],
            "test_f1": results["f1_macro"]
        })

        mlflow.log_artifact(plot_path)
        mlflow.log_artifact(output_folder / "test_results.json")
        mlflow.log_artifact(output_file)

    print("Test results logged in MLflow!")


if __name__ == "__main__":
    test_model()
