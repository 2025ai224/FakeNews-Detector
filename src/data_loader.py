from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split


def load_processed_data():

    # Get the project folder
    project_folder = Path(__file__).resolve().parent.parent

    # Locate the processed dataset
    file_path = project_folder / "data" / "processed" / "news.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            "Processed dataset not found. Run src.transform first."
        )

    # Read processed dataset (an empty title stays "", not NaN)
    news_df = pd.read_csv(file_path, keep_default_na=False)

    # Separate input features and target
    X = news_df[["title", "text"]]
    y = news_df["label"]

    # Split first: 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Data loading successful!")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":

    X_train, X_test, y_train, y_test = load_processed_data()

    # Check that both parts have the same class balance
    print(f"Fake in training data: {y_train.mean() * 100:.2f}%")
    print(f"Fake in test data: {y_test.mean() * 100:.2f}%")
