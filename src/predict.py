from pathlib import Path

import joblib
import pandas as pd

from src.transform import clean_text


def load_model():

    project_folder = Path(__file__).resolve().parent.parent

    return joblib.load(
        project_folder / "models" / "fake_news_pipeline.joblib"
    )


def create_row(title, text):

    # One new row, cleaned the same way as the training data
    new_row = pd.DataFrame([{
        "title": clean_text(title),
        "text": clean_text(text)
    }])

    return new_row


def predict_news(model, title, text):

    new_row = create_row(title, text)

    # Class 0 = real, class 1 = fake
    p_real, p_fake = model.predict_proba(new_row)[0]

    return p_real, p_fake


def explain_prediction(model, title, text):

    new_row = create_row(title, text)
    prep = model.named_steps["prep"]

    # Effect of a word = its TF-IDF number x its weight
    numbers = prep.transform(new_row).toarray()[0]
    weights = model.named_steps["model"].coef_[0]

    effects = pd.Series(
        numbers * weights,
        index=prep.get_feature_names_out()
    )

    # Below 0 pushes toward real, above 0 pushes toward fake
    return effects[effects != 0].sort_values()


if __name__ == "__main__":

    # Load the saved pipeline
    model = load_model()

    title = input("News title: ")
    text = input("News text: ")

    p_real, p_fake = predict_news(model, title, text)

    print("\n===== Live Prediction =====")
    print(f"Real: {p_real * 100:.2f}%")
    print(f"Fake: {p_fake * 100:.2f}%")
