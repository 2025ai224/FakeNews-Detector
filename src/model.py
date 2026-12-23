from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline


def create_pipeline(model):

    # Each text column gets its own TF-IDF
    prep = ColumnTransformer([
        ("title", TfidfVectorizer(), "title"),
        ("text", TfidfVectorizer(), "text")
    ])

    # Preprocessing and model together in one object
    return Pipeline([
        ("prep", prep),
        ("model", model)
    ])
