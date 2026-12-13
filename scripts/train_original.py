
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression


# Load dataset
df = pd.read_csv("data/processed/news.csv")

# Input features and target
X = df[["title", "text"]]
y = df["label"]


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display dataset sizes
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts(normalize=True).round(3))

print("\nTesting class distribution:")
print(y_test.value_counts(normalize=True).round(3))


# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("title_tfidf", TfidfVectorizer(), "title"),
        ("text_tfidf", TfidfVectorizer(), "text")
    ]
)


# Complete machine learning pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ]
)


# Define hyperparameter search space
param_grid = {
    "classifier__C": [0.1, 1, 10]
}


# Create GridSearchCV
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring="f1_macro",
    n_jobs=1,
    verbose=2
)


# Perform hyperparameter tuning using training data only
print("\nStarting GridSearchCV...")

grid_search.fit(X_train, y_train)

print("\nHyperparameter tuning completed!")

# Display best results
print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross-Validation F1-Macro Score:")
print(round(grid_search.best_score_, 4))


# Get the best trained pipeline
best_model = grid_search.best_estimator_


# Save the best pipeline
joblib.dump(best_model, "models/fake_news_pipeline.joblib")

print("\nBest model saved successfully!")


# Final evaluation on held-out test data
y_pred = best_model.predict(X_test)

print("\nFinal Test Accuracy:")
print(round(accuracy_score(y_test, y_pred) * 100, 2), "%")


print("\nFinal Classification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Real", "Fake"]
    )
)


# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nFinal Confusion Matrix:")
print(cm)


# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Real", "Fake"]
)

display.plot()
plt.title("Fake News Detection - Tuned Model Confusion Matrix")
plt.show()
