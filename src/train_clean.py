import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Load the CLEANED dataset
df = pd.read_csv("data/processed/news_clean.csv", keep_default_na=False)
X = df[["title", "text"]]
y = df["label"]

# Same split settings as before
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Same pipeline as before
preprocessor = ColumnTransformer(
    transformers=[
        ("title_tfidf", TfidfVectorizer(), "title"),
        ("text_tfidf", TfidfVectorizer(), "text"),
    ]
)
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000)),
    ]
)

# Same search: training data only
grid_search = GridSearchCV(
    estimator=model,
    param_grid={"classifier__C": [0.1, 1, 10]},
    cv=5,
    scoring="f1_macro",
    n_jobs=1,
    verbose=2,
)
print("\nStarting GridSearchCV on cleaned data...")
grid_search.fit(X_train, y_train)

print("\nBest Parameters:", grid_search.best_params_)
print("Best CV F1-Macro:", round(grid_search.best_score_, 4))

best_model = grid_search.best_estimator_
joblib.dump(best_model, "models/fake_news_pipeline_clean.joblib")
print("Saved: models/fake_news_pipeline_clean.joblib")

# Test set used ONCE, after the model was chosen
y_pred = best_model.predict(X_test)
print("\nTest Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Real", "Fake"]))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# What does the model rely on now?
names = best_model.named_steps["preprocessor"].get_feature_names_out()
coefs = best_model.named_steps["classifier"].coef_[0]
order = np.argsort(coefs)
print("\nTop 15 words pushing toward REAL:")
for i in order[:15]:
    print(f"  {names[i]:40s} {coefs[i]:.2f}")
print("\nTop 15 words pushing toward FAKE:")
for i in order[::-1][:15]:
    print(f"  {names[i]:40s} {coefs[i]:.2f}")