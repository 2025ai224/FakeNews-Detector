
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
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



from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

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


# Train the model
model.fit(X_train, y_train)

print("\nModel training completed!")

# Save trained pipeline
joblib.dump(model, "models/fake_news_pipeline.joblib")

print("Model saved successfully!")


# Make predictions on test data
y_pred = model.predict(X_test)

# Display first 10 predictions
print("\nActual labels:")
print(y_test.iloc[:10].values)

print("\nPredicted labels:")
print(y_pred[:10])



from sklearn.metrics import accuracy_score

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")


from sklearn.metrics import classification_report
# Display precision, recall and F1-score
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Real", "Fake"]))



# Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Real", "Fake"]
)

display.plot()
plt.title("Fake News Detection - Confusion Matrix")
plt.show()