
import joblib
import pandas as pd


# Load the saved machine learning pipeline
model = joblib.load("models/fake_news_pipeline.joblib")

print("Fake News Detection System")
print("--------------------------")

# Get news details from the user
title = input("Enter news title: ")
text = input("Enter news article text: ")


# Prepare input in the same format used during training
new_news = pd.DataFrame([
    {
        "title": title,
        "text": text
    }
])


# Make prediction
prediction = model.predict(new_news)[0]

# Get prediction probability
probabilities = model.predict_proba(new_news)[0]
prediction_probability = probabilities[prediction]


# Display result
print("\nPrediction Result:")

if prediction == 1:
    print("Classification: FAKE")
else:
    print("Classification: REAL")

print("Model probability:", round(prediction_probability * 100, 2), "%")

print("\nNote: This is a model estimate, not factual verification.")
