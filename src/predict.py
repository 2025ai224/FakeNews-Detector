import joblib
import pandas as pd
from text_cleaning import clean_text

# Load the saved machine learning pipeline (trained on cleaned data)
model = joblib.load("models/fake_news_pipeline_clean.joblib")

print("Fake News Detection System")
print("--------------------------")

# Get news details from the user
title = input("Enter news title: ")
text = input("Enter news article text: ")

# Clean the input the same way as the training data
new_news = pd.DataFrame([
    {
        "title": clean_text(title),
        "text": clean_text(text)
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

print("\nNote: This is a model estimate based on the ISOT dataset, not factual verification.")