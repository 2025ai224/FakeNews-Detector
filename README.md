# AI-Based Fake News and Misinformation Detector

A machine learning project by **ByteBuddies** that classifies a news article as REAL or FAKE from its title and text.

**Live app:** https://fakenews-missinformation-detector.streamlit.app/

## Features
- Probability for both REAL and FAKE
- Shows UNCERTAIN when neither probability reaches 60%
- Asks for at least 50 words of article text
- Model performance page with a confusion matrix

## How it works
1. The title and text are cleaned, including removal of source tags.
2. TF-IDF converts the text into numbers.
3. Logistic Regression returns the probabilities.

## Dataset
ISOT Fake and Real News Dataset (43,974 articles after cleaning).

## Results
Held-out test set of 8,795 articles:

| Metric | Score |
|---|---|
| Accuracy | 99.30% |
| Precision (FAKE) | 99.23% |
| Recall (FAKE) | 99.41% |
| F1-score (FAKE) | 99.32% |

Tuned with GridSearchCV (5-fold cross-validation), best C = 10.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
This is not a fact-checker. It learns writing style from the ISOT dataset, so a false story written formally can be marked REAL. It may also be unreliable on non-English text and on topics unlike the training data.

## Team
| Name | Roll number |
|---|---|
| Abdullah Abuzar | 2025-AI-224 |
| Muhammad Abdullah | 2025-AI-210 |
| Muhammed Hamza | 2025-AI-231 |
| Talha Irshad | 2025-AI-229 |