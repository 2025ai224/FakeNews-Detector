# AI-Based Fake News and Misinformation Detector

A machine learning project by **ByteBuddies** that classifies a news article as REAL or FAKE from its title and text.

**Live app:** https://fakenews-missinformation-detector.streamlit.app/

## Features
- Probability for both REAL and FAKE
- Shows UNCERTAIN when neither probability reaches 60%
- Asks for at least 50 words of article text
- Model performance page with a confusion matrix

## How it works
1. The title and text are cleaned, including removal of source tags such as "(Reuters)".
2. Repeated articles are removed, so no article is in both the training and the test data.
3. TF-IDF converts the text into numbers.
4. Logistic Regression returns the probabilities.

## Files
| File | Work |
|---|---|
| `src/transform.py` | Join both raw files, clean the text, remove empty and repeated articles, save `news.csv` |
| `src/data_loader.py` | Split into 80% training and 20% test data |
| `src/model.py` | ColumnTransformer and model in one Pipeline |
| `src/train.py` | GridSearchCV with 5 folds, save the best pipeline |
| `src/compare_models.py` | Compare with a baseline and other models |
| `src/evaluate.py` | Final score on the test data |
| `src/predict.py` | Load the saved pipeline and predict one new article |
| `src/tracking.py` | Connect MLflow to Databricks |
| `src/viva_page.py`, `src/viva_choices.py` | Viva page of the dashboard |
| `app.py` | Streamlit dashboard |

## Dataset
ISOT Fake and Real News Dataset. Put `Fake.csv` and `True.csv` in `data/raw`. They are too big for GitHub.

| Step | Articles |
|---|---|
| Raw | 44,898 |
| Empty articles removed | 715 |
| Repeated articles removed | 5,599 |
| Final | 38,584 (21,189 real, 17,395 fake) |

In our first version the repeated articles were still there, and 1,743 of the 8,795 test articles (19.8%) were also in the training data. That is why they are removed now.

## Results
Held-out test set of 7,717 articles:

| Metric | Score |
|---|---|
| Accuracy | 99.29% |
| Precision (FAKE) | 99.37% |
| Recall (FAKE) | 99.05% |
| F1-macro | 99.28% |

Tuned with GridSearchCV: 4 values of C x 5 folds = 20 fits. Best C = 100, CV F1-macro = 99.04%. The baseline (always answer the bigger class) has a CV F1-macro of 35.45%.

Model comparison on the training data (5 folds):

| Model | CV F1-macro |
|---|---|
| Baseline | 35.45% |
| Random Forest | 96.63% |
| Untuned Logistic Regression | 98.58% |
| Tuned Logistic Regression | 99.04% |

## Experiment tracking
Every experiment is saved in Databricks MLflow, in `FakeNews-Detector-Experiments`:
- `final-model`: best C, CV score, test scores, confusion matrix and the trained pipeline
- `C-0.1` to `C-100`: score of every fold for each value of C
- `model-comparison`: the baseline and the other models

Copy `.env.example` to `.env` and add your Databricks host and token. The `.env` file is not on GitHub.

## Run locally
```
pip install -r requirements.txt
python -m src.transform
python -m src.train
python -m src.compare_models
python -m src.evaluate
python -m src.predict
streamlit run app.py
```
The trained pipeline and the results are already in the repo, so the last two commands work without the dataset and without a token.

## Limitations
This is not a fact-checker. It learns writing style from the ISOT dataset, so a false story written formally can be marked REAL. It may also be unreliable on non-English text and on topics unlike the training data.

## Team
| Name | Roll number |
|---|---|
| Abdullah Abuzar | 2025-AI-224 |
| Muhammad Abdullah | 2025-AI-210 |
| Muhammed Hamza | 2025-AI-231 |
| Talha Irshad | 2025-AI-229 |
