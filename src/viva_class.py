import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import load_model
from src.viva_choices import get_code



OUTPUT_FOLDER = Path(__file__).resolve().parent.parent / "artifacts"


@st.cache_data
def get_values():
    """Read every number of this page from the saved model and results."""

    model = load_model()
    prep = model.named_steps["prep"]
    title_words = len(prep.named_transformers_["title"].vocabulary_)
    text_words = len(prep.named_transformers_["text"].vocabulary_)

    with open(OUTPUT_FOLDER / "best_params.json", "r") as file:
        best = json.load(file)

    with open(OUTPUT_FOLDER / "test_results.json", "r") as file:
        results = json.load(file)

    folds = best["folds"]
    (tn, fp), (fn, tp) = results["confusion_matrix"]

    values = len(pd.read_csv(OUTPUT_FOLDER / "search_results.csv"))

    return {
        "title_words": f"{title_words:,}",
        "text_words": f"{text_words:,}",
        "inputs": f"{title_words + text_words:,}",
        "steps": int(model.named_steps["model"].n_iter_[0]),
        "folds": folds,
        "best_c": best["best_params"]["model__C"],
        "cv": f"{best['best_score']:.4f}",
        "test_f1": f"{results['f1_macro']:.4f}",
        "train_rows": f"{best['training_records']:,}",
        "test_rows": f"{tn + fp + fn + tp:,}",
        "tn": f"{tn:,}",
        "fp": fp,
        "fn": fn,
        "tp": f"{tp:,}",
        "values": values,
        "fits": values * folds
    }


# Questions that sir gave us in class, with other ways to ask them.
# The names in { } are filled with values from the project files.
CLASS_QUESTIONS = [
    {
        "topic": "Input, output and layers",
        "question": "What is the size of your input, and why?",
        "ask": "How many numbers does the model see for one article?",
        "answer": "We give 2 columns: title and text. TF-IDF changes them to {inputs} numbers, one for each word it learned: {title_words} from titles and {text_words} from texts.",
        "file": "src/model.py",
        "code": "prep = ColumnTransformer([",
        "lines": 4
    },
    {
        "topic": "Input, output and layers",
        "question": "What is your output, and what does it tell you?",
        "ask": "What do the two percentages mean?",
        "answer": "Two probabilities: real and fake. Together they are 100%. The bigger one is the answer.",
        "file": "src/predict.py",
        "code": "p_real, p_fake = model.predict_proba(new_row)[0]",
        "lines": 1
    },
    {
        "topic": "Input, output and layers",
        "question": "Do you have hidden layers or neurons?",
        "ask": "Is this a neural network?",
        "answer": "No. Logistic Regression has no hidden layer. But its calculation is like one neuron: inputs x weights + start value, then Sigmoid.",
        "file": "src/train.py",
        "code": "pipeline = create_pipeline(",
        "lines": 1
    },
    {
        "topic": "Input, output and layers",
        "question": "How many weights did the model learn?",
        "ask": "Where is the knowledge of your model stored?",
        "answer": "{inputs} weights, one for each word column, and 1 start value. They are in `coef_` and `intercept_`.",
        "file": "src/predict.py",
        "code": "weights = model.named_steps[\"model\"].coef_[0]",
        "lines": 1
    },
    {
        "topic": "Activation function",
        "question": "Which activation function is used, and why?",
        "ask": "How does a score become a percentage?",
        "answer": "We do not write one. Logistic Regression uses Sigmoid inside. It changes any score to a number between 0 and 1, so we can read it as a probability.",
        "file": "src/predict.py",
        "code": "p_real, p_fake = model.predict_proba(new_row)[0]",
        "lines": 1
    },
    {
        "topic": "Activation function",
        "question": "Why Sigmoid here, but ReLU in BikeWise?",
        "ask": "Can I use ReLU for a probability?",
        "answer": "Here we need a probability between 0 and 1. In BikeWise ReLU is inside the hidden layer, to learn curves. ReLU can give any positive number, so it is not a probability.",
        "file": "src/train.py",
        "code": "pipeline = create_pipeline(",
        "lines": 1
    },
    {
        "topic": "Forward and backward pass",
        "question": "Where is the forward pass in this project?",
        "ask": "What happens inside predict?",
        "answer": "There is no line called forward. `predict` does the same job: text to TF-IDF, numbers x weights, then the answer.",
        "file": "src/evaluate.py",
        "code": "predicted = model.predict(X_test)",
        "lines": 1
    },
    {
        "topic": "Forward and backward pass",
        "question": "Where is the backward pass?",
        "ask": "How do the weights change?",
        "answer": "We write no backward pass. `fit` does the learning inside scikit-learn: it changes the weights step by step until the loss is small. The final model needed {steps} steps.",
        "file": "src/train.py",
        "code": "search.fit(X_train, y_train)",
        "lines": 1
    },
    {
        "topic": "Forward and backward pass",
        "question": "Why is there no training loop with epochs?",
        "ask": "Where are your epochs and batches?",
        "answer": "scikit-learn has the loop inside `fit`. In PyTorch we write it ourselves. `max_iter=1000` is the most steps it may take.",
        "file": "src/train.py",
        "code": "pipeline = create_pipeline(",
        "lines": 1
    },
    {
        "topic": "Forward and backward pass",
        "question": "How many times was the model trained?",
        "ask": "How often does fit run in your search?",
        "answer": "{values} values of C x {folds} folds = {fits} fits. Then the best one is trained once more on all training data.",
        "file": "src/train.py",
        "code": "search = GridSearchCV(",
        "lines": 7
    },
    {
        "topic": "Error and loss function",
        "question": "Where do you compare the output with the real label?",
        "ask": "Which line finds your mistakes?",
        "answer": "In training it happens inside `fit`. For the final result `evaluate_model` compares real and predicted labels.",
        "file": "src/evaluate.py",
        "code": "matrix = confusion_matrix(actual, predicted)",
        "lines": 1
    },
    {
        "topic": "Error and loss function",
        "question": "Which loss function is used, and why?",
        "ask": "What does the model try to make small?",
        "answer": "Log loss, also called cross-entropy. It is part of Logistic Regression and is made for classes. A wrong answer with high confidence gets a big loss. A penalty for big weights is added, and C controls it.",
        "file": "src/train.py",
        "code": "PARAM_GRID = {\"model__C\"",
        "lines": 1
    },
    {
        "topic": "Error and loss function",
        "question": "Is F1 your loss function?",
        "ask": "Does the model learn from F1?",
        "answer": "No. The model learns from log loss. F1-macro only compares the values of C, and shows us how good the result is.",
        "file": "src/train.py",
        "code": "SCORING = ",
        "lines": 1
    },
    {
        "topic": "Error and loss function",
        "question": "Why not MSELoss?",
        "ask": "Can I use the loss of BikeWise here?",
        "answer": "MSELoss is the usual choice for numbers, like rented bikes. Real or fake is a class, so log loss fits better.",
        "file": "src/train.py",
        "code": "pipeline = create_pipeline(",
        "lines": 1
    },
    {
        "topic": "torch.no_grad()",
        "question": "Did you use torch.no_grad()?",
        "ask": "How do you make sure the model does not learn from test data?",
        "answer": "No, this project has no PyTorch. In scikit-learn only `fit` learns. `predict` never changes the model, so nothing must be switched off.",
        "file": "src/evaluate.py",
        "code": "predicted = model.predict(X_test)",
        "lines": 1
    },
    {
        "topic": "CPU or GPU",
        "question": "Where did you train, on CPU or GPU?",
        "ask": "Which part of your laptop did the work?",
        "answer": "On the CPU of our laptop. We use normal scikit-learn, which works on the CPU.",
        "file": "src/train.py",
        "code": "search.fit(X_train, y_train)",
        "lines": 1
    },
    {
        "topic": "CPU or GPU",
        "question": "Why is the CPU enough?",
        "ask": "Would a GPU give a better score?",
        "answer": "Most TF-IDF numbers are 0, and scikit-learn stores only the others, so it is quick. The search took minutes. A GPU could change the time, not the idea or the quality of the model.",
        "file": "src/train.py",
        "code": "search = GridSearchCV(",
        "lines": 7
    },
    {
        "topic": "CPU or GPU",
        "question": "What does n_jobs=-1 do?",
        "ask": "Can your CPU do several things at once?",
        "answer": "It uses all CPU cores. We use it for the Random Forest, because its trees can be trained at the same time.",
        "file": "src/compare_models.py",
        "code": "n_jobs=-1",
        "lines": 1
    },
    {
        "topic": "CPU or GPU",
        "question": "Is Databricks training your model?",
        "ask": "What does the cloud do in your project?",
        "answer": "No. The training runs on our laptop. Databricks MLflow only stores the scores, files and the model.",
        "file": "src/tracking.py",
        "code": "mlflow.set_tracking_uri(\"databricks\")",
        "lines": 2
    },
    {
        "topic": "Data and split",
        "question": "What is the size of your training and test data, and why?",
        "ask": "How many articles did your model never see?",
        "answer": "{train_rows} for training and {test_rows} for testing: 80% and 20%. The model needs many examples to learn, and {test_rows} are enough for a reliable test.",
        "file": "src/data_loader.py",
        "code": "X_train, X_test, y_train, y_test = train_test_split(",
        "lines": 6
    },
    {
        "topic": "Data and split",
        "question": "What does random_state=42 do, and why 42?",
        "ask": "If I run your code on my laptop, do I get the same test articles?",
        "answer": "Yes, with the same data. It fixes the random mixing. The number has no special meaning, any fixed number works.",
        "file": "src/data_loader.py",
        "code": "random_state=42",
        "lines": 1
    },
    {
        "topic": "Data and split",
        "question": "What is the purpose of stratify=y?",
        "ask": "What if all the fake articles go into the test part?",
        "answer": "That cannot happen with `stratify`. Both parts keep the same share of real and fake.",
        "file": "src/data_loader.py",
        "code": "stratify=y",
        "lines": 1
    },
    {
        "topic": "Data and split",
        "question": "Why do you use _ in this line?",
        "ask": "Is there any test data in train.py?",
        "answer": "The function returns four parts. `_` takes the test parts and we do not use them. So the test data does not touch the training.",
        "file": "src/train.py",
        "code": "X_train, _, y_train, _ = load_processed_data()",
        "lines": 1
    },
    {
        "topic": "Data and split",
        "question": "Why did you remove repeated articles?",
        "ask": "Can a score be too good?",
        "answer": "Yes. If the same article is in training and test, the model already knows the answer. This is data leakage. We found it in our first version and removed the copies.",
        "file": "src/transform.py",
        "code": "news_df = news_df.drop_duplicates(subset=\"text\")",
        "lines": 1
    },
    {
        "topic": "Data and split",
        "question": "What does clean_text remove, and why?",
        "ask": "Could your model cheat by reading the name of the news agency?",
        "answer": "Yes, before the cleaning. Almost every real article had `(Reuters)`. We remove such tags, so the model must use the writing.",
        "file": "src/transform.py",
        "code": "SOURCE_TAGS = [",
        "lines": 6
    },
    {
        "topic": "Pipeline and TF-IDF",
        "question": "What does TF-IDF do with a word?",
        "ask": "The word 'the' is in every article. Is it important for your model?",
        "answer": "TF-IDF gives a small number to words that are in most articles, and a bigger one to words that are rare. So `the` counts little.",
        "file": "src/model.py",
        "code": "(\"text\", TfidfVectorizer(), \"text\")",
        "lines": 1
    },
    {
        "topic": "Pipeline and TF-IDF",
        "question": "What happens with a word that the model never saw?",
        "ask": "I write a word that I invented. What does your model do?",
        "answer": "It is ignored. TF-IDF only knows the words from the training data.",
        "file": "src/predict.py",
        "code": "numbers = prep.transform(new_row).toarray()[0]",
        "lines": 1
    },
    {
        "topic": "Pipeline and TF-IDF",
        "question": "What is the purpose of the Pipeline?",
        "ask": "What goes wrong if I fit TF-IDF before the split?",
        "answer": "TF-IDF would learn words from the test articles. The Pipeline runs `fit` on training data only, also in every fold.",
        "file": "src/model.py",
        "code": "return Pipeline([",
        "lines": 4
    },
    {
        "topic": "Pipeline and TF-IDF",
        "question": "Why does the title have its own TF-IDF?",
        "ask": "Is a word in the title the same as in the text for you?",
        "answer": "No. Each has its own column and its own weight. A word can mean more in a title.",
        "file": "src/model.py",
        "code": "(\"title\", TfidfVectorizer(), \"title\")",
        "lines": 2
    },
    {
        "topic": "Search and folds",
        "question": "Why 5 folds, and what is one fold?",
        "ask": "How many times is one article used for checking?",
        "answer": "One fold is one fifth of the training data. Every article is used once for checking and 4 times for learning. The average of 5 scores is more reliable than one score.",
        "file": "src/train.py",
        "code": "FOLDS = 5",
        "lines": 1
    },
    {
        "topic": "Search and folds",
        "question": "What does C do, and what if it is very small?",
        "ask": "How do you control how strongly the model follows the training data?",
        "answer": "With C. A small C keeps the weights small, so the model is simple and can miss patterns. A big C lets the weights grow. Our best C is {best_c}.",
        "file": "src/train.py",
        "code": "PARAM_GRID = {\"model__C\"",
        "lines": 1
    },
    {
        "topic": "Search and folds",
        "question": "Who chose the best C, you or the program?",
        "ask": "Did you look at the test score before you chose C?",
        "answer": "The program: GridSearchCV takes the C with the best average F1 on the folds. The test data was not part of the choice.",
        "file": "src/train.py",
        "code": "search = GridSearchCV(",
        "lines": 7
    },
    {
        "topic": "Search and folds",
        "question": "What is best_estimator_?",
        "ask": "After the search, which model do you really save?",
        "answer": "The Pipeline with the best C, trained once more on all training data.",
        "file": "src/train.py",
        "code": "joblib.dump(search.best_estimator_",
        "lines": 1
    },
    {
        "topic": "Search and folds",
        "question": "Why do you compare with a model that always gives the same answer?",
        "ask": "Is 55% accuracy a good result for this data?",
        "answer": "No. The baseline always says real, and about 55% of the articles are real. A useful model must be much better.",
        "file": "src/compare_models.py",
        "code": "# Always answers with the bigger class",
        "lines": 2
    },
    {
        "topic": "Test result",
        "question": "What do the four numbers in your confusion matrix tell you?",
        "ask": "How many real articles did you call fake?",
        "answer": "{fp}. The others are: {tn} real and {tp} fake articles correct, and {fn} fake articles missed.",
        "file": "src/evaluate.py",
        "code": "matrix = confusion_matrix(actual, predicted)",
        "lines": 1
    },
    {
        "topic": "Test result",
        "question": "Precision or recall: which one tells you about missed fake news?",
        "ask": "A fake article was not found. Which score goes down?",
        "answer": "Recall. It asks how many of all fake articles we found. Precision asks how many of our fake answers were correct.",
        "file": "src/evaluate.py",
        "code": "\"precision\": precision_score(",
        "lines": 2
    },
    {
        "topic": "Test result",
        "question": "CV score and test score are close. What does this tell you?",
        "ask": "How do you know that the model did not only memorise?",
        "answer": "CV F1 is {cv} and test F1 is {test_f1}. If it had only memorised, the test score would be much lower.",
        "file": "src/evaluate.py",
        "code": "\"f1_macro\": f1_score(",
        "lines": 1
    },
    {
        "topic": "Test result",
        "question": "Is your model ready for every news article?",
        "ask": "I bring an article about cricket. Do you trust the answer?",
        "answer": "No. The training articles are mostly US politics. We tried a cricket report, and the model called it fake. It knows writing style, not facts.",
        "file": "src/predict.py",
        "code": "def predict_news",
        "lines": 4
    },
    {
        "topic": "Saved model and new article",
        "question": "What is inside the .joblib file?",
        "ask": "Can I use your model without training it again?",
        "answer": "Yes. The file has the whole Pipeline: TF-IDF with its words, and the model with its weights.",
        "file": "src/predict.py",
        "code": "def load_model():",
        "lines": 7
    },
    {
        "topic": "Saved model and new article",
        "question": "Why is a new article cleaned with the same function?",
        "ask": "What if training text and new text are prepared differently?",
        "answer": "The model must see new text in the same form as in training. Otherwise the numbers do not fit what it learned.",
        "file": "src/predict.py",
        "code": "new_row = pd.DataFrame([{",
        "lines": 4
    },
    {
        "topic": "Saved model and new article",
        "question": "What is the shape of the input for one prediction?",
        "ask": "Why do you make a table for only one article?",
        "answer": "One row and 2 columns: title and text. The ColumnTransformer finds its columns by name, so it needs a table.",
        "file": "src/predict.py",
        "code": "new_row = pd.DataFrame([{",
        "lines": 4
    },
    {
        "topic": "Saved model and new article",
        "question": "What does [0] mean after predict_proba?",
        "ask": "Why is there a zero at the end of this line?",
        "answer": "`predict_proba` gives one row for each article. We have one article, so we take the first row, number 0.",
        "file": "src/predict.py",
        "code": "p_real, p_fake = model.predict_proba(new_row)[0]",
        "lines": 1
    }
]


def show_class_questions():

    values = get_values()
    topics = list(dict.fromkeys(item["topic"] for item in CLASS_QUESTIONS))

    left, right = st.columns([2, 1], vertical_alignment="bottom")
    topic = left.selectbox("Topic", topics, key="class_topic")
    practice = right.toggle("Hide the answers", key="class_practice")

    st.write("Sir may ask these in an indirect way. The second question shows how.")

    for item in CLASS_QUESTIONS:

        if item["topic"] != topic:
            continue

        with st.expander(item["question"].format(**values)):

            st.markdown(f"**He can also ask:** {item['ask'].format(**values)}")

            line, code = get_code(item["file"], item["code"], item["lines"])
            place = item["file"]

            if not place.endswith(".ipynb"):
                place += f", line {line}"

            st.caption(place)
            st.code(code, language="python", wrap_lines=True)

            if practice:
                st.write("Answer aloud, then show the answers.")
            else:
                st.markdown(item["answer"].format(**values))
