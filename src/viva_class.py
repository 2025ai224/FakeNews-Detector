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
        folds = json.load(file)["folds"]

    values = len(pd.read_csv(OUTPUT_FOLDER / "search_results.csv"))

    return {
        "title_words": f"{title_words:,}",
        "text_words": f"{text_words:,}",
        "inputs": f"{title_words + text_words:,}",
        "steps": int(model.named_steps["model"].n_iter_[0]),
        "folds": folds,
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
