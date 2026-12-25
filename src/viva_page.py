import json
import re
from pathlib import Path
from textwrap import dedent

import joblib
import pandas as pd
import streamlit as st

from src.predict import load_model, predict_news
from src.transform import clean_text
from src.viva_choices import show_choices
from src.viva_class import show_class_questions


PROJECT_FOLDER = Path(__file__).resolve().parent.parent
OUTPUT_FOLDER = PROJECT_FOLDER / "artifacts"
MODEL_PATH = PROJECT_FOLDER / "models" / "fake_news_pipeline.joblib"


def find(file_name, pattern):
    """Read one value from a project file."""

    content = (PROJECT_FOLDER / file_name).read_text(encoding="utf-8")

    return re.search(pattern, content).group(1)


def read_json(file_name):

    with open(OUTPUT_FOLDER / file_name, "r") as file:
        return json.load(file)


def show_code(file_name, first_line, last_line):
    """Show a part of a real project file, from first_line to last_line."""

    lines = (PROJECT_FOLDER / file_name).read_text(encoding="utf-8").splitlines()

    start = next(i for i, line in enumerate(lines) if first_line in line)
    end = next(i for i in range(start, len(lines)) if last_line in lines[i])

    st.caption(f"{file_name}, line {start + 1} to {end + 1}")
    st.code(
        dedent("\n".join(lines[start:end + 1])),
        language="python", wrap_lines=True
    )


@st.cache_resource
def get_model():
    return load_model()


# ---------- 1. Problem and data split ----------

def show_split_tab():

    training = read_json("best_params.json")["training_records"]
    predictions = pd.read_csv(OUTPUT_FOLDER / "test_predictions.csv")

    # Class counts were printed by transform.py and written in README.md
    real = int(find("README.md", r"\(([\d,]+) real").replace(",", ""))
    fake = int(find("README.md", r"real, ([\d,]+) fake").replace(",", ""))
    test_fake = int(predictions["Actual"].sum())
    test_real = len(predictions) - test_fake

    st.subheader("The problem")
    st.write(
        "Input: title and text of a news article. Target: `label`, 0 = real and 1 = fake. "
        "The answer is a category, so this is classification."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("All articles", f"{real + fake:,}")
    col2.metric("Training", f"{training:,}")
    col3.metric("Test", f"{len(predictions):,}")

    st.subheader("Class balance")

    rows = []

    for name, real_count, fake_count in [
        ("All", real, fake),
        ("Training", real - test_real, fake - test_fake),
        ("Test", test_real, test_fake)
    ]:
        rows.append({
            "Part": name,
            "Real": f"{real_count:,}",
            "Fake": f"{fake_count:,}",
            "Share of fake": f"{fake_count / (real_count + fake_count):.2%}"
        })

    st.table(pd.DataFrame(rows).set_index("Part"))
    st.write("The share is the same in every part, because of `stratify=y`.")

    st.subheader("The split comes first")
    show_code("src/data_loader.py", "# Split first", "    )")

    st.subheader("Baseline")

    comparison = pd.read_csv(OUTPUT_FOLDER / "model_comparison.csv")
    baseline = comparison.set_index("Model").loc["Baseline", "CV F1"]

    st.write(
        f"The baseline always says real. It is right for {real / (real + fake):.1%} of the articles, "
        f"but its F1-macro is only {baseline:.2%}, because it never finds fake news."
    )


# ---------- 2. Preprocessing in the Pipeline ----------

def show_pipeline_tab():

    model = get_model()
    prep = model.named_steps["prep"]

    st.subheader("Steps of the saved Pipeline")

    rows = []

    for name in ["title", "text"]:
        vectorizer = prep.named_transformers_[name]
        rows.append({
            "Step": "prep",
            "Part": name,
            "Object": type(vectorizer).__name__,
            "Words learned": f"{len(vectorizer.vocabulary_):,}"
        })

    rows.append({
        "Step": "model",
        "Part": "both together",
        "Object": type(model.named_steps["model"]).__name__,
        "Words learned": f"{len(prep.get_feature_names_out()):,} weights"
    })

    st.table(pd.DataFrame(rows).set_index("Step"))
    show_code("src/model.py", "# Each text column", "    ])")

    st.subheader("Try TF-IDF")
    st.write("Type a sentence. The saved Pipeline turns it into numbers.")

    sentence = st.text_input("Sentence", "The president said the president will win")

    vectorizer = prep.named_transformers_["text"]
    row = vectorizer.transform([clean_text(sentence)]).toarray()[0]
    words = pd.DataFrame({
        "Word": vectorizer.get_feature_names_out(),
        "TF-IDF": row
    })
    words = words[words["TF-IDF"] > 0].sort_values("TF-IDF", ascending=False)

    st.table(words.set_index("Word").style.format("{:.3f}"))
    st.write(
        "A word gets a higher number when it is repeated in the sentence and rare in the training articles. "
        "A word that was not in the training data is ignored."
    )

    st.subheader("Why nothing leaks")
    st.write(
        "TF-IDF learns its words in `fit`. Inside the Pipeline, `fit` sees only training articles, "
        "and in cross-validation only the training folds. If TF-IDF was fitted on all articles first, "
        "it would know the words of the test articles."
    )

    st.subheader("Which words matter most")

    weights = pd.Series(
        model.named_steps["model"].coef_[0],
        index=prep.get_feature_names_out()
    ).sort_values()

    left, right = st.columns(2)

    with left:
        st.write("Toward REAL")
        st.table(weights.head(8).rename("Weight").to_frame().style.format("{:.1f}"))

    with right:
        st.write("Toward FAKE")
        st.table(weights.tail(8)[::-1].rename("Weight").to_frame().style.format("{:.1f}"))


# ---------- 3. Cross-validated search ----------

def show_search_tab():

    best = read_json("best_params.json")
    results = pd.read_csv(OUTPUT_FOLDER / "search_results.csv")
    comparison = pd.read_csv(OUTPUT_FOLDER / "model_comparison.csv")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Values of C", len(results))
    col2.metric("Folds", best["folds"])
    col3.metric("Total fits", len(results) * best["folds"])
    col4.metric("Best CV F1", f"{best['best_score']:.2%}")

    st.subheader("Score of every C")
    results["C"] = results["C"].map("{:g}".format)
    st.table(results.set_index("C").style.format("{:.4f}"))

    st.subheader("How the search is written")
    show_code("src/train.py", "PARAM_GRID =", "SCORING =")
    show_code("src/train.py", "search = GridSearchCV(", "search.fit(X_train, y_train)")

    st.subheader("Which model was best")
    st.table(comparison.set_index("Model").style.format("{:.4f}"))

    st.subheader("Proof on Databricks")
    info_file = OUTPUT_FOLDER / "mlflow_model.json"

    if info_file.exists():
        info = read_json("mlflow_model.json")
        experiment = find("src/tracking.py", r'"(FakeNews[^"]+)"')
        st.write("Every run is saved in MLflow. This is the `final-model` run:")
        st.code(
            f"Experiment: {experiment}\n"
            f"Run ID: {info['run_id']}\n"
            f"Model URI: {info['model_uri']}",
            language="text", wrap_lines=True
        )
    else:
        st.write("Run `python -m src.train` to save the runs in Databricks MLflow.")


# ---------- 4. Test evaluation ----------

def show_test_tab():

    results = read_json("test_results.json")
    best = read_json("best_params.json")
    predictions = pd.read_csv(OUTPUT_FOLDER / "test_predictions.csv")

    (tn, fp), (fn, tp) = results["confusion_matrix"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{results['accuracy']:.2%}")
    col2.metric("Precision", f"{results['precision']:.2%}")
    col3.metric("Recall", f"{results['recall']:.2%}")
    col4.metric("F1-macro", f"{results['f1_macro']:.2%}")

    st.subheader("Confusion matrix")
    st.table(pd.DataFrame(
        [[f"{tn:,} correct", f"{fp} real called fake"],
         [f"{fn} fake missed", f"{tp:,} correct"]],
        index=["Actual REAL", "Actual FAKE"],
        columns=["Predicted REAL", "Predicted FAKE"]
    ))

    st.subheader("The same scores by hand")
    st.table(pd.DataFrame([
        {"Metric": "Accuracy", "Meaning": "All correct answers",
         "By hand": f"({tn} + {tp}) / {tn + fp + fn + tp} = {(tn + tp) / (tn + fp + fn + tp):.4f}"},
        {"Metric": "Precision", "Meaning": "Called fake and really fake",
         "By hand": f"{tp} / ({tp} + {fp}) = {tp / (tp + fp):.4f}"},
        {"Metric": "Recall", "Meaning": "Fake news that we found",
         "By hand": f"{tp} / ({tp} + {fn}) = {tp / (tp + fn):.4f}"}
    ]).set_index("Metric"))

    st.subheader("Gap between CV and test")

    gap = results["f1_macro"] - best["best_score"]

    st.write(
        f"CV F1-macro is {best['best_score']:.4f} and test F1-macro is {results['f1_macro']:.4f}. "
        f"The gap is {gap:+.4f}. It is very small, so there is no sign of overfitting. "
        "The final model also learned from all training articles, but each CV model from only four of five folds."
    )

    st.subheader("Some wrong predictions")

    names = {0: "Real", 1: "Fake"}
    mistakes = predictions[predictions["Actual"] != predictions["Predicted"]].head(8)

    st.table(pd.DataFrame({
        "Title": mistakes["Title"],
        "Actual": mistakes["Actual"].map(names),
        "Predicted": mistakes["Predicted"].map(names)
    }).set_index("Title"))


# ---------- 5. Saved model ----------

def show_saved_tab():

    st.subheader("Reload the Pipeline and predict one new article")

    title = st.text_input("Title of the new article", key="viva_title")
    text = st.text_area("Text of the new article", key="viva_text")

    if st.button("Reload and predict"):

        if title.strip() == "" or text.strip() == "":
            st.warning("Please enter a title and a text.")
        else:
            # Load the file again on every click, to show that it works
            model = joblib.load(MODEL_PATH)
            p_real, p_fake = predict_news(model, title, text)

            st.write(f"Loaded `{MODEL_PATH.name}` ({MODEL_PATH.stat().st_size / 1_000_000:.1f} MB).")

            col1, col2 = st.columns(2)
            col1.metric("Real", f"{p_real:.2%}")
            col2.metric("Fake", f"{p_fake:.2%}")

    st.write("In the terminal the same work is done by `python -m src.predict`.")

    st.subheader("How it is saved and loaded")
    show_code("src/train.py", "# Save the best pipeline", "joblib.dump")
    show_code("src/predict.py", "def load_model", "    )")

    st.subheader("Seeds")
    st.write(
        "`random_state=42` fixes the split, so every laptop gets the same test articles and the same scores."
    )
    show_code("src/data_loader.py", "random_state=42", "random_state=42")

    st.subheader("requirements.txt")
    st.code(
        (PROJECT_FOLDER / "requirements.txt").read_text(encoding="utf-8"),
        language="text"
    )


# ---------- Questions ----------

def show_questions():

    best = read_json("best_params.json")
    results = pd.read_csv(OUTPUT_FOLDER / "search_results.csv")
    scores = read_json("test_results.json")
    comparison = pd.read_csv(OUTPUT_FOLDER / "model_comparison.csv").set_index("Model")["CV F1"]

    (tn, fp), (fn, tp) = scores["confusion_matrix"]
    best_c = best["best_params"]["model__C"]
    folds = best["folds"]

    raw = find("README.md", r"\| Raw \| ([\d,]+)")
    empty = find("README.md", r"\| Empty articles removed \| ([\d,]+)")
    repeated = find("README.md", r"\| Repeated articles removed \| ([\d,]+)")
    final = find("README.md", r"\| Final \| ([\d,]+)")
    seen = find("README.md", r"and ([\d,]+) of the")

    groups = {
        "Problem and data split": [
            ("What is your target, and is this classification or regression? How balanced are the classes?",
             "The target is `label`: 0 = real, 1 = fake. It is classification. "
             "About 55% are real and 45% are fake, so the classes are almost balanced."),
            ("How many rows came in and how many are left?",
             f"{raw} raw articles. We removed {empty} empty and {repeated} repeated articles. {final} are left."),
            ("Why is the test set split off first?",
             "So that nothing learns from it. TF-IDF, the search and the final training use only the training part."),
            ("What is your baseline score?",
             f"CV F1-macro {comparison['Baseline']:.2%}. The baseline always answers real."),
            ("Why did you remove repeated articles?",
             f"In our first version {seen} test articles were also in the training data. "
             "The model had already seen them, so that was leakage."),
        ],
        "Preprocessing in the Pipeline": [
            ("Why must preprocessing sit inside the Pipeline? What leaks if it does not?",
             "TF-IDF learns words and how common they are. Outside the Pipeline it could learn them from the test "
             "articles or from the checking fold. We have no scaler, but the rule is the same for a scaler."),
            ("What does the ColumnTransformer do?",
             "It sends the title to one TF-IDF and the text to another, and joins the results side by side."),
            ("What is TF-IDF?",
             "A number for each word: how often it is in this article, made smaller when many articles have it."),
        ],
        "Cross-validated search": [
            ("Why do you write model__C and not just C in the parameter grid?",
             "`model` is the name of the step and `C` is its parameter. The Pipeline needs both."),
            ("How many models did your search train in total?",
             f"{len(results)} values x {folds} folds = {len(results) * folds} fits. "
             "Then the best one is trained once more on all training data."),
            ("What is C?",
             "It controls how freely the model can use big weights. Small C keeps the weights small and simple. "
             "Large C lets the model fit the training data more closely."),
            ("What are the best parameters and the CV score?",
             f"C = {best_c}, with CV F1-macro {best['best_score']:.2%}."),
            ("The best C is the largest one in the grid. What does that mean?",
             "A larger C might be a little better. We checked C = 1000 separately: F1 was only 0.0002 higher, "
             "less than the normal difference between folds. So we kept 100."),
            ("Why did you choose this scoring metric over accuracy?",
             "F1-macro counts both mistakes and gives both classes the same weight. Accuracy is also acceptable, "
             "because the classes are almost balanced, so we report it too."),
            ("Why 5 folds?",
             "Five scores give a reliable average, and each model still learns from 80% of the training data. "
             "10 folds would double the work for a very similar answer. The lecture also uses 5."),
            ("How many trials did you run, and how did you decide the number?",
             f"{len(results)} values of C, because we tune only one hyperparameter. Each value is ten times the "
             f"one before, so {len(results)} trials cover a wide range. Project 3 used 20 trials, because it "
             "tuned two hyperparameters over ranges."),
            ("Which model did you choose, and why?",
             f"Tuned Logistic Regression with {comparison['Tuned Logistic Regression']:.2%}. Random Forest had "
             f"{comparison['Random Forest']:.2%} and the baseline {comparison['Baseline']:.2%}. "
             "It is also fast, and we can read the weight of every word."),
        ],
        "Test evaluation": [
            ("When did you first touch the test set, and how many times?",
             "In `evaluate.py`, after C was chosen. To be honest, our first versions were also tested, "
             "and then we fixed the data and tested again. The test set never chose C or the model."),
            ("Explain your confusion matrix.",
             f"{tn:,} real and {tp:,} fake articles are correct. {fp} real articles were called fake, "
             f"and {fn} fake articles were missed."),
            ("Your CV score and test score differ. What does the gap tell you?",
             f"CV is {best['best_score']:.4f} and test is {scores['f1_macro']:.4f}. The gap is very small, "
             "so the model works on new articles of this dataset as well as in training."),
            ("Why is the score so high? Can we trust it?",
             "Real articles come from one agency and fake ones from other websites, so the writing style is very "
             "different. The score is true for this dataset. On other news it can be much lower."),
            ("What are the limitations?",
             "The model learns style, not facts. A false story in a formal style can be called real. "
             "The articles are mostly about US politics and are in English."),
        ],
        "How a prediction is made": [
            ("Where does the data come from?",
             "From two files of the ISOT dataset: `True.csv` with real news and `Fake.csv` with fake news. "
             "`transform.py` adds the label, cleans the text and joins them in `news.csv`."),
            ("On what basis does the model say real or fake?",
             "On the words. In training every word got a weight. A minus weight pushes toward real, "
             "a plus weight pushes toward fake. It does not check facts."),
            ("What happens step by step when you click Predict?",
             "1. `clean_text` removes source tags. 2. TF-IDF turns the title and text into numbers. "
             "3. Each number is multiplied by the weight of its word and everything is added. "
             "4. The sum becomes a probability. 5. The bigger probability is the answer. "
             "Open `Why this answer?` on the News Detection page to see it."),
            ("Why does the app sometimes say UNCERTAIN, and why does it ask for 50 words?",
             "If both probabilities are below 60%, the model is only guessing. A short text has too few words "
             "to judge. We chose both limits ourselves for the dashboard. They do not change the model."),
            ("How do you test it on unseen news?",
             "Open News Detection, then `Test on unseen articles`. It shows random articles from the test data, "
             "which the model did not see in training."),
        ],
        "Saved model": [
            ("Load your saved Pipeline and predict one new row now.",
             "Open the tab `5. Saved model`, or run `python -m src.predict` in the terminal."),
            ("Why do you save the Pipeline and not only the model?",
             "The model needs numbers. TF-IDF in the same file turns new text into the same columns as in training."),
            ("What do random_state and requirements.txt do?",
             "`random_state` gives the same split every time. `requirements.txt` installs the same library versions."),
        ],
    }

    for group, questions in groups.items():
        st.subheader(group)
        for question, answer in questions:
            with st.expander(question):
                st.markdown(answer)


def show_viva_page():

    st.title("Viva")

    tabs = st.tabs([
        "1. Problem and split", "2. Pipeline", "3. Search",
        "4. Test", "5. Saved model", "Class questions", "What, why, why not", "Questions"
    ])
    pages = [
        show_split_tab, show_pipeline_tab, show_search_tab,
        show_test_tab, show_saved_tab, show_class_questions, show_choices, show_questions
    ]

    for tab, page in zip(tabs, pages):
        with tab:
            page()
