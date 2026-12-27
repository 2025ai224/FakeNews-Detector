import base64
import json
import random

import pandas as pd
import streamlit as st

from src.predict import explain_prediction, load_model, predict_news
from src.viva_page import show_viva_page

st.set_page_config(
    page_title="ByteBuddies | Fake News Detector",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TEAM_NAME = "ByteBuddies"
PROJECT_NAME = "AI-Based Fake News and Misinformation Detector"
MEMBERS = [
    ("Abdullah Abuzar", "2025-AI-224"),
    ("Muhammad Abdullah", "2025-AI-210"),
    ("Muhammed Hamza", "2025-AI-231"),
    ("Talha Irshad", "2025-AI-229"),
]
PAGES = ["Home", "News Detection", "Model Performance", "Viva", "About"]

# Limits for showing a result (adjust after testing)
MIN_WORDS = 50
UNSURE_BELOW = 0.60


# Decide what to show from the two probabilities (values between 0 and 1)
def get_verdict(p_real, p_fake):
    if max(p_real, p_fake) < UNSURE_BELOW:
        return "unsure", "UNCERTAIN"
    if p_real > p_fake:
        return "real", "REAL"
    return "fake", "FAKE"


# Load the custom CSS file and put the two fonts inside it
def load_css():
    with open("assets/style.css", encoding="utf-8") as f:
        css = f.read()

    for font in ["headline", "typewriter"]:
        with open(f"assets/fonts/{font}.woff2", "rb") as f:
            css = css.replace(f"__{font.upper()}__", base64.b64encode(f.read()).decode())

    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


load_css()


# Load the saved pipeline once (cached so it is not reloaded on every click)
@st.cache_resource
def get_model():
    return load_model()


model = get_model()


# Read the results saved by train.py and evaluate.py
def read_json(file_name):
    with open(f"artifacts/{file_name}", "r") as file:
        return json.load(file)


best_params = read_json("best_params.json")
test_results = read_json("test_results.json")
search_results = pd.read_csv("artifacts/search_results.csv")
comparison = pd.read_csv("artifacts/model_comparison.csv")

test_records = sum(sum(row) for row in test_results["confusion_matrix"])
total_records = best_params["training_records"] + test_records
folds = best_params["folds"]
best_c = best_params["best_params"]["model__C"]


# ---------- Welcome (splash) screen ----------
def splash_page():
    # Each letter of the team name appears one after another
    letters = ""
    for i, ch in enumerate(TEAM_NAME):
        css_class = "bud" if i >= 4 else ""
        delay = 0.5 + i * 0.09
        letters += f'<span class="{css_class}" style="animation-delay:{delay:.2f}s">{ch}</span>'

    chips = "".join(f'<span class="chip">{name}</span>' for name, _ in MEMBERS)

    st.markdown(
        f"""
        <div class="splash">
        <div class="kicker">Machine Learning Project</div>
        <div class="lens"><p><span>FA</span><span>E?</span></p><div class="handle"></div><div class="glass">K</div></div>
        <p class="welcome">Welcome to</p>
        <div class="team">{letters}</div>
        <div class="project">{PROJECT_NAME}</div>
        <div class="typing-wrap"><span class="typing">Checking every word of the story...</span></div>
        <div class="chips">{chips}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Viva mode: the student who is giving the viva chooses their name
    left, middle, right = st.columns([1, 1.4, 1])
    with middle:
        options = [f"{name}  ·  {roll}" for name, roll in MEMBERS]
        choice = st.selectbox(
            "Who is giving the viva today?",
            options,
            index=None,
            placeholder="Choose your name",
        )
        if st.button(
            "Enter Dashboard",
            key="enter",
            type="primary",
            use_container_width=True,
            disabled=choice is None,
        ):
            st.session_state["student"] = MEMBERS[options.index(choice)]
            st.session_state["entered"] = True
            st.rerun()


# ---------- Top bar: brand + navigation ----------
def top_bar():
    brand_col, menu_col = st.columns([1.1, 2])
    with brand_col:
        st.markdown(
            f'<div class="brand"><span class="dot"></span>{TEAM_NAME}'
            '<span class="sub">Fake News Detector</span></div>',
            unsafe_allow_html=True,
        )
    with menu_col:
        page = st.radio(
            "Menu", PAGES, horizontal=True, label_visibility="collapsed"
        )

    # Viva badge: shows who is giving the viva right now
    student_name, student_roll = st.session_state["student"]
    badge_col, switch_col = st.columns([3, 1])
    with badge_col:
        st.markdown(
            f'<div class="viva-badge"><span class="live"></span>'
            f'<span class="tag">Viva in progress</span>'
            f'<b>{student_name}</b><span class="roll">{student_roll}</span></div>',
            unsafe_allow_html=True,
        )
    with switch_col:
        if st.button("Switch student", key="switch", use_container_width=True):
            st.session_state["entered"] = False
            st.session_state.pop("student", None)
            st.rerun()

    st.markdown('<div class="nav-line"></div>', unsafe_allow_html=True)
    return page


# ---------- Page 1: Home ----------
def home_page():
    st.markdown(
        f"""
        <div class="hero">
        <div class="badge"><span>by {TEAM_NAME}</span><span>Machine Learning Project</span></div>
        <h1>Fake News Detector</h1>
        <div class="front">
        <div><h2>Every story gets a stamp</h2>
        <p>A machine learning project that classifies a news article
        as REAL or FAKE from its title and text.</p></div>
        <div class="stamps"><span class="stamp real">REAL</span><span class="stamp fake">FAKE</span></div>
        </div>
        </div>
        <div class="card-row">
        <div class="card"><div class="step">Dataset</div><div class="big">{total_records:,}</div><p>ISOT articles after cleaning</p></div>
        <div class="card"><div class="step">Test accuracy</div><div class="big">{test_results["accuracy"] * 100:.2f}%</div><p>On unseen test articles</p></div>
        <div class="card"><div class="step">Validation</div><div class="big">{folds}-fold</div><p>Cross-validated tuning</p></div>
        <div class="card"><div class="step">Model</div><div class="big">TF-IDF</div><p>+ Logistic Regression</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("How it works")
    st.markdown(
        """
        <div class="card-row notes">
        <div class="card"><div class="step">Step 1</div><h4>Enter the news</h4><p>Paste a news title and the article text.</p></div>
        <div class="card"><div class="step">Step 2</div><h4>Clean and convert</h4><p>Source tags are removed and the text becomes numbers with TF-IDF.</p></div>
        <div class="card"><div class="step">Step 3</div><h4>Predict</h4><p>Logistic Regression returns a probability for REAL and FAKE.</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------- Page 2: News Detection and Prediction Results ----------
def show_result(title, text):
    # Clean the input and predict with the saved pipeline
    p_real, p_fake = predict_news(model, title, text)
    css_class, label = get_verdict(p_real, p_fake)
    confidence = max(p_real, p_fake)

    # The needle goes from -80 degrees (surely REAL) to 80 degrees (surely FAKE)
    angle = -80 + p_fake * 160

    st.markdown(
        f"""
        <div class="result">
        <div><div class="label"><span class="stamp {css_class}">{label}</span></div>
        <div class="sub">Model confidence: {confidence * 100:.2f}%</div></div>
        <div class="gauge"><div class="face"><div class="arc"></div><div class="needle" style="--angle:{angle:.0f}deg"></div></div>
        <div class="hub"></div><b class="r">REAL</b><b class="f">FAKE</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Show both probabilities
    col1, col2 = st.columns(2)
    col1.metric("Probability REAL", f"{p_real * 100:.2f}%")
    col2.metric("Probability FAKE", f"{p_fake * 100:.2f}%")

    if css_class == "unsure":
        st.info("The model cannot decide. Check this news with a trusted source.")
    elif confidence < 0.80:
        st.info("Low confidence. Treat this result with caution.")
    if css_class == "real":
        st.info("REAL means the writing style matches real news. The facts are not verified.")

    # The words that pushed the answer to each side
    effects = explain_prediction(model, title, text).rename("Effect")

    with st.expander("Why this answer?"):
        st.write("Effect of a word = its TF-IDF number x its weight in the model.")
        left, right = st.columns(2)

        with left:
            st.write("Toward REAL")
            st.table(effects[effects < 0].head(6).to_frame().style.format("{:.2f}"))

        with right:
            st.write("Toward FAKE")
            st.table(effects[effects > 0].tail(6)[::-1].to_frame().style.format("{:.2f}"))

        start = model.named_steps["model"].intercept_[0]
        total = effects.sum() + start
        st.write(
            f"All effects together: {effects.sum():.2f}. With the start value {start:.2f} "
            f"the score is {total:.2f}. Below 0 means REAL, above 0 means FAKE."
        )

    st.caption("This is a model estimate based on the ISOT dataset, not factual verification.")


def check_news_tab():
    st.write("Paste a news title and the full article text, then click Predict.")

    title = st.text_input("News title")
    text = st.text_area("News article text", height=200)

    if st.button("Predict", type="primary"):
        if title.strip() == "" or text.strip() == "":
            st.warning("Please enter both a title and the article text.")
            return

        if len(text.split()) < MIN_WORDS:
            st.warning(f"Please paste the full article (at least {MIN_WORDS} words).")
            return

        st.subheader("Prediction Result")
        show_result(title, text)


def game_tab():
    # Real test articles saved by evaluate.py. The model never trained on them
    samples_df = pd.read_csv("artifacts/test_samples.csv", keep_default_na=False)

    # Streamlit runs the file again after every click,
    # so the question and the score are kept in session_state
    state = st.session_state

    if "record" not in state:
        state.record = random.randrange(len(samples_df))
        state.guess = None
        state.you = 0
        state.model = 0
        state.played = 0

    row = samples_df.iloc[state.record]
    names = {0: "REAL", 1: "FAKE"}

    st.write("This article is from the test data, so the model did not see it in training. Real or fake?")

    with st.container(border=True, key="article"):
        st.markdown("**Title**")
        st.text(row["title"])
        st.markdown("**Text**")
        st.text(row["text"])

    if state.guess is None:
        left, right = st.columns(2)
        real_clicked = left.button("It is REAL", use_container_width=True)
        fake_clicked = right.button("It is FAKE", use_container_width=True)

        if real_clicked or fake_clicked:
            p_real, p_fake = predict_news(model, row["title"], row["text"])

            state.guess = 0 if real_clicked else 1
            state.played += 1
            state.you += int(state.guess == row["label"])
            state.model += int((p_fake > p_real) == row["label"])
            st.rerun()

    else:
        if state.guess == row["label"]:
            st.success(f"You are right. The label is {names[row['label']]}.")
        else:
            st.error(f"Not this time. The label is {names[row['label']]}.")

        st.subheader("Answer of the model")
        show_result(row["title"], row["text"])

        if st.button("Next article"):
            state.record = random.randrange(len(samples_df))
            state.guess = None
            st.rerun()

    st.write(f"Score: you {state.you}, model {state.model}, played {state.played}")


def detection_page():
    st.title("News Detection")

    check_tab, test_tab = st.tabs(["Check a news article", "Test on unseen articles"])

    with check_tab:
        check_news_tab()

    with test_tab:
        game_tab()


# ---------- Page 3: Model Performance ----------
def performance_page():
    st.title("Model Performance")
    st.write(f"Results on the held-out test set ({test_records:,} articles), used after tuning.")

    # All numbers come from artifacts/test_results.json
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{test_results['accuracy'] * 100:.2f}%")
    col2.metric("Precision", f"{test_results['precision'] * 100:.2f}%")
    col3.metric("Recall", f"{test_results['recall'] * 100:.2f}%")
    col4.metric("F1-macro", f"{test_results['f1_macro'] * 100:.2f}%")
    st.caption("Precision and recall are for the FAKE class. F1-macro is the average of both classes.")

    st.subheader("Confusion Matrix")
    cm = pd.DataFrame(
        test_results["confusion_matrix"],
        index=["Actual REAL", "Actual FAKE"],
        columns=["Predicted REAL", "Predicted FAKE"],
    )
    st.table(cm)

    st.subheader("Tuning")
    total_fits = len(search_results) * folds
    st.write(
        f"GridSearchCV tried {len(search_results)} values of C with {folds} folds: "
        f"{total_fits} fits. Best C = {best_c}, "
        f"best CV F1-macro = {best_params['best_score'] * 100:.2f}%."
    )
    st.table(search_results.style.format({"C": "{:g}", "CV F1": "{:.4f}"}))

    st.subheader("Model Comparison")
    st.write("Every model was checked with the same folds, on training data only.")
    st.table(comparison.style.format({"CV F1": "{:.4f}"}))


# ---------- Page 4: About ----------
def about_page():
    st.title("About the Project")

    st.subheader("Our Team")
    current_student = st.session_state["student"][0]
    member_cards = ""
    for name, roll in MEMBERS:
        initials = "".join(part[0] for part in name.split()[:2])
        active = " active" if name == current_student else ""
        tag = '<div class="viva-tag">Giving viva</div>' if name == current_student else ""
        member_cards += (
            f'<div class="member{active}"><div class="avatar">{initials}</div>'
            f'<div class="name">{name}</div><div class="roll">{roll}</div>{tag}</div>'
        )
    st.markdown(f'<div class="member-row">{member_cards}</div>', unsafe_allow_html=True)

    st.subheader("Dataset")
    st.write(f"ISOT Fake and Real News Dataset: {total_records:,} articles after cleaning.")
    st.subheader("Method")
    st.write("TF-IDF on title and text, ColumnTransformer, Pipeline, Logistic Regression, GridSearchCV.")
    st.subheader("Data leakage fixed")
    st.write(
        "The first model relied on source tags such as 'Reuters' and 'Featured image'. "
        "These were removed. Repeated articles were also removed, so the same article "
        "cannot be in both the training and the test data. Then the model was retrained."
    )
    st.subheader("Limitations")
    st.write("The model still learns some writing style from ISOT, so it is not a fact-checker.")
    st.write("A false story in a formal style can be called REAL.")
    st.write("The articles are in English and mostly about US politics up to 2017, so other news is less reliable.")
    st.write("Short inputs are less reliable, so the app asks for at least 50 words.")
    st.subheader("Tools")
    st.write("Python, pandas, scikit-learn, joblib, Streamlit.")


# ---------- Main: splash first, then the dashboard ----------
if not st.session_state.get("entered", False) or "student" not in st.session_state:
    splash_page()
    st.stop()

page = top_bar()

if page == "Home":
    home_page()
elif page == "News Detection":
    detection_page()
elif page == "Model Performance":
    performance_page()
elif page == "Viva":
    show_viva_page()
else:
    about_page()

st.markdown(
    f'<div class="footer">{TEAM_NAME} · {PROJECT_NAME}</div>',
    unsafe_allow_html=True,
)
