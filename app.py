import joblib
import pandas as pd
import streamlit as st

from src.text_cleaning import clean_text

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
PAGES = ["Home", "News Detection", "Model Performance", "About"]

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


# Load the custom CSS file
def load_css():
    with open("assets/style.css", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css()


# Load the saved pipeline once (cached so it is not reloaded on every click)
@st.cache_resource
def load_model():
    return joblib.load("models/fake_news_pipeline_clean.joblib")


model = load_model()


# ---------- Welcome (splash) screen ----------
def splash_page():
    # Each letter of the team name appears one after another
    letters = ""
    for i, ch in enumerate(TEAM_NAME):
        css_class = "bud" if i >= 4 else ""
        delay = 0.5 + i * 0.09
        letters += f'<span class="{css_class}" style="animation-delay:{delay:.2f}s">{ch}</span>'

    chips = "".join(f'<span class="chip">{name}</span>' for name, _ in MEMBERS)

    # Small glowing dots that float upwards (position, size, speed, delay)
    dots = ""
    for x, size, speed, delay in [
        (6, 6, 9, 0), (14, 4, 12, 2), (23, 8, 10, 5), (31, 5, 13, 1),
        (42, 7, 11, 3), (52, 4, 9, 6), (61, 6, 14, 2), (70, 8, 10, 4),
        (79, 5, 12, 0), (88, 7, 9, 3), (95, 4, 13, 5), (48, 5, 15, 7),
    ]:
        dots += f'<i style="--x:{x}%;--s:{size}px;--d:{speed}s;--dl:{delay}s"></i>'

    st.markdown(
        f"""
        <div class="splash">
        <div class="particles">{dots}</div>
        <div class="emblem"><div class="ring r1"></div><div class="ring r2"></div><div class="core">BB</div></div>
        <div class="kicker">Machine Learning Project</div>
        <p class="welcome">Welcome to</p>
        <div class="team">{letters}</div>
        <div class="project">{PROJECT_NAME}</div>
        <div class="typing-wrap"><span class="typing">&gt; initialising detection engine...</span></div>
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
            "Enter Dashboard  →",
            key="enter",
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
            '<span class="sub">· Fake News Detector</span></div>',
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
            f'<span class="tag">VIVA IN PROGRESS</span>'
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
        <div class="badge">by {TEAM_NAME}</div>
        <h1>Fake News Detector</h1>
        <p>A machine learning project that classifies a news article
        as REAL or FAKE from its title and text.</p>
        </div>
        <div class="card-row">
        <div class="card"><div class="step">DATASET</div><div class="big">43,974</div><p>ISOT articles after cleaning</p></div>
        <div class="card"><div class="step">TEST ACCURACY</div><div class="big">99.30%</div><p>On unseen test articles</p></div>
        <div class="card"><div class="step">VALIDATION</div><div class="big">5-fold</div><p>Cross-validated tuning</p></div>
        <div class="card"><div class="step">MODEL</div><div class="big">TF-IDF</div><p>+ Logistic Regression</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("How it works")
    st.markdown(
        """
        <div class="card-row">
        <div class="card"><div class="step">STEP 1</div><h4>Enter the news</h4><p>Paste a news title and the article text.</p></div>
        <div class="card"><div class="step">STEP 2</div><h4>Clean and convert</h4><p>Source tags are removed and the text becomes numbers with TF-IDF.</p></div>
        <div class="card"><div class="step">STEP 3</div><h4>Predict</h4><p>Logistic Regression returns a probability for REAL and FAKE.</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------- Page 2: News Detection and Prediction Results ----------
def detection_page():
    st.title("News Detection")
    st.write("Paste a news title and the full article text, then click Predict.")

    title = st.text_input("News title")
    text = st.text_area("News article text", height=200)

    if st.button("Predict"):
        if title.strip() == "" or text.strip() == "":
            st.warning("Please enter both a title and the article text.")
            return

        if len(text.split()) < MIN_WORDS:
            st.warning(f"Please paste the full article (at least {MIN_WORDS} words).")
            return

        # Clean the input the same way as the training data
        new_news = pd.DataFrame([{
            "title": clean_text(title),
            "text": clean_text(text),
        }])

        # Class 0 = REAL, class 1 = FAKE
        p_real, p_fake = model.predict_proba(new_news)[0]
        css_class, label = get_verdict(p_real, p_fake)
        confidence = max(p_real, p_fake)

        st.subheader("Prediction Result")
        st.markdown(
            f"""
            <div class="result {css_class}">
            <div class="label">{label}</div>
            <div class="sub">Model confidence: {confidence * 100:.2f}%</div>
            <div class="meter"><div class="meter-fill" style="width:{confidence * 100:.1f}%"></div></div>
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
        st.caption("This is a model estimate based on the ISOT dataset, not factual verification.")


# ---------- Page 3: Model Performance ----------
def performance_page():
    st.title("Model Performance")
    st.write("Results on the held-out test set (8,795 articles), used once after tuning.")

    # Confusion matrix from the train.py test run
    # rows = true class, columns = predicted class
    real_as_real, real_as_fake = 4207, 35
    fake_as_real, fake_as_fake = 27, 4526

    total = real_as_real + real_as_fake + fake_as_real + fake_as_fake
    accuracy = (real_as_real + fake_as_fake) / total

    # Metrics for the FAKE class (treated as the positive class)
    precision = fake_as_fake / (fake_as_fake + real_as_fake)
    recall = fake_as_fake / (fake_as_fake + fake_as_real)
    f1 = 2 * precision * recall / (precision + recall)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    col2.metric("Precision", f"{precision * 100:.2f}%")
    col3.metric("Recall", f"{recall * 100:.2f}%")
    col4.metric("F1-score", f"{f1 * 100:.2f}%")
    st.caption("Precision, recall and F1 are for the FAKE class.")

    st.subheader("Confusion Matrix")
    cm = pd.DataFrame(
        [[real_as_real, real_as_fake], [fake_as_real, fake_as_fake]],
        index=["Actual REAL", "Actual FAKE"],
        columns=["Predicted REAL", "Predicted FAKE"],
    )
    st.table(cm)

    st.subheader("Tuning")
    st.write("GridSearchCV, classifier__C in [0.1, 1, 10], 5-fold CV, scoring f1_macro.")
    st.write("Best parameter: C = 10. Best CV F1-macro: 99.05%.")


# ---------- Page 4: About ----------
def about_page():
    st.title("About the Project")

    st.subheader("Our Team")
    current_student = st.session_state["student"][0]
    member_cards = ""
    for name, roll in MEMBERS:
        initials = "".join(part[0] for part in name.split()[:2])
        active = " active" if name == current_student else ""
        tag = '<div class="viva-tag">GIVING VIVA</div>' if name == current_student else ""
        member_cards += (
            f'<div class="member{active}"><div class="avatar">{initials}</div>'
            f'<div class="name">{name}</div><div class="roll">{roll}</div>{tag}</div>'
        )
    st.markdown(f'<div class="member-row">{member_cards}</div>', unsafe_allow_html=True)

    st.subheader("Dataset")
    st.write("ISOT Fake and Real News Dataset: 43,974 articles after cleaning.")
    st.subheader("Method")
    st.write("TF-IDF on title and text, ColumnTransformer, Pipeline, Logistic Regression, GridSearchCV.")
    st.subheader("Data leakage fixed")
    st.write(
        "The first model relied on source tags such as 'Reuters' and 'Featured image'. "
        "These were removed and the model was retrained."
    )
    st.subheader("Limitations")
    st.write("The model still learns some writing style from ISOT, so it is not a fact-checker.")
    st.write("Short inputs give low-confidence predictions.")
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
else:
    about_page()

st.markdown(
    f'<div class="footer">{TEAM_NAME} · {PROJECT_NAME}</div>',
    unsafe_allow_html=True,
)