import os
from pathlib import Path
import html

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# -------------------------------------------------------------------
# Emotion AI — robust Streamlit interface
# Loads the user's saved model, fitted vectorizer, and label mapping.
# -------------------------------------------------------------------

st.set_page_config(
    page_title="Emotion AI | Text Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Theme --------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root { color-scheme: dark; }
    .stApp {
        background:
          radial-gradient(ellipse at 12% 8%, rgba(83, 76, 190, .28), transparent 34%),
          radial-gradient(ellipse at 88% 22%, rgba(14, 165, 233, .15), transparent 30%),
          linear-gradient(135deg, #070b18 0%, #0b1022 48%, #080d19 100%);
        color: #eef2ff;
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stHeader"] { background: rgba(5, 8, 20, .68); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101832 0%, #0a1020 100%);
        border-right: 1px solid rgba(148,163,184,.14);
    }
    .block-container { max-width: 1240px; padding-top: 2.2rem; padding-bottom: 3rem; }
    h1,h2,h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -.03em; }
    .hero {
        position: relative; overflow: hidden;
        padding: 2.0rem 2.1rem; border-radius: 26px;
        border: 1px solid rgba(165,180,252,.22);
        background: linear-gradient(115deg, rgba(37,48,105,.72), rgba(15,23,48,.88) 58%, rgba(13,34,55,.74));
        box-shadow: 0 24px 80px rgba(0,0,0,.26);
        margin-bottom: 1.35rem;
    }
    .hero:after {
        content: ""; position: absolute; width: 290px; height: 290px;
        right: -75px; top: -135px; border-radius: 50%;
        background: radial-gradient(circle, rgba(129,140,248,.30), rgba(56,189,248,.04) 65%, transparent 70%);
        pointer-events: none;
    }
    .eyebrow { color:#a5b4fc; font-size:.76rem; font-weight:700; letter-spacing:.19em; text-transform:uppercase; }
    .hero-title { font-size: clamp(2.0rem, 4vw, 3.2rem); line-height:1.05; font-weight:700; color:#f8fafc; margin:.5rem 0; }
    .hero-sub { color:#b8c4e8; font-size:1.02rem; max-width:650px; line-height:1.65; }
    .pill {
        display:inline-flex; align-items:center; gap:.45rem; padding:.42rem .72rem;
        border:1px solid rgba(165,180,252,.25); border-radius:999px;
        background:rgba(99,102,241,.12); color:#c7d2fe; font-size:.78rem;
    }
    .glass {
        background: linear-gradient(145deg, rgba(24,34,65,.82), rgba(13,20,39,.88));
        border:1px solid rgba(148,163,184,.17); border-radius:20px;
        padding:1.15rem 1.25rem; box-shadow:0 16px 45px rgba(0,0,0,.16);
    }
    .section-kicker { color:#8ea3d8; font-size:.72rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; }
    .muted { color:#9aa9ca; }
    .emotion-orb {
        width:116px;height:116px;border-radius:50%;margin:.3rem auto 1rem;
        display:flex;align-items:center;justify-content:center;font-size:3.3rem;
        background:radial-gradient(circle at 35% 28%, rgba(255,255,255,.24), rgba(129,140,248,.20) 38%, rgba(30,41,85,.55) 72%);
        border:1px solid rgba(199,210,254,.28);
        box-shadow:0 0 48px rgba(129,140,248,.19), inset 0 0 28px rgba(255,255,255,.06);
    }
    .stTextArea textarea {
        background:rgba(7,13,29,.76) !important; color:#f8fafc !important;
        border:1px solid rgba(129,140,248,.28) !important; border-radius:16px !important;
        font-size:1rem !important; line-height:1.6 !important;
    }
    .stButton > button {
        border:0; border-radius:13px; min-height:3rem; font-weight:700;
        color:#fff; background:linear-gradient(100deg,#6366f1,#0ea5e9);
        box-shadow:0 10px 28px rgba(59,130,246,.22);
    }
    .stButton > button:hover { filter:brightness(1.12); border:0; color:white; }
    div[data-testid="stMetric"] {
        background:rgba(20,30,57,.72); border:1px solid rgba(148,163,184,.15);
        border-radius:16px; padding:14px 16px;
    }
    [data-testid="stDataFrame"] { border:1px solid rgba(148,163,184,.16); border-radius:14px; overflow:hidden; }
    hr { border-color:rgba(148,163,184,.14); }
    .footer { text-align:center; color:#7182a8; font-size:.78rem; padding:1.3rem 0 .4rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------- Artifact loading --------------------------
BASE_DIR = Path(__file__).resolve().parent
SEARCH_DIRS = [BASE_DIR / "model_files", BASE_DIR, Path.cwd() / "model_files", Path.cwd()]

FILE_CANDIDATES = {
    "model": ["emotion_model.pkl", "model.pkl", "LogModel.pkl", "XGBModel.pkl", "NBModel.pkl"],
    "vectorizer": ["vectorizer.pkl", "tfidf_vectorizer.pkl", "count_vectorizer.pkl"],
    "labels": ["emotion_labels.pkl", "labels.pkl", "emotion_mapping.pkl"],
}

def find_artifact(kind):
    for folder in SEARCH_DIRS:
        for filename in FILE_CANDIDATES[kind]:
            path = folder / filename
            if path.is_file():
                return path
    return None

@st.cache_resource(show_spinner="Loading your trained NLP model...")
def load_artifacts(model_path, vectorizer_path, labels_path):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    labels = joblib.load(labels_path)
    return model, vectorizer, labels

def to_emotion_label(prediction, labels):
    """Accepts either {class_id: name} or {name: class_id} mappings."""
    if isinstance(labels, dict):
        if prediction in labels:
            return str(labels[prediction])
        reverse = {value: key for key, value in labels.items()}
        if prediction in reverse:
            return str(reverse[prediction])
    if isinstance(labels, (list, tuple, np.ndarray)):
        try:
            return str(labels[int(prediction)])
        except (ValueError, TypeError, IndexError):
            pass
    return str(prediction)

def emotion_visual(label):
    key = label.lower()
    choices = [
        ("joy", "😊", "#fbbf24"),
        ("happy", "😊", "#fbbf24"),
        ("sad", "😢", "#60a5fa"),
        ("anger", "😠", "#fb7185"),
        ("angry", "😠", "#fb7185"),
        ("fear", "😨", "#c084fc"),
        ("love", "💗", "#f472b6"),
        ("surprise", "😲", "#2dd4bf"),
        ("disgust", "🤢", "#a3e635"),
        ("neutral", "😐", "#cbd5e1"),
    ]
    for token, emoji, color in choices:
        if token in key:
            return emoji, color
    return "🧠", "#a5b4fc"

def get_probability_table(model, features, labels):
    if not hasattr(model, "predict_proba"):
        return None
    probabilities = np.asarray(model.predict_proba(features))[0]
    classes = getattr(model, "classes_", range(len(probabilities)))
    rows = []
    for class_id, probability in zip(classes, probabilities):
        rows.append({
            "Emotion": to_emotion_label(class_id, labels).title(),
            "Probability": float(probability),
        })
    return pd.DataFrame(rows).sort_values("Probability", ascending=False)

# ----------------------------- Sidebar -------------------------------
with st.sidebar:
    st.markdown("## 🧠 Emotion AI")
    st.caption("TEXT INTELLIGENCE / NLP")
    st.markdown("---")
    st.markdown("### Workspace")
    st.markdown(
        '<div class="pill">● Local model inference</div>',
        unsafe_allow_html=True,
    )
    st.markdown("")
    st.markdown("**How it works**")
    st.markdown("1. Enter a text sample.\n2. The fitted vectorizer converts it into features.\n3. Your trained classifier predicts an emotion.")
    st.markdown("---")
    st.caption("Your text is processed locally by this app. It is not sent to an external API.")
    st.caption("Emotion predictions are estimates from text, not a diagnosis or proof of someone's actual feelings.")

# ------------------------------- Hero --------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">NLP · TEXT CLASSIFICATION · MACHINE LEARNING</div>
      <div class="hero-title">Understand the feeling<br>behind the words.</div>
      <div class="hero-sub">An elegant emotion-analysis workspace powered by your own trained machine-learning model.</div>
      <div style="display:flex;gap:.6rem;flex-wrap:wrap;margin-top:1.2rem">
        <span class="pill">✦ Emotion classification</span>
        <span class="pill">◈ TF-IDF features</span>
        <span class="pill">⌁ Local inference</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

model_path = find_artifact("model")
vectorizer_path = find_artifact("vectorizer")
labels_path = find_artifact("labels")

missing = [
    name for name, path in [
        ("trained model", model_path),
        ("fitted vectorizer", vectorizer_path),
        ("emotion label mapping", labels_path),
    ] if path is None
]

if missing:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown("### ⚙️ Connect your trained model")
    st.warning("Some required model files were not found: " + ", ".join(missing) + ".")
    st.markdown("Place the three `.pkl` files in a `model_files` folder beside `app.py`.")
    st.code(
        "Emotion_Detection/\n"
        "├── app.py\n"
        "└── model_files/\n"
        "    ├── emotion_model.pkl\n"
        "    ├── vectorizer.pkl\n"
        "    └── emotion_labels.pkl",
        language="text",
    )
    st.info("After saving the files from your notebook, restart the app or use the Rerun button.")
    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

try:
    model, vectorizer, label_mapping = load_artifacts(
        str(model_path), str(vectorizer_path), str(labels_path)
    )
except Exception as error:
    st.error("The files were found, but loading failed.")
    st.exception(error)
    st.stop()

# ---------------------------- Main input -----------------------------
col_input, col_info = st.columns([1.35, 0.85], gap="large")

with col_input:
    st.markdown('<div class="section-kicker">01 / INPUT</div>', unsafe_allow_html=True)
    st.subheader("What would you like to analyze?")
    text_input = st.text_area(
        "Text sample",
        placeholder="Type something here…\n\nExample: I worked hard on this project and I am so excited to finally share it.",
        height=190,
        label_visibility="collapsed",
        key="emotion_text",
    )
    analyze = st.button("✦  Analyze emotion", use_container_width=True)

with col_info:
    st.markdown('<div class="section-kicker">02 / MODEL STATUS</div>', unsafe_allow_html=True)
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown("### <span style='color:#a5b4fc'>●</span> Model connected", unsafe_allow_html=True)
    st.markdown(f"**Model file**  \n`{model_path.name}`")
    st.markdown(f"**Vectorizer**  \n`{vectorizer_path.name}`")
    st.markdown(f"**Label map**  \n`{labels_path.name}`")
    st.markdown('<hr>', unsafe_allow_html=True)
    st.markdown('<span class="muted">Prediction is generated locally using your saved model artifacts.</span>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

if analyze:
    if not text_input.strip():
        st.warning("Enter some text before running the prediction.")
    else:
        try:
            # Important: use the exact fitted vectorizer from training.
            # Do not refit it and do not independently alter the input unless
            # the notebook used the same preprocessing at training time.
            features = vectorizer.transform([text_input.strip()])
            prediction = model.predict(features)[0]
            predicted_label = to_emotion_label(prediction, label_mapping)
            emoji, accent = emotion_visual(predicted_label)

            st.markdown("---")
            st.markdown('<div class="section-kicker">03 / RESULT</div>', unsafe_allow_html=True)
            result_col, score_col = st.columns([0.85, 1.15], gap="large")

            with result_col:
                st.markdown(
                    f"""
                    <div class="glass" style="text-align:center;min-height:290px;display:flex;flex-direction:column;justify-content:center">
                      <div class="section-kicker">PREDICTED EMOTION</div>
                      <div class="emotion-orb">{emoji}</div>
                      <div style="font-family:'Space Grotesk';font-size:2rem;font-weight:700;color:{accent}">{html.escape(predicted_label.title())}</div>
                      <div class="muted" style="margin-top:.5rem">Your model's top prediction</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with score_col:
                st.markdown('<div class="glass" style="min-height:290px">', unsafe_allow_html=True)
                st.markdown("### Emotion probability profile")
                probability_df = get_probability_table(model, features, label_mapping)
                if probability_df is not None:
                    st.bar_chart(
                        probability_df.set_index("Emotion")["Probability"],
                        height=205,
                    )
                    display_df = probability_df.copy()
                    display_df["Probability"] = display_df["Probability"].map(lambda value: f"{value:.1%}")
                    st.dataframe(display_df, use_container_width=True, hide_index=True)
                else:
                    st.info("This classifier does not expose probability scores. The predicted class is shown on the left.")
                st.markdown('</div>', unsafe_allow_html=True)

            st.caption("Model probabilities are confidence estimates, not certainty about a person's internal emotional state.")
        except Exception as error:
            st.error("Prediction could not be completed. Check that this model and vectorizer were saved from the same training run.")
            st.exception(error)

st.markdown(
    '<div class="footer">EMOTION AI · BUILT WITH STREAMLIT · POWERED BY YOUR TRAINED NLP MODEL</div>',
    unsafe_allow_html=True,
)
