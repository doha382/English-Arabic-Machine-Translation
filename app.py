
import html
import streamlit as st
import torch
from transformers import MarianTokenizer, MarianMTModel

# ---------- Model ----------
MODEL_ID = "DohaCk/english-arabic-marianmt"

@st.cache_resource
def load_model():
    tokenizer = MarianTokenizer.from_pretrained(MODEL_ID)
    model = MarianMTModel.from_pretrained(MODEL_ID)
    model.to("cpu")
    model.eval()
    return tokenizer, model

# ---------- Page config ----------
st.set_page_config(
    page_title="English → Arabic Translator",
    page_icon="🌍",
    layout="centered",
)

# ---------- Custom CSS ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Noto+Naskh+Arabic:wght@400;600&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .block-container { padding-top: 2rem; max-width: 820px; }

    .hero {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
        border-radius: 20px;
        padding: 2rem 2rem 1.6rem 2rem;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(79, 70, 229, 0.25);
    }
    .hero h1 { margin: 0; font-size: 2rem; font-weight: 800; color: white; }
    .hero p { margin: .4rem 0 0 0; opacity: .9; font-size: 1rem; }

    .result-card {
        background: linear-gradient(180deg, rgba(124,58,237,.08), rgba(79,70,229,.04));
        border: 1px solid rgba(124, 58, 237, .35);
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin-top: .5rem;
    }
    .result-label {
        font-size: .75rem; letter-spacing: .08em; text-transform: uppercase;
        color: #7c3aed; font-weight: 600; margin-bottom: .6rem;
    }
    .arabic {
        direction: rtl; text-align: right;
        font-family: 'Noto Naskh Arabic', serif;
        font-size: 1.7rem; line-height: 2.2rem;
    }

    div.stButton > button {
        border-radius: 12px; font-weight: 600; padding: .6rem 1.2rem;
        border: none; transition: transform .1s ease, box-shadow .2s ease;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        color: white; width: 100%;
        box-shadow: 0 4px 14px rgba(79, 70, 229, .35);
    }
    div.stButton > button:hover { transform: translateY(-1px); }
    .stTextArea textarea { border-radius: 14px; font-size: 1.05rem; }
    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Session state ----------
if "history" not in st.session_state:
    st.session_state.history = []
if "text_input" not in st.session_state:
    st.session_state.text_input = ""

MAX_CHARS = 1000

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    st.caption("English → Arabic | MarianMT")
    st.divider()

    if st.button("🗑️ Clear history", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# ---------- Hero ----------
st.markdown(
    """
    <div class="hero">
        <h1>🌍 English → Arabic Translator</h1>
        <p>Type or paste English text and get a clean Arabic translation instantly.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Quick examples ----------
st.caption("Try an example:")
examples = {
    "👋 Greeting": "Hello! How are you today?",
    "🍽️ Restaurant": "Could I see the menu, please?",
    "✈️ Travel": "Where is the nearest train station?",
}

cols = st.columns(len(examples))
for col, (label, sample) in zip(cols, examples.items()):
    if col.button(label, use_container_width=True):
        st.session_state.text_input = sample

# ---------- Input ----------
text = st.text_area(
    "English text",
    key="text_input",
    placeholder="Type your English text here...",
    height=150,
    max_chars=MAX_CHARS,
    label_visibility="collapsed",
)

st.caption(f"{len(text)} / {MAX_CHARS} characters")

translate_clicked = st.button("✨ Translate", type="primary")

# ---------- Translate ----------
if translate_clicked:
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        try:
            with st.spinner("Loading model and translating..."):
                tokenizer, model = load_model()

                inputs = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=128,
                )

                with torch.inference_mode():
                    translated_tokens = model.generate(
                        **inputs,
                        max_new_tokens=128,
                        num_beams=4,
                    )

                translation = tokenizer.decode(
                    translated_tokens[0],
                    skip_special_tokens=True,
                )

            st.session_state.history.insert(
                0,
                {"source": text, "translation": translation},
            )

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Arabic Translation</div>
                    <div class="arabic">{html.escape(translation)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("📋 Copy text"):
                st.code(translation, language=None)

        except Exception as e:
            st.error(f"Translation error: {e}")

# ---------- History ----------
if st.session_state.history:
    st.divider()
    st.subheader("🕘 Recent translations")

    for item in st.session_state.history[:5]:
        with st.container(border=True):
            st.caption("English")
            st.write(item["source"])

            st.markdown(
                f'<div class="arabic" style="font-size:1.3rem;">{html.escape(item["translation"])}</div>',
                unsafe_allow_html=True,
            )
