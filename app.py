import streamlit as st
import joblib
import torch
import time
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# --- 1. CONFIGURATION & PATHS ---
# This dynamic path works on both Windows (local) and Linux (Cloud)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "final_distilbert_model")
ENCODER_PATH = os.path.join(BASE_DIR, "genre_encoder.joblib")

st.set_page_config(page_title="Genre Predictor", page_icon="🎵")

# --- 2. CUSTOM STYLING ---
st.markdown("""
    <style>
    .stTextArea textarea {background-color: #f0f2f6; color: #31333F;}
    .stButton>button {background-color: #ff4b4b; color: white; border-radius: 10px; width: 100%; border: none;}
    .stButton>button:hover {background-color: #ff0000; color: white;}
    </style>
    """, unsafe_allow_html=True)

st.title("🎵 Multilingual Lyrics Genre Classifier")
st.write("Enter song lyrics below to predict the genre in real-time.")

# --- 3. RESOURCE LOADING ---
@st.cache_resource
def load_assets():
    progress_bar = st.progress(0, text="Initializing environment...")
    
    time.sleep(0.5)
    progress_bar.progress(25, text="Loading Label Encoder...")
    encoder = joblib.load(ENCODER_PATH)
    
    progress_bar.progress(50, text="Loading BERT Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    
    progress_bar.progress(75, text="Loading BERT Weights...")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    
    progress_bar.progress(100, text="System Ready!")
    time.sleep(0.5)
    progress_bar.empty()
    
    return encoder, tokenizer, model

# Load assets immediately
with st.spinner("Warming up the engines..."):
    try:
        encoder, tokenizer, model = load_assets()
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

# --- 4. PREDICTION LOGIC ---
def predict_genre(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    pred_idx = torch.argmax(probs, dim=-1).item()
    return encoder.inverse_transform([pred_idx])[0]

# --- 5. UI INTERACTION ---
user_input = st.text_area("Paste Lyrics Here:", height=200)

if st.button("Predict Genre"):
    if user_input.strip():
        with st.spinner("Analyzing lyrics..."):
            result = predict_genre(user_input)
            st.success(f"🎤 Predicted Genre: **{result}**")
    else:
        st.warning("Please enter some text first.")
