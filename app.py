import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import json
import os

# ===== PATH TO SAVED MODEL =====
MODEL_PATH = "D:/NLP/models/transformer/best"
# ===== LOAD MODEL =====
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model folder not found at {MODEL_PATH}")
        return None, None, None

    # Load tokenizer and model from local folder
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH, local_files_only=True)
    with open(os.path.join(MODEL_PATH, "label_names.json"), "r") as f:
        label_names = json.load(f)
    return tokenizer, model, label_names

tokenizer, model, label_names = load_model()
if model:
    model.eval()

# ===== PREDICTION FUNCTION =====
def predict(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        pred_idx = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][pred_idx].item()
    return label_names[pred_idx], confidence

# ===== STREAMLIT UI =====
st.title("📰 BBC News Category Classifier")
st.write("Enter a news article snippet and I'll predict its category!")

user_text = st.text_area("Enter text here:")

if st.button("Predict"):
    if not model:
        st.error("Model not loaded correctly.")
    elif user_text.strip():
        category, conf = predict(user_text)
        st.success(f"**Category:** {category}")
        st.info(f"**Confidence:** {conf:.2%}")
    else:
        st.warning("Please enter some text first.")


