"""
Streamlit app for PlantVillage leaf-disease detection.

Upload a leaf image and the pretrained CNN (loaded from `model.pkl`) predicts
the plant/disease class along with confidence scores.

Run with:
    streamlit run app.py
"""

import os

import torch
import torch.nn.functional as F
from PIL import Image
import streamlit as st
from torchvision import transforms

from model_def import CLASS_NAMES, IMAGE_SIZE, load_model

MODEL_PATH = "model.pkl"

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿", layout="centered")


# ----------------------------------------------------------------------------- 
# Model loading (cached so it only happens once per session)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def get_model():
    model = load_model(MODEL_PATH)
    return model


# Preprocessing must match the training notebook exactly:
# resize to 128x128, scale to [0, 1] via ToTensor, then ImageNet normalization.
preprocess = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def predict(model, image: Image.Image):
    """Return a list of (class_name, probability) sorted by probability desc."""
    tensor = preprocess(image.convert("RGB")).unsqueeze(0)  # (1, 3, 128, 128)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)
    ranked = sorted(
        zip(CLASS_NAMES, probs.tolist()), key=lambda x: x[1], reverse=True
    )
    return ranked


def pretty(label: str) -> str:
    """Turn 'Tomato___Early_blight' into 'Tomato - Early blight'."""
    plant, _, disease = label.partition("___")
    return f"{plant.replace('_', ' ')} - {disease.replace('_', ' ').strip()}"


# ----------------------------------------------------------------------------- 
# UI
# -----------------------------------------------------------------------------
st.title("🌿 Plant Disease Detection")
st.write(
    "Upload a photo of a plant leaf and the model will predict the plant type "
    "and whether it is healthy or affected by a disease."
)

if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model file `{MODEL_PATH}` was not found. Place your trained model "
        f"pickle next to `app.py` and reload."
    )
    st.stop()

try:
    model = get_model()
except Exception as exc:  # noqa: BLE001
    st.error(f"Failed to load the model: {exc}")
    st.stop()

uploaded = st.file_uploader(
    "Choose a leaf image", type=["jpg", "jpeg", "png", "bmp", "webp"]
)

if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded image", use_container_width=True)

    with st.spinner("Analyzing..."):
        results = predict(model, image)

    top_label, top_prob = results[0]
    st.subheader("Prediction")
    st.success(f"**{pretty(top_label)}**  ·  {top_prob * 100:.2f}% confidence")

    st.subheader("Top 5 predictions")
    for label, prob in results[:5]:
        st.write(pretty(label))
        st.progress(min(max(prob, 0.0), 1.0))
else:
    st.info("Upload an image to get a prediction.")
