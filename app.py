"""Streamlit app: classify road damage with the fine-tuned MobileNetV2."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from common import CLASS_CODES, CLASS_NAMES, IMG_SIZE, crop_and_resize  # noqa: E402

MODEL_PATH = ROOT / "models" / "finetune.keras"
RESULTS = ROOT / "results"
SAMPLES = ROOT / "samples"
MIN_SIDE = 64
MAX_PIXELS = 40_000_000
LOW_CONFIDENCE = 0.5
DESCRIPTIONS = {
    "D00": "A crack running along the direction of travel.",
    "D10": "A crack running across the road.",
    "D20": "A network of connected cracks that looks like reptile skin.",
    "D40": "A hole or bowl-shaped hollow in the road surface.",
}

st.set_page_config(page_title="Road Damage Classification", page_icon="🛣️", layout="wide")


@st.cache_resource(show_spinner="Loading the trained model...")
def load_model():
    from tensorflow import keras
    return keras.models.load_model(MODEL_PATH, compile=False)


def read_image(source):
    """Open and validate an image. Raises ValueError with a message for the user."""
    try:
        image = Image.open(source)
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("This image is too large. Please use one below 40 megapixels.")
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise ValueError("This file could not be read as an image. Please upload a valid JPG or PNG.") from None
    if min(image.size) < MIN_SIDE:
        raise ValueError(f"This image is too small. Each side needs at least {MIN_SIDE} pixels.")
    return image


def choose_region(image):
    """Let the user place a square around the damage."""
    short = min(image.size)
    percent = st.slider("Square size (% of the shorter side)", 15, 100, 100)
    side = min(max(int(short * percent / 100), min(MIN_SIDE, short)), short)
    left = top = 0
    if image.width > side:
        left = st.slider("Move left / right", 0, image.width - side, (image.width - side) // 2)
    if image.height > side:
        top = st.slider("Move up / down", 0, image.height - side, (image.height - side) // 2)
    return left, top, left + side, top + side


def predict(image, region):
    batch = np.asarray(crop_and_resize(image, region), dtype="float32")[None]
    return load_model().predict(batch, verbose=0)[0]


def predict_tab():
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("1. Choose an image")
        samples = sorted(SAMPLES.glob("*.jpg"))
        source_type = st.radio("Image source", ["Upload an image", "Use a test sample"], horizontal=True)
        if source_type == "Upload an image":
            source = st.file_uploader("Road image (JPG or PNG)", type=["jpg", "jpeg", "png"])
        else:
            source = st.selectbox("Sample from the unseen test set", samples, format_func=lambda p: p.stem)
        if source is None:
            st.info("Upload a road photo, or switch to a test sample.")
            return
        try:
            image = read_image(source)
        except ValueError as error:
            st.error(str(error))
            return

        st.subheader("2. Place the square around the damage")
        st.caption("The model was trained on close crops, so keep one damaged area inside the square.")
        region = choose_region(image)
        preview = image.copy()
        ImageDraw.Draw(preview).rectangle(
            [region[0], region[1], region[2] - 1, region[3] - 1],
            outline=(255, 60, 60), width=max(2, min(image.size) // 100))
        st.image(preview, caption=f"{image.width} x {image.height} pixels", width=460)

    with right:
        st.subheader("3. Result")
        try:
            probabilities = predict(image, region)
        except Exception as error:  # show a clear message instead of a crash page
            st.error(f"The prediction failed: {error}")
            return
        best = int(np.argmax(probabilities))
        code, confidence = CLASS_CODES[best], float(probabilities[best])
        st.metric("Predicted damage", CLASS_NAMES[best])
        st.write(f"Confidence: **{confidence:.1%}**")
        st.write(f"**{code}:** {DESCRIPTIONS[code]}")
        if confidence < LOW_CONFIDENCE:
            st.warning("The model is unsure. Try a tighter square around the damage or a clearer photo.")
        for i in np.argsort(probabilities)[::-1]:
            st.progress(float(probabilities[i]), text=f"{CLASS_NAMES[i]}: {probabilities[i]:.1%}")
        st.image(crop_and_resize(image, region), caption=f"Model input ({IMG_SIZE} x {IMG_SIZE})", width=200)
        st.caption("The model always picks one of four damage types. It has no 'undamaged road' class.")


def performance_tab():
    comparison = pd.read_csv(RESULTS / "comparison.csv")
    metrics = json.loads((RESULTS / "metrics.json").read_text())["finetune"]
    final = comparison.iloc[-1]
    st.subheader("Fine-tuned MobileNetV2 on the unseen test set")
    for column, name in zip(st.columns(4), ["Accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)"]):
        column.metric(name, f"{final[name]:.1%}")

    st.subheader("Comparison of the three models")
    st.dataframe(comparison.round(3), hide_index=True)

    st.subheader("Results by class and by country (fine-tuned model)")
    left, right = st.columns(2)
    left.dataframe(pd.DataFrame(metrics["report"]).T.loc[CLASS_NAMES].round(3))
    countries = pd.DataFrame(metrics["accuracy_by_country"]).T
    countries["crops"] = countries["crops"].astype(int)
    right.dataframe(countries.round(3))

    st.image(str(RESULTS / "confusion_matrix.png"), caption="Confusion matrices (test set)")
    st.image(str(RESULTS / "accuracy.png"), caption="Training and validation accuracy")
    st.image(str(RESULTS / "loss.png"), caption="Training and validation loss")


def about_tab():
    st.subheader("The problem")
    st.write("Road agencies inspect thousands of kilometres of road by eye, which is slow and expensive. "
             "This project sorts photos of damaged road by damage type, so that repairs can be planned faster.")
    st.subheader("The dataset")
    st.write("Crops cut from the annotated regions of the Road Damage Dataset 2022 (RDD2022), with images from "
             "China, the Czech Republic, India and the United States. Data: Arya et al., FigShare, "
             "[doi:10.6084/m9.figshare.21431547](https://doi.org/10.6084/m9.figshare.21431547).")
    st.dataframe(pd.read_csv(RESULTS / "dataset_counts.csv"), hide_index=True)
    st.image(str(RESULTS / "sample_crops.png"), caption="Training crops: one damage type per row")
    st.subheader("The model")
    st.write("MobileNetV2 pretrained on ImageNet, with a new classification head for four classes. The head was "
             "trained first with the pretrained layers frozen. The top layers of MobileNetV2 were then unfrozen "
             "and fine-tuned with a lower learning rate.")
    st.write("This is a student project for learning. It does not replace a professional road inspection.")


st.title("Road Damage Classification")
st.write("Upload a road photo and a fine-tuned MobileNetV2 predicts the type of damage: "
         "longitudinal crack, transverse crack, alligator crack or pothole.")
st.caption("CSC-342(L) Artificial Neural Networks and Deep Learning | Muhammad Shayan | Reg. No. 15352")

if not MODEL_PATH.exists():
    st.error(f"The trained model was not found at {MODEL_PATH.relative_to(ROOT)}. Run src/train.py first.")
    st.stop()
tabs = st.tabs(["Classify an image", "Model performance", "About the project"])
for tab, content in zip(tabs, [predict_tab, performance_tab, about_tab]):
    with tab:
        content()
