import glob
import json
import os

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

ART = "artifacts"
IMG = 64
CLASSES = ["fragment", "fiber"]

# display name -> (model file, key in metrics.json)
MODELS = {
    "CNN + augmentation (recommended)": ("cnn_augmented_40e12p.keras", "augmented"),
    "CNN baseline": ("cnn_baseline_40e12p.keras", "baseline"),
}

st.set_page_config(page_title="Microparticle Classifier", page_icon="🔬")


@st.cache_resource
def load_model(fname):
    import tensorflow as tf
    return tf.keras.models.load_model(os.path.join(ART, fname))


def preprocess(img: Image.Image) -> np.ndarray:
    """Same input format as training crops: RGB, square, 64x64, pixel values 0-255.
    Non-square uploads are padded (not cropped) so long fibers stay intact.
    Scaling to [0, 1] happens inside the model."""
    img = img.convert("RGB")
    arr = np.asarray(img)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    pad_colour = tuple(int(v) for v in np.median(border, axis=0))
    img = ImageOps.pad(img, (IMG, IMG), method=Image.Resampling.LANCZOS, color=pad_colour)
    return np.asarray(img, dtype="float32")[None, ...]


def predict(fname, x):
    return load_model(fname).predict(x, verbose=0)[0]


def load_json(name):
    path = os.path.join(ART, name)
    return json.load(open(path)) if os.path.exists(path) else None


def show_file(name, caption, width='content'):
    path = os.path.join(ART, name)
    if os.path.exists(path):
        st.image(path, caption=caption, width=width)


st.title("🔬 Microparticle Classifier")
st.caption("Classifies a cropped microscope image of a single particle as a **fragment** or a **fiber**. "
           "Trained on the Microplastics-in-Sewage dataset (Lee et al., 2024; CC BY-NC-SA).")

tab_pred, tab_eval = st.tabs(["Predict", "Model evaluation"])

# ------------------------------------------------------------------ predict
with tab_pred:
    with st.expander("How to get a good result"):
        st.markdown(
            "- Use an image of **one particle**, cropped fairly tightly with a little background around it "
            "(the training crops were the particle's bounding box plus about 40% margin).\n"
            "- Non-square images are padded to a square and resized to 64×64.\n"
            "- The model was trained on sewage-sample microscope images. Images from a different microscope, "
            "lighting or magnification may give unreliable results.")

    choice = st.selectbox("Model", list(MODELS))
    compare = st.checkbox("Compare with the other model")
    src = st.radio("Image source", ["Upload a particle crop", "Use a test-set sample"], horizontal=True)

    img, true_label = None, None
    if src == "Upload a particle crop":
        up = st.file_uploader("Upload an image of ONE particle", type=["jpg", "jpeg", "png", "webp"])
        if up:
            img = Image.open(up)
    else:
        files = sorted(glob.glob(os.path.join(ART, "samples", "*.png")))
        if files:
            pick = st.selectbox("Sample", files, format_func=lambda p: os.path.basename(p)[:-4])
            img = Image.open(pick)
            true_label = os.path.basename(pick).split("_")[0]
        else:
            st.info("No sample images found in artifacts/samples/.")

    if img is not None:
        x = preprocess(img)
        c1, c2 = st.columns(2)
        c1.image(img, caption="Input", width=256)
        c2.image(x[0].astype("uint8"), caption=f"What the model sees ({IMG}×{IMG})", width=192)

        fname = MODELS[choice][0]
        if not os.path.exists(os.path.join(ART, fname)):
            st.error(f"Model file artifacts/{fname} not found.")
        else:
            probs = predict(fname, x)
            k = int(probs.argmax())
            st.subheader(f"Prediction: {CLASSES[k]} ({probs[k]:.1%})")
            if true_label is not None:
                if CLASSES[k] == true_label:
                    st.success(f"Correct. True label: {true_label}.")
                else:
                    st.error(f"Incorrect. True label: {true_label}.")
            st.bar_chart(pd.DataFrame({"probability": probs}, index=CLASSES))
            if probs[k] < 0.7:
                st.info("Low confidence. The particle may be ambiguous, or unlike the training images.")

            if compare:
                rows = {}
                for name, (f, _) in MODELS.items():
                    if os.path.exists(os.path.join(ART, f)):
                        p = predict(f, x)
                        rows[name] = {"prediction": CLASSES[int(p.argmax())],
                                      "P(fragment)": round(float(p[0]), 3),
                                      "P(fiber)": round(float(p[1]), 3)}
                st.dataframe(pd.DataFrame(rows).T)

        st.warning("This is a shape-based label (fragment vs fiber). It does not identify the material and "
                   "cannot tell plastic from natural particles such as cellulose. Confirm with FTIR or Raman.")

# ------------------------------------------------------------------ evaluation
with tab_eval:
    m = load_json("metrics_40e12p.json")
    if m is None:
        st.warning("artifacts/metrics.json not found. Run the notebook first.")
    else:
        st.subheader("Test-set results")
        st.caption("Final training run: up to 40 epochs, early-stopping patience 12. "
                   "Macro = unweighted average of the two classes.")
        rows = {}
        for name, (_, key) in MODELS.items():
            if key in m:
                d, f = m[key], m[key]["per_class"]["fiber"]
                rows[name] = {"Accuracy": d["accuracy"], "Macro precision": d["precision_macro"],
                              "Macro recall": d["recall_macro"], "Macro F1": d["f1_macro"],
                              "Fiber precision": f["precision"], "Fiber recall": f["recall"],
                              "Fiber F1": f["f1-score"]}
        st.dataframe(pd.DataFrame(rows).T.round(3))

        st.write("Particle crops per split:", m.get("counts", {}))
        st.markdown("Fibers are the minority class (about 21% of training crops) and the harder one, so read "
                    "the **fiber recall** and **macro F1** columns rather than accuracy alone.")

        st.subheader("Confusion matrices")
        cols = st.columns(2)
        with cols[0]:
            show_file("confusion_augmented_40e12p.png", "Augmented", width=320)
        with cols[1]:
            show_file("confusion_baseline_40e12p.png", "Baseline", width=320)

        st.subheader("Learning curves")
        show_file("training_curves_40e12p.png", "Solid = training, dashed = validation (final run)")

        st.subheader("Correct and incorrect predictions")
        show_file("examples_augmented_40e12p.png", "Augmented model")
        show_file("examples_baseline_40e12p.png", "Baseline model")

        r1 = load_json("metrics_30e5p.json")
        if r1 is not None:
            with st.expander("Earlier run: 30 epochs, patience 5"):
                st.markdown("The augmented model stopped after 11 epochs while its training loss was still "
                            "falling, so that run did not test augmentation fairly. The longer run above did.")
                r1rows = {}
                for name, (_, key) in MODELS.items():
                    if key in r1:
                        d, f = r1[key], r1[key]["per_class"]["fiber"]
                        r1rows[name] = {"Accuracy": d["accuracy"], "Macro F1": d["f1_macro"],
                                        "Fiber recall": f["recall"], "Fiber F1": f["f1-score"]}
                st.dataframe(pd.DataFrame(r1rows).T.round(3))
                show_file("training_curves_30e5p.png", "Round 1 learning curves")
