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

# display name -> (model file, key in the metrics json files)
MODELS = {
    "CNN + augmentation (recommended)": ("cnn_augmented_40e12p.keras", "augmented"),
    "CNN baseline": ("cnn_baseline_40e12p.keras", "baseline"),
}

# epochs actually run before early stopping (read from the training logs and curves)
EPOCHS_RUN = {
    "30e5p": {"baseline": 17, "augmented": 11},
    "40e12p": {"baseline": 24, "augmented": 40},
}

# ---- project details shown in the "About" tab (edit these) ----
AUTHOR = "Viraj Ajay Mhetar"
AFFILIATION = "B.Tech Polymer Engineering and Technology, Institute of Chemical Technology (ICT), Mumbai"
CONTACT_EMAIL = "virajmhetar2@gmail.com"   # optional: shown in the About tab if filled in
REPO_URL = "https://github.com/VAMpire29122004/Sem7_ESE_Q2"        # optional: GitHub repository link

LEE_CITATION = (
    "Lee, G.; Jung, J.; Moon, S.; Jung, J.; Jhang, K. Microscopic Image Dataset with Segmentation and "
    "Detection Labels for Microplastic Analysis in Sewage: Enhancing Research and Environmental "
    "Monitoring. *Microplastics* **2024**, 3(2), 264–275. "
    "[https://doi.org/10.3390/microplastics3020016](https://doi.org/10.3390/microplastics3020016)"
)

st.set_page_config(page_title="Microparticle Classifier", page_icon="🔬")


# ------------------------------------------------------------------ helpers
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


def show_file(name, caption, width="content"):
    path = os.path.join(ART, name)
    if os.path.exists(path):
        st.image(path, caption=caption, width=width)


def results_table(metrics, tag):
    """One row per model: epochs run, headline metrics and error counts, read from a metrics json."""
    rows = {}
    for name, (_, key) in MODELS.items():
        if key not in metrics:
            continue
        d = metrics[key]
        cm = d["confusion_matrix"]            # rows = true class, columns = predicted (fragment, fiber)
        fiber = d["per_class"]["fiber"]
        rows[name] = {"Epochs run": EPOCHS_RUN.get(tag, {}).get(key, "n/a"),
                      "Accuracy": d["accuracy"], "Macro F1": d["f1_macro"],
                      "Fiber precision": fiber["precision"], "Fiber recall": fiber["recall"],
                      "Fibers missed": cm[1][0], "Fragments called fiber": cm[0][1]}
    return pd.DataFrame.from_dict(rows, orient="index").round(3)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Controls")
    choice = st.selectbox("Model", list(MODELS))
    compare = st.checkbox("Compare with the other model")
    threshold = st.slider("Confidence threshold", 0.50, 0.99, 0.70, 0.01,
                          help="Predictions with a top probability below this value are flagged as uncertain.")
    st.divider()
    st.caption("Data: Lee et al. (2024), CC BY-NC-SA 4.0. This app is not endorsed by the dataset authors.")

# ------------------------------------------------------------------ header
st.title("🔬 Microparticle Classifier")
st.caption("Classifies a cropped microscope image of a single particle as a **fragment** or a **fiber**, "
           "using a CNN trained on the Microplastics-in-Sewage dataset (Lee et al., 2024).")

tab_pred, tab_eval, tab_about = st.tabs(["Predict", "Model evaluation", "About & methods"])

# ------------------------------------------------------------------ predict
with tab_pred:
    with st.expander("How to get a good result"):
        st.markdown(
            "- Use an image of **one particle**, cropped fairly tightly with a little background around it "
            "(the training crops were the particle's bounding box plus about 40% margin).\n"
            "- Non-square images are padded to a square and resized to 64×64.\n"
            "- The model was trained on sewage-sample microscope images. Images from a different microscope, "
            "lighting or magnification may give unreliable results.")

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
            for cls, p in zip(CLASSES, probs):
                st.write(f"{cls}: {p:.1%}")
                st.progress(float(p))
            if probs[k] < threshold:
                st.warning(f"Uncertain: top confidence {probs[k]:.1%} is below your {threshold:.0%} threshold. "
                           "The particle may be ambiguous, or unlike the training images.")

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
        st.warning("artifacts/metrics_40e12p.json not found. Run the notebook first.")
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
                st.dataframe(results_table(r1, "30e5p"))
                show_file("training_curves_30e5p.png", "Round 1 learning curves")

# ------------------------------------------------------------------ about
with tab_about:
    st.header("About this project")
    st.markdown(
        "An end-to-end example of automated particle classification from microscope images: a CNN is trained "
        "to label single particles as **fragment** or **fiber**, evaluated on a held-out test set, and served "
        "through this app. It was built as a coursework and learning project, using the public "
        "Microplastics-in-Sewage dataset.")
    st.markdown(f"**Built by:** {AUTHOR}, {AFFILIATION}.")
    if CONTACT_EMAIL:
        st.markdown(f"**Contact:** {CONTACT_EMAIL}")
    if REPO_URL:
        st.markdown(f"**Code:** [{REPO_URL}]({REPO_URL})")

    st.subheader("Data credit and license")
    st.info(
        "All training and test images come from the Microplastics-in-Sewage dataset. Please cite:\n\n"
        f"{LEE_CITATION}\n\n"
        "The dataset is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). "
        "**Changes made:** particles were cut out of the full microscope frames as 64×64 crops, one per "
        "particle, using the dataset's instance masks. The crops shown in this app are derived from the "
        "dataset and are shared under the same license, for non-commercial, educational use only. "
        "This project is independent and is not endorsed by the dataset authors.")

    st.subheader("Data and preprocessing")
    st.markdown(
        "Each microscope frame contains several particles, so a frame has no single label. The instance "
        "masks store, for every particle, its class and a unique id, which makes it possible to classify "
        "particles one at a time:\n\n"
        "1. **Locate particles:** pixels where mask channel 0 equals 255. (Particle id 0 would otherwise be "
        "confused with the background.)\n"
        "2. **Label:** mask channel 1 gives the class (0 = fragment, 100 = fiber).\n"
        "3. **Crop with context:** the bounding box of each particle is expanded by about 40% and made "
        "square, so elongated fibers keep their aspect ratio.\n"
        "4. **Resize** to 64×64 RGB with Lanczos interpolation. Scaling to [0, 1] is the first layer of the "
        "model, so the app and training use identical preprocessing.\n"
        "5. **Splits:** the dataset's own train / validation / test split is kept. It is made by photo, so "
        "crops from one photo never appear in two splits.\n"
        "6. **Class imbalance:** fibers are the minority class, so class weights are used in training.")
    if m is not None and "counts" in m:
        counts = pd.DataFrame(m["counts"]).T
        counts["total"] = counts.sum(axis=1)
        st.dataframe(counts)

    st.subheader("Model")
    st.markdown(
        "A small CNN trained **from scratch** (no pre-trained weights, no transfer from another dataset):\n\n"
        "| Stage | Layers |\n|---|---|\n"
        "| Input | 64×64×3 RGB, then a Rescaling layer (÷255) |\n"
        "| Block 1 | 2 × Conv 3×3 (32 filters, ReLU) → MaxPool 2×2 |\n"
        "| Block 2 | 2 × Conv 3×3 (64 filters, ReLU) → MaxPool 2×2 |\n"
        "| Block 3 | Conv 3×3 (128 filters, ReLU) → MaxPool 2×2 |\n"
        "| Head | Global average pooling → Dense 64 (ReLU) → Dropout 0.5 → Dense 2 (softmax) |\n\n"
        "Training: Adam (learning rate 1e-3), batch size 64, sparse categorical cross-entropy, balanced class "
        "weights, early stopping on validation loss with the best weights restored, fixed random seed.")

    st.subheader("The one modification: data augmentation")
    st.markdown(
        "Particles have no preferred orientation under the microscope, so the augmented model adds random "
        "horizontal and vertical flips, rotation up to ±180°, zoom up to 15%, and brightness and contrast "
        "changes up to 15% in front of the same network. These layers are only active during training, so "
        "the app always feeds the original crop to the model.")

    st.subheader("Two rounds of training")
    r1_about, r2_about = load_json("metrics_30e5p.json"), load_json("metrics_40e12p.json")
    st.markdown(
        "**Round 1 (up to 30 epochs, patience 5).** Augmentation looked worse than the baseline. The curves "
        "showed why: the augmented model's training loss was still falling when early stopping ended its run "
        "after 11 epochs, so it had not converged.\n\n"
        "**Round 2 (up to 40 epochs, patience 12).** Both models were retrained from scratch with more room. "
        "The baseline stopped at epoch 24 and restored the same best weights as before, so its results did not "
        "change. The augmented model ran all 40 epochs and improved clearly, mainly by finding more fibers.")
    if r1_about is not None:
        st.caption("Round 1: 30 epochs, patience 5")
        st.dataframe(results_table(r1_about, "30e5p"))
    if r2_about is not None:
        st.caption("Round 2: 40 epochs, patience 12 (final models used in this app)")
        st.dataframe(results_table(r2_about, "40e12p"))

    st.subheader("Limitations")
    st.markdown(
        "- **Morphology only.** The label says fragment or fiber. It does not identify the material, and it "
        "cannot separate plastic from natural material such as cellulose. Spectroscopy (FTIR or Raman) is "
        "needed for that.\n"
        "- **One dataset, one imaging setup.** All results are on sewage-sample images from the dataset. "
        "Performance on other microscopes, lighting or sample types has not been tested and is likely lower.\n"
        "- **Fibers are the weaker class.** Fiber recall is about 0.85 for the final model. Thin or short "
        "fibers, and crops containing neighbouring particles, are likely causes (not tested).\n"
        "- **Single run per configuration.** Each model was trained once with one random seed, so the size of "
        "the improvement has no error bar. The augmented model also used all 40 epochs, so it may not have "
        "fully converged.\n"
        "- **Test set use.** Early stopping used the validation set only. The round 1 test results were seen "
        "before round 2 was planned.")

    st.subheader("Context and related work")
    st.markdown(
        "Automated image analysis of particles is used well beyond environmental monitoring, for example to "
        "watch crystallization and dissolution processes in chemical and pharmaceutical manufacturing "
        "(Salami et al., 2021; Taseva et al., 2023; Bruno et al., 2018). In microplastics research, CNNs have "
        "been compared for classifying particle shape (Akkajit et al., 2023; Devipriya et al., 2025). "
        "**This project does not test any process-monitoring use.** It trains and tests only on the sewage "
        "dataset, and any transfer to other imaging settings would need its own data and validation.")

    st.subheader("References")
    st.markdown(
        "1. " + LEE_CITATION + "\n"
        "2. Akkajit, P.; Sukkuea, A.; Thongnonghin, B. Comparative analysis of five convolutional neural "
        "networks and transfer learning classification approach for microplastics in wastewater treatment "
        "plants. *Ecological Informatics* **2023**, 78, 102328.\n"
        "3. Devipriya, K.; Tlija, M.; Kumar, C. K.; Kumar, V. C.; Jana, S.; Jana, C. Automated micro-plastic "
        "detection and classification using deep convolution neural network pre-trained models and transfer "
        "learning. *AIP Advances* **2025**, 15, 025207. https://doi.org/10.1063/5.0243976\n"
        "4. Salami, H.; McDonald, M. A.; Bommarius, A. S.; Rousseau, R. W.; Grover, M. A. In Situ Imaging "
        "Combined with Deep Learning for Crystallization Process Monitoring: Application to Cephalexin "
        "Production. *Organic Process Research & Development* **2021**, 25(7), 1670–1679.\n"
        "5. Taseva, A. R.; Persoons, T.; D'Arcy, D. M. Application of an AI image analysis and classification "
        "approach to characterise dissolution and precipitation events in the flow through apparatus. "
        "*European Journal of Pharmaceutics and Biopharmaceutics* **2023**, 189, 36–47.\n"
        "6. Bruno, A. E. et al. Classification of crystallization outcomes using deep convolutional neural "
        "networks. *PLoS ONE* **2018**, 13(6), e0198883.")
