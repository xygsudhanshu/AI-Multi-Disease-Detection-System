import os

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow import keras

APP_NAME = "PulmoAI"  # naam final hone par sirf yahi line badalni hai

st.set_page_config(page_title=f"{APP_NAME} | Lungs Test", page_icon="🫁", layout="wide")

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resnet50_model.keras")

# training ke time ka order (folder names alphabetical)
CLASSES = ["Bengin cases", "Malignant cases", "Normal cases"]
LABEL = {"Bengin cases": "Benign", "Malignant cases": "Malignant", "Normal cases": "Normal"}
BAR_COLOR = {"Bengin cases": "#E0A100", "Malignant cases": "#D64545", "Normal cases": "#2E9E6B"}

# ---------------------------------------------------------------- style
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
  --ink:#0F1B2D; --muted:#5B6B7F; --line:#DCE4EC; --bg:#F3F6F9; --card:#FFFFFF;
  --brand:#0E7C86; --brand-dark:#0A5C64;
}
.stApp { background: var(--bg); }
html, body, .stApp, .stMarkdown, p, label, span, li, div { font-family:'Manrope',sans-serif; color:var(--ink); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.2rem; max-width: 1150px; }

/* top bar */
.topbar {
  display:flex; align-items:center; justify-content:space-between;
  background:var(--card); border:1px solid var(--line); border-radius:14px;
  padding:14px 22px; margin-bottom:22px;
}
.brand { font-weight:800; font-size:1.25rem; color:var(--brand-dark); letter-spacing:-0.01em; }
.brand span { color:var(--ink); font-weight:600; }
.tag { font-size:0.82rem; color:var(--muted); font-weight:600; }

h1.title { font-size:2rem; font-weight:800; letter-spacing:-0.02em; margin:0 0 4px; }
p.sub { color:var(--muted); margin:0 0 18px; max-width:62ch; }

.card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:20px 22px; margin-bottom:16px; }
.card h4 { margin:0 0 10px; font-size:1rem; font-weight:700; }

.result { border-radius:14px; padding:18px 22px; margin-bottom:16px; border:1px solid; border-left-width:6px; }
.result .lbl { font-size:0.85rem; font-weight:600; color:var(--muted); margin:0; }
.result .val { font-size:1.9rem; font-weight:800; margin:2px 0 6px; letter-spacing:-0.02em; }
.result .conf { font-weight:700; }
.result p.note { margin:10px 0 0; }

.prow { margin:12px 0; }
.prow .top { display:flex; justify-content:space-between; font-weight:600; font-size:0.93rem; margin-bottom:5px; }
.track { background:#E9EEF3; border-radius:99px; height:9px; overflow:hidden; }
.fill { height:100%; border-radius:99px; }

.small { font-size:0.86rem; color:var(--muted); }
.disclaimer {
  background:#FFF8E6; border:1px solid #F0DBA0; border-radius:12px;
  padding:12px 16px; font-size:0.88rem; margin-top:8px;
}

/* sidebar */
section[data-testid="stSidebar"] { background:#0F1B2D; }
section[data-testid="stSidebar"] * { color:#E8EEF5 !important; }
section[data-testid="stSidebar"] .brand-side { font-weight:800; font-size:1.3rem; margin-bottom:2px; }

/* uploader + buttons */
[data-testid="stFileUploader"] section { background:#FAFCFE; border:1.5px dashed #9FB3C6; border-radius:12px; }
[data-testid="stFileUploader"] section * { color:var(--ink) !important; }
[data-testid="stFileUploader"] button {
  background:var(--brand); color:#fff !important; border:none; border-radius:8px; font-weight:600;
}
[data-testid="stFileUploader"] button * { color:#fff !important; }
[data-testid="stExpander"] { background:var(--card); border:1px solid var(--line); border-radius:12px; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- model
@st.cache_resource(show_spinner=False)
def load_everything():
    model = keras.models.load_model(MODEL_PATH)
    base = model.get_layer("resnet50")
    last_conv = base.get_layer("conv5_block3_out")
    feat_model = keras.Model(base.input, [last_conv.output, base.output])
    head = model.layers[model.layers.index(base) + 1 :]
    return model, feat_model, head


def gradcam(feat_model, head, img_batch, class_idx):
    x = keras.applications.resnet50.preprocess_input(img_batch.copy())
    with tf.GradientTape() as tape:
        conv_out, base_out = feat_model(x, training=False)
        tape.watch(conv_out)
        h = base_out
        for layer in head:
            h = layer(h, training=False)
        score = h[:, class_idx]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]
    cam = tf.maximum(cam, 0) / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy()


def make_overlay(arr, cam):
    cam = cv2.resize(cam, (224, 224))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1]
    return (0.6 * arr[0] + 0.4 * heat).astype("uint8")


def prob_row(name, p, color):
    return (
        f'<div class="prow"><div class="top"><span>{name}</span><span>{p*100:.1f}%</span></div>'
        f'<div class="track"><div class="fill" style="width:{max(p*100,1.5):.1f}%;background:{color}"></div></div></div>'
    )


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f'<div class="brand-side">{APP_NAME}</div>', unsafe_allow_html=True)
    st.markdown('<p class="small">AI-based disease detection</p>', unsafe_allow_html=True)
    st.markdown("---")
    module = st.radio(
        "Select test",
        ["Lung Cancer (CT scan)", "Diabetes (coming soon)", "Heart Disease (coming soon)", "Kidney Disease (coming soon)"],
    )
    st.markdown("---")
    st.markdown(
        '<p class="small">Model: ResNet50<br>Method: Transfer learning<br>Dataset: IQ-OTH/NCCD</p>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- header
st.markdown(
    f"""
<div class="topbar">
  <div class="brand">{APP_NAME} <span>| Lungs Test</span></div>
  <div class="tag">Educational project</div>
</div>
""",
    unsafe_allow_html=True,
)

if not module.startswith("Lung"):
    st.markdown('<h1 class="title">Coming soon</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub">This module is under development.</p>', unsafe_allow_html=True)
    st.stop()

if not os.path.exists(MODEL_PATH):
    st.error("resnet50_model.keras not found. Place it in the same folder as this file.")
    st.stop()

st.markdown('<h1 class="title">Lung Cancer Detection</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub">Upload a chest CT slice. The model classifies it as Normal, Benign or Malignant '
    "and highlights the regions that influenced its decision.</p>",
    unsafe_allow_html=True,
)

left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown('<div class="card"><h4>1. Upload CT scan</h4>', unsafe_allow_html=True)
    file = st.file_uploader("CT scan", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    st.markdown(
        '<p class="small">Formats: JPG, JPEG, PNG. Use axial chest CT slices similar to the IQ-OTH/NCCD '
        "dataset. Screenshots, X-rays or other image types give unreliable results.</p></div>",
        unsafe_allow_html=True,
    )

    if file is not None:
        img = Image.open(file).convert("RGB").resize((224, 224))
        st.image(img, caption="Uploaded scan", use_container_width=True)

with right:
    st.markdown("#### Result")
    if file is None:
        st.markdown(
            '<div class="card"><p class="small" style="margin:0">Upload a scan to see the prediction.</p></div>',
            unsafe_allow_html=True,
        )
    else:
        with st.spinner("Analysing scan..."):
            model, feat_model, head = load_everything()
            arr = np.array(img, dtype="float32")[None]
            probs = model.predict(arr, verbose=0)[0]
            pred = int(np.argmax(probs))
            conf = float(probs[pred])
            cam = gradcam(feat_model, head, arr, pred)
            overlay = make_overlay(arr, cam)

        name = CLASSES[pred]

        # thresholds (viva me bol sakte ho: heuristic hai, tune kiye ja sakte hain)
        OTHER_BELOW = 0.60   # isse kam: teeno classes me fit nahi hota
        UNSURE_BELOW = 0.80  # isse kam: pakka nahi

        if conf < OTHER_BELOW:
            title, bg, edge = "Not one of the 3 classes", "#EEF1F6", "#5B6B7F"
            msg = (
                "The scan does not clearly match Normal, Benign or Malignant. It may show another lung "
                "condition (for example an infection) or may not be a suitable image. "
                "This is not a Normal result. Please consult a doctor."
            )
        elif conf < UNSURE_BELOW:
            title, bg, edge = "Inconclusive", "#FFF6E0", "#E0A100"
            msg = (
                f"The model leans {LABEL[name]} but is not confident enough to say. "
                "Please consult a doctor."
            )
        elif name == "Malignant cases":
            title, bg, edge = "Malignant", "#FDECEC", "#D64545"
            msg = "The model found patterns similar to cancerous scans. Please get this confirmed by a doctor."
        elif name == "Bengin cases":
            title, bg, edge = "Benign", "#FFF6E0", "#E0A100"
            msg = "The model found a non-cancerous looking abnormality. A medical check-up is still recommended."
        else:
            title, bg, edge = "Normal", "#E8F6EF", "#2E9E6B"
            msg = "The model did not find suspicious patterns. This is not a medical clearance."

        st.markdown(
            f'<div class="result" style="background:{bg};border-color:{edge}">'
            f'<p class="lbl">Prediction</p><p class="val">{title}</p>'
            f'<span class="conf">Model confidence: {conf*100:.1f}%</span>'
            f'<p class="note">{msg}</p></div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<p class="small">This model only knows 3 classes (Normal, Benign, Malignant). '
            "Other lung conditions such as pneumonia or COVID-19 can be misclassified, "
            "sometimes with high confidence.</p>",
            unsafe_allow_html=True,
        )

        rows = "".join(prob_row(LABEL[c], float(p), BAR_COLOR[c]) for c, p in zip(CLASSES, probs))
        st.markdown(f'<div class="card"><h4>Class probabilities</h4>{rows}</div>', unsafe_allow_html=True)

if file is not None:
    st.markdown("#### Model attention (Grad-CAM)")
    g1, g2 = st.columns(2, gap="large")
    with g1:
        st.image(img, caption="Original", use_container_width=True)
    with g2:
        st.image(overlay, caption="Grad-CAM heatmap", use_container_width=True)
    st.markdown(
        '<p class="small">Red and yellow areas show where the model focused. '
        "The focus is not always inside the lung region, which is a known limitation of this model.</p>",
        unsafe_allow_html=True,
    )

with st.expander("About the model and its limitations"):
    st.markdown(
        """
- **Architecture:** ResNet50 pre-trained on ImageNet, fine-tuned on the IQ-OTH/NCCD lung CT dataset (3 classes).
- **Test accuracy:** about 88% on a held-out set of 165 images.
- **Limitations:** small dataset; only 11 Benign test images, so Benign results are less reliable; some Malignant scans were predicted as Normal.
- **Confidence:** the percentage is the model's own score, not the true probability of cancer.
- **Unseen conditions:** the model was trained on only 3 classes. Images below 60% confidence are shown as "Not one of the 3 classes", but other conditions can still be predicted confidently, so this check is a safeguard, not a detector.
"""
    )

st.markdown(
    '<div class="disclaimer"><b>Disclaimer:</b> This tool is for educational purposes only and is not a medical '
    "device. It cannot replace diagnosis by a qualified doctor.</div>",
    unsafe_allow_html=True,
)