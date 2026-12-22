import json
import os

import numpy as np
import pandas as pd
import streamlit as st

APP_NAME = "Multi-Disease Detection System"  # poore project ka naam
LUNG_NAME = "PulmoAI"  # sirf lung cancer model ka naam
HERE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title=APP_NAME, page_icon="🫁", layout="wide")

LUNG_MODEL_PATH = os.path.join(HERE, "resnet50_model.keras")
DIAB_MODEL_PATH = os.path.join(HERE, "diabetes_xgb.json")
DIAB_META_PATH = os.path.join(HERE, "diabetes_meta.json")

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

.gauge { position:relative; background:#E9EEF3; border-radius:99px; height:12px; margin:14px 0 6px; }
.gauge .gfill { height:100%; border-radius:99px; }
.gauge .mark { position:absolute; top:-5px; width:3px; height:22px; background:var(--ink); border-radius:2px; }
.glabels { display:flex; justify-content:space-between; font-size:0.8rem; color:var(--muted); }

.factor { padding:6px 0; border-bottom:1px solid var(--line); font-weight:600; font-size:0.93rem; }
.factor:last-child { border-bottom:none; }

.small { font-size:0.86rem; color:var(--muted); }
.disclaimer {
  background:#FFF8E6; border:1px solid #F0DBA0; border-radius:12px;
  padding:12px 16px; font-size:0.88rem; margin-top:8px;
}

section[data-testid="stSidebar"] { background:#0F1B2D; }
section[data-testid="stSidebar"] * { color:#E8EEF5 !important; }
section[data-testid="stSidebar"] .brand-side { font-weight:800; font-size:1.15rem; line-height:1.25; margin-bottom:2px; }

[data-testid="stFileUploader"] section { background:#FAFCFE; border:1.5px dashed #9FB3C6; border-radius:12px; }
[data-testid="stFileUploader"] section * { color:var(--ink) !important; }
[data-testid="stFileUploader"] button, .stFormSubmitButton button {
  background:var(--brand); color:#fff !important; border:none; border-radius:8px; font-weight:600;
}
[data-testid="stFileUploader"] button *, .stFormSubmitButton button * { color:#fff !important; }
[data-testid="stExpander"] { background:var(--card); border:1px solid var(--line); border-radius:12px; }
</style>
""",
    unsafe_allow_html=True,
)


def prob_row(name, p, color):
    return (
        f'<div class="prow"><div class="top"><span>{name}</span><span>{p*100:.1f}%</span></div>'
        f'<div class="track"><div class="fill" style="width:{max(p*100,1.5):.1f}%;background:{color}"></div></div></div>'
    )


def header(page_name):
    st.markdown(
        f"""
<div class="topbar">
  <div class="brand">{APP_NAME} <span>| {page_name}</span></div>
  <div class="tag">Educational project</div>
</div>
""",
        unsafe_allow_html=True,
    )


def disclaimer():
    st.markdown(
        '<div class="disclaimer"><b>Disclaimer:</b> This tool is for educational purposes only and is not a medical '
        "device. It cannot replace diagnosis by a qualified doctor.</div>",
        unsafe_allow_html=True,
    )


# ================================================================ LUNG
CLASSES = ["Bengin cases", "Malignant cases", "Normal cases"]
LABEL = {"Bengin cases": "Benign", "Malignant cases": "Malignant", "Normal cases": "Normal"}
BAR_COLOR = {"Bengin cases": "#E0A100", "Malignant cases": "#D64545", "Normal cases": "#2E9E6B"}


@st.cache_resource(show_spinner=False)
def load_lung():
    from tensorflow import keras

    model = keras.models.load_model(LUNG_MODEL_PATH)
    base = model.get_layer("resnet50")
    last_conv = base.get_layer("conv5_block3_out")
    feat_model = keras.Model(base.input, [last_conv.output, base.output])
    head = model.layers[model.layers.index(base) + 1 :]
    return model, feat_model, head


def gradcam(feat_model, head, img_batch, class_idx):
    import tensorflow as tf
    from tensorflow import keras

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
    import cv2

    cam = cv2.resize(cam, (224, 224))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1]
    return (0.6 * arr[0] + 0.4 * heat).astype("uint8")


def lung_page():
    from PIL import Image

    header(LUNG_NAME)

    if not os.path.exists(LUNG_MODEL_PATH):
        st.error("resnet50_model.keras not found. Place it in the same folder as app.py.")
        return

    st.markdown(f'<h1 class="title">{LUNG_NAME}: Lung Cancer Detection</h1>', unsafe_allow_html=True)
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
                model, feat_model, head = load_lung()
                arr = np.array(img, dtype="float32")[None]
                probs = model.predict(arr, verbose=0)[0]
                pred = int(np.argmax(probs))
                conf = float(probs[pred])
                cam = gradcam(feat_model, head, arr, pred)
                overlay = make_overlay(arr, cam)

            name = CLASSES[pred]
            OTHER_BELOW = 0.60
            UNSURE_BELOW = 0.80

            if conf < OTHER_BELOW:
                title, bg, edge = "Not one of the 3 classes", "#EEF1F6", "#5B6B7F"
                msg = (
                    "The scan does not clearly match Normal, Benign or Malignant. It may show another lung "
                    "condition (for example an infection) or may not be a suitable image. "
                    "This is not a Normal result. Please consult a doctor."
                )
            elif conf < UNSURE_BELOW:
                title, bg, edge = "Inconclusive", "#FFF6E0", "#E0A100"
                msg = f"The model leans {LABEL[name]} but is not confident enough to say. Please consult a doctor."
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
    disclaimer()


# ================================================================ DIABETES
FRIENDLY = {
    "HighBP": "High blood pressure",
    "HighChol": "High cholesterol",
    "CholCheck": "Cholesterol checked in last 5 years",
    "BMI": "Body mass index (BMI)",
    "Smoker": "Smoked 100+ cigarettes in life",
    "Stroke": "History of stroke",
    "HeartDiseaseorAttack": "Heart disease or heart attack",
    "PhysActivity": "Physical activity in last 30 days",
    "Fruits": "Fruit intake",
    "Veggies": "Vegetable intake",
    "HvyAlcoholConsump": "Heavy alcohol use",
    "AnyHealthcare": "Has health coverage",
    "NoDocbcCost": "Skipped doctor because of cost",
    "GenHlth": "General health rating",
    "MentHlth": "Poor mental health days",
    "PhysHlth": "Poor physical health days",
    "DiffWalk": "Difficulty walking or climbing stairs",
    "Sex": "Sex",
    "Age": "Age group",
    "Education": "Education level",
    "Income": "Income bracket",
}
AGE_LABELS = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
              "55-59", "60-64", "65-69", "70-74", "75-79", "80 or older"]
GEN_LABELS = ["1 - Excellent", "2 - Very good", "3 - Good", "4 - Fair", "5 - Poor"]
EDU_LABELS = ["Never attended / kindergarten only", "Elementary", "Some high school",
              "High school graduate", "Some college", "College graduate"]
INC_LABELS = ["Less than $10,000", "$10,000 - 15,000", "$15,000 - 20,000", "$20,000 - 25,000",
              "$25,000 - 35,000", "$35,000 - 50,000", "$50,000 - 75,000", "$75,000 or more"]


@st.cache_resource(show_spinner=False)
def load_diabetes():
    from xgboost import XGBClassifier

    model = XGBClassifier()
    model.load_model(DIAB_MODEL_PATH)
    meta = json.load(open(DIAB_META_PATH))
    return model, meta


def yesno(label, key, default="No", help=None):
    return 1 if st.radio(label, ["No", "Yes"], index=["No", "Yes"].index(default),
                         horizontal=True, key=key, help=help) == "Yes" else 0


def diabetes_page():
    import xgboost as xgb

    header("Diabetes Risk Check")

    if not (os.path.exists(DIAB_MODEL_PATH) and os.path.exists(DIAB_META_PATH)):
        st.error("diabetes_xgb.json and diabetes_meta.json not found. Place them in the same folder as app.py.")
        return

    st.markdown('<h1 class="title">Diabetes Risk Check</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub">Answer a few health and lifestyle questions. The model estimates whether your answers '
        "look similar to people who have diabetes or pre-diabetes. This is a screening tool, not a diagnosis.</p>",
        unsafe_allow_html=True,
    )

    model, meta = load_diabetes()

    with st.form("diabetes_form"):
        with st.expander("1. About you", expanded=True):
            c1, c2 = st.columns(2)
            age_lbl = c1.selectbox("Age group", AGE_LABELS, index=5)
            sex_lbl = c2.radio("Sex", ["Female", "Male"], horizontal=True)
            c3, c4 = st.columns(2)
            height = c3.number_input("Height (cm)", 120.0, 220.0, 165.0, 1.0)
            weight = c4.number_input("Weight (kg)", 30.0, 200.0, 65.0, 1.0)

        with st.expander("2. Health conditions", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                highbp = yesno("High blood pressure", "bp")
                highchol = yesno("High cholesterol", "chol")
                cholcheck = yesno("Cholesterol checked in last 5 years", "cc", "Yes")
            with c2:
                stroke = yesno("Ever had a stroke", "stroke")
                heart = yesno("Heart disease or heart attack", "heart")
                diffwalk = yesno("Difficulty walking or climbing stairs", "walk")

        with st.expander("3. General health", expanded=True):
            gen_lbl = st.selectbox("How would you rate your general health?", GEN_LABELS, index=2)
            c1, c2 = st.columns(2)
            ment = c1.slider("Days of poor mental health (last 30 days)", 0, 30, 0)
            phys = c2.slider("Days of poor physical health (last 30 days)", 0, 30, 0)

        with st.expander("4. Lifestyle", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                smoker = yesno("Smoked 100+ cigarettes in your life", "smoke")
                physact = yesno("Physical activity in last 30 days (outside work)", "act", "Yes")
                alcohol = yesno("Heavy drinker (men over 14, women over 7 drinks a week)", "alc")
            with c2:
                fruits = yesno("Eat fruit at least once a day", "fruit", "Yes")
                veggies = yesno("Eat vegetables at least once a day", "veg", "Yes")

        with st.expander("5. Background", expanded=False):
            st.markdown(
                '<p class="small">The model was trained on US survey data, so these are asked in US terms. '
                "Pick the closest option.</p>",
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2)
            with c1:
                anyhc = yesno("Have any health coverage / insurance", "hc", "Yes")
                nodoc = yesno("Skipped a doctor visit because of cost", "nodoc")
            with c2:
                edu_lbl = st.selectbox("Education", EDU_LABELS, index=5)
                inc_lbl = st.selectbox("Yearly household income", INC_LABELS, index=5)

        submitted = st.form_submit_button("Check my risk", use_container_width=True)

    if not submitted:
        disclaimer()
        return

    bmi = round(weight / ((height / 100) ** 2), 1)
    values = {
        "HighBP": highbp, "HighChol": highchol, "CholCheck": cholcheck, "BMI": bmi,
        "Smoker": smoker, "Stroke": stroke, "HeartDiseaseorAttack": heart,
        "PhysActivity": physact, "Fruits": fruits, "Veggies": veggies,
        "HvyAlcoholConsump": alcohol, "AnyHealthcare": anyhc, "NoDocbcCost": nodoc,
        "GenHlth": GEN_LABELS.index(gen_lbl) + 1, "MentHlth": ment, "PhysHlth": phys,
        "DiffWalk": diffwalk, "Sex": 1 if sex_lbl == "Male" else 0,
        "Age": AGE_LABELS.index(age_lbl) + 1, "Education": EDU_LABELS.index(edu_lbl) + 1,
        "Income": INC_LABELS.index(inc_lbl) + 1,
    }
    row = pd.DataFrame([values])[meta["features"]].astype(float)

    score = float(model.predict_proba(row)[0, 1])
    thr = float(meta["threshold"])
    high = score >= thr

    contrib = model.get_booster().predict(xgb.DMatrix(row), pred_contribs=True)[0][:-1]
    contrib = pd.Series(contrib, index=meta["features"]).sort_values()
    up = contrib[contrib > 0].tail(3)[::-1]
    down = contrib[contrib < 0].head(2)

    if high:
        title, bg, edge = "Higher risk", "#FDECEC", "#D64545"
        msg = ("Your answers look similar to people with diabetes or pre-diabetes. "
               "Consider a blood sugar test (fasting glucose or HbA1c) and talk to a doctor.")
    else:
        title, bg, edge = "Lower risk", "#E8F6EF", "#2E9E6B"
        msg = ("Your answers look less similar to people with diabetes. This is not a clearance: "
               "the model misses about 1 in 5 people who do have diabetes.")

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown(
            f'<div class="result" style="background:{bg};border-color:{edge}">'
            f'<p class="lbl">Screening result</p><p class="val">{title}</p>'
            f'<span class="conf">Model risk score: {score:.2f} (threshold {thr:.2f})</span>'
            f'<p class="note">{msg}</p></div>',
            unsafe_allow_html=True,
        )
        fill = "#D64545" if high else "#2E9E6B"
        st.markdown(
            f'<div class="card"><h4>Risk score</h4>'
            f'<div class="gauge"><div class="gfill" style="width:{score*100:.1f}%;background:{fill}"></div>'
            f'<div class="mark" style="left:{thr*100:.1f}%"></div></div>'
            f'<div class="glabels"><span>0</span><span>threshold {thr:.2f}</span><span>1</span></div>'
            f'<p class="small" style="margin-top:10px">This is the model\'s own score, not the percentage chance '
            f"of having diabetes.</p></div>",
            unsafe_allow_html=True,
        )
    with right:
        up_html = "".join(f'<div class="factor">&#9650; {FRIENDLY[k]}</div>' for k in up.index) or "<p class='small'>None</p>"
        down_html = "".join(f'<div class="factor">&#9660; {FRIENDLY[k]}</div>' for k in down.index) or "<p class='small'>None</p>"
        st.markdown(
            f'<div class="card"><h4>What pushed your score up</h4>{up_html}</div>'
            f'<div class="card"><h4>What pulled it down</h4>{down_html}'
            f'<p class="small" style="margin-top:10px">Your BMI was calculated as {bmi}.</p></div>',
            unsafe_allow_html=True,
        )

    with st.expander("About the model and its limitations"):
        st.markdown(
            """
- **Data:** CDC BRFSS 2015 Diabetes Health Indicators (253,680 survey responses; 229,474 after removing duplicates).
- **Model:** XGBoost with class weights, threshold 0.5 chosen by cross-validation on training data only.
- **Test result (45,895 people):** ROC-AUC 0.82, recall 0.78, precision 0.32. Out of every 100 people with diabetes or pre-diabetes, about 78 are flagged; about 3 in 10 healthy people are also flagged.
- **Target:** the label means diabetes **or** pre-diabetes, not diabetes alone.
- **Limitations:** answers are self-reported, the data is from the US population, there are no blood test values, and the result is a screening hint, not a diagnosis.
"""
        )
    disclaimer()


# ================================================================ NAV
with st.sidebar:
    st.markdown(f'<div class="brand-side">{APP_NAME}</div>', unsafe_allow_html=True)
    st.markdown('<p class="small">AI-based disease detection</p>', unsafe_allow_html=True)
    st.markdown("---")
    module = st.radio(
        "Select test",
        ["Lung Cancer (PulmoAI, CT scan)", "Diabetes Risk (health survey)",
         "Heart Disease (coming soon)", "Kidney Disease (coming soon)"],
    )
    st.markdown("---")
    st.markdown(
        '<p class="small">PulmoAI: ResNet50, transfer learning<br>Diabetes: XGBoost on CDC BRFSS data</p>',
        unsafe_allow_html=True,
    )

if module.startswith("Lung"):
    lung_page()
elif module.startswith("Diabetes"):
    diabetes_page()
else:
    header("Coming soon")
    st.markdown('<h1 class="title">Coming soon</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub">This module is under development.</p>', unsafe_allow_html=True)