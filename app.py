"""
app.py — Drowsiness Detection System (Streamlit UI)
----------------------------------------------------
Full Streamlit application with:
  • Image upload → detect faces → classify awake/sleeping → predict age
  • Video upload → real-time frame detection
  • RED box for sleeping, GREEN box for awake
  • Popup alert with sleeping count + ages
  • Metrics dashboard tab

Run:
    streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
import time
import tempfile
from pathlib import Path
import matplotlib.pyplot as plt

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "Drowsiness Detection System",
    page_icon   = "😴",
    layout      = "wide",
    initial_sidebar_state = "expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f1117; }
    h1, h2, h3 { color: #e8e8f0 !important; }

    .alert-box {
        background: #2d0a0a;
        border: 2px solid #cc2222;
        border-radius: 10px;
        padding: 16px 20px;
        margin: 12px 0;
    }
    .alert-title {
        color: #ff5555;
        font-size: 18px;
        font-weight: bold;
        margin-bottom: 6px;
    }
    .alert-body {
        color: #ffaaaa;
        font-size: 14px;
        line-height: 1.6;
    }
    .safe-box {
        background: #0a2d0a;
        border: 2px solid #22aa44;
        border-radius: 10px;
        padding: 16px 20px;
        margin: 12px 0;
    }
    .safe-title {
        color: #44ee77;
        font-size: 18px;
        font-weight: bold;
    }
    .person-card {
        background: #1a1a2e;
        border: 0.5px solid #333355;
        border-radius: 8px;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 13px;
    }
    .sleeping-card {
        border-left: 4px solid #cc2222;
    }
    .awake-card {
        border-left: 4px solid #22aa44;
    }
</style>
""", unsafe_allow_html=True)

import config
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_models():
    from tensorflow.keras.models import load_model

    drowsy_model = None
    age_model    = None
    eye_classes  = None
    age_classes  = None

    if Path(config.DROWSY_MODEL_PATH).exists():
        drowsy_model = load_model(config.DROWSY_MODEL_PATH)

    if Path(config.AGE_MODEL_PATH).exists():
        age_model = load_model(config.AGE_MODEL_PATH)

    if Path("models/eye_class_indices.npy").exists():
        eye_classes = np.load("models/eye_class_indices.npy", allow_pickle=True).item()

    if Path("models/age_class_indices.npy").exists():
        age_classes = np.load("models/age_class_indices.npy", allow_pickle=True).item()

    return drowsy_model, age_model, eye_classes, age_classes


@st.cache_resource
def load_cascades():
    face_cascade = cv2.CascadeClassifier(config.FACE_CASCADE_PATH)
    eye_cascade  = cv2.CascadeClassifier(config.EYE_CASCADE_PATH)
    return face_cascade, eye_cascade

# ─────────────────────────────────────────────────────────────────────────────
# DETECTION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def predict_eye_state(drowsy_model, eye_roi_gray, eye_classes):
    """Predict if eye is open or closed."""
    eye = cv2.resize(eye_roi_gray, config.EYE_IMG_SIZE)
    eye = eye.astype("float32") / 255.0
    eye = np.expand_dims(eye, axis=(0, -1))  # (1, 24, 24, 1)
    pred = drowsy_model.predict(eye, verbose=0)[0]

    # Determine class index for "Closed"
    closed_idx = 0
    if eye_classes:
        closed_idx = eye_classes.get("Closed", eye_classes.get("closed", 0))

    closed_conf = float(pred[closed_idx])
    is_closed   = closed_conf >= config.EYE_CONF_THRESH
    return is_closed, closed_conf


def predict_age(age_model, face_roi_rgb, age_classes):
    """Predict age group from face crop."""
    face = cv2.resize(face_roi_rgb, config.FACE_IMG_SIZE)
    face = face.astype("float32") / 255.0
    face = np.expand_dims(face, axis=0)
    pred = age_model.predict(face, verbose=0)[0]
    idx  = int(np.argmax(pred))

    if age_classes:
        idx_to_label = {v: k for k, v in age_classes.items()}
        label = idx_to_label.get(idx, config.AGE_LABELS[min(idx, len(config.AGE_LABELS)-1)])
    else:
        label = config.AGE_LABELS[min(idx, len(config.AGE_LABELS)-1)]

    return label, float(pred[idx])


def detect_frame(frame, drowsy_model, age_model, eye_classes, age_classes,
                 face_cascade, eye_cascade):
    """
    Process one frame — detect all faces, classify each person.
    Returns annotated frame + list of person results.
    """
    annotated = frame.copy()
    gray      = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    results   = []

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor  = config.FACE_SCALE,
        minNeighbors = config.FACE_NEIGHBORS,
        minSize      = (60, 60)
    )

    for i, (fx, fy, fw, fh) in enumerate(faces):
        face_gray = gray[fy:fy+fh, fx:fx+fw]
        face_rgb  = frame[fy:fy+fh, fx:fx+fw]

        # ── Eye detection for drowsiness ──────────────────────────────────────
        is_sleeping   = False
        sleep_conf    = 0.0

        if drowsy_model is not None:
            eyes = eye_cascade.detectMultiScale(
                face_gray,
                scaleFactor  = config.EYE_SCALE,
                minNeighbors = config.EYE_NEIGHBORS,
                minSize      = (15, 15)
            )

            if len(eyes) == 0:
                # No eyes detected → likely sleeping / eyes closed
                is_sleeping = True
                sleep_conf  = 0.85
            else:
                closed_votes = 0
                for (ex, ey, ew, eh) in eyes[:2]:
                    eye_roi = face_gray[ey:ey+eh, ex:ex+ew]
                    closed, conf = predict_eye_state(drowsy_model, eye_roi, eye_classes)
                    if closed:
                        closed_votes += 1
                        sleep_conf    = max(sleep_conf, conf)

                is_sleeping = closed_votes >= 1
        else:
            # Fallback: no model — flag as unknown
            is_sleeping = False

        # ── Age prediction ────────────────────────────────────────────────────
        age_label = "Unknown"
        age_conf  = 0.0
        if age_model is not None and face_rgb.size > 0:
            face_rgb_resized = cv2.cvtColor(face_rgb, cv2.COLOR_BGR2RGB)
            age_label, age_conf = predict_age(age_model, face_rgb_resized, age_classes)

        # ── Draw bounding box ─────────────────────────────────────────────────
        color  = config.COLOR_SLEEPING if is_sleeping else config.COLOR_AWAKE
        status = "SLEEPING" if is_sleeping else "AWAKE"
        label  = f"P{i+1}: {status} | Age: {age_label}"

        # Box
        thickness = 3 if is_sleeping else 2
        cv2.rectangle(annotated, (fx, fy), (fx+fw, fy+fh), color, thickness)

        # Label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(annotated, (fx, fy-th-14), (fx+tw+10, fy), color, -1)
        cv2.putText(annotated, label, (fx+5, fy-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)

        # Sleep icon overlay
        if is_sleeping:
            cv2.putText(annotated, "ZZZ", (fx+fw-50, fy+30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 180), 2, cv2.LINE_AA)

        results.append({
            "person_id"  : i + 1,
            "is_sleeping": is_sleeping,
            "status"     : status,
            "age_label"  : age_label,
            "age_conf"   : age_conf,
            "sleep_conf" : sleep_conf,
            "bbox"       : (fx, fy, fw, fh)
        })

    # ── HUD overlay ───────────────────────────────────────────────────────────
    total    = len(results)
    sleeping = sum(1 for r in results if r["is_sleeping"])
    hud      = [
        f"People   : {total}",
        f"Sleeping : {sleeping}",
        f"Awake    : {total - sleeping}"
    ]
    for j, line in enumerate(hud):
        clr = (80, 80, 255) if "Sleeping" in line and sleeping > 0 else (255,255,255)
        overlay = annotated.copy()
        cv2.rectangle(overlay, (8, 8+j*24), (210, 30+j*24), (20,20,20), -1)
        cv2.addWeighted(overlay, 0.6, annotated, 0.4, 0, annotated)
        cv2.putText(annotated, line, (14, 26+j*24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, clr, 1, cv2.LINE_AA)

    return annotated, results


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 😴 Drowsiness Detector")
    st.markdown("---")
    conf_thresh = st.slider("Eye-Close Confidence", 0.3, 0.95, 0.60, 0.05)
    config.EYE_CONF_THRESH = conf_thresh

    st.markdown("---")
    st.markdown("**Legend**")
    st.markdown("🔴 **Red box**  → Sleeping / Drowsy")
    st.markdown("🟢 **Green box** → Awake")

    st.markdown("---")
    st.markdown("**Age Groups**")
    for label in config.AGE_LABELS:
        st.markdown(f"• {label}")

    st.markdown("---")
    st.markdown("**Datasets**")
    st.markdown("[MRL Eye Dataset (Kaggle)](https://www.kaggle.com/datasets/prasadvpatil/mrl-dataset)")
    st.markdown("[UTKFace Dataset (Kaggle)](https://www.kaggle.com/datasets/jangedoo/utkface-new)")


# ─────────────────────────────────────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────────────────────────────────────

drowsy_model, age_model, eye_classes, age_classes = load_models()
face_cascade, eye_cascade = load_cascades()

st.title("😴 Drowsiness Detection System")
st.markdown("Detects sleeping vs awake people in vehicles • **Red** = Sleeping • **Green** = Awake")

if drowsy_model is None:
    st.error("⚠️ Models not found! Please run `python step4_train.py` first.")

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(["📷 Image Detection", "🎥 Video Detection", "📊 Model Metrics"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — IMAGE DETECTION
# ══════════════════════════════════════════════════════════════════════════════

with tab1:
    st.subheader("Upload an Image")
    uploaded = st.file_uploader("Choose an image",
                                type=["jpg","jpeg","png","bmp","webp"],
                                key="img_up")

    if uploaded:
        file_bytes = np.frombuffer(uploaded.read(), np.uint8)
        frame      = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Original Image**")
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_column_width=True)

        with st.spinner("Detecting people …"):
            t0 = time.time()
            annotated, results = detect_frame(
                frame, drowsy_model, age_model,
                eye_classes, age_classes,
                face_cascade, eye_cascade
            )
            elapsed = time.time() - t0

        with col2:
            st.markdown("**Detection Result**")
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_column_width=True)

        # ── Stats ─────────────────────────────────────────────────────────────
        total    = len(results)
        sleeping = [r for r in results if r["is_sleeping"]]
        awake    = [r for r in results if not r["is_sleeping"]]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total People",   total)
        m2.metric("Sleeping 😴",    len(sleeping))
        m3.metric("Awake 👁",       len(awake))
        m4.metric("Inference Time", f"{elapsed*1000:.0f} ms")

        # ── POPUP ALERT ───────────────────────────────────────────────────────
        if sleeping:
            ages_str = ", ".join([f"P{r['person_id']} ({r['age_label']})"
                                   for r in sleeping])
            st.markdown(f"""
            <div class="alert-box">
                <div class="alert-title">⚠️ DROWSINESS ALERT — {len(sleeping)} Person(s) Sleeping!</div>
                <div class="alert-body">
                    <b>Sleeping detected:</b> {ages_str}<br>
                    Immediate attention required! Driver may be falling asleep.
                </div>
            </div>
            """, unsafe_allow_html=True)
        elif total > 0:
            st.markdown("""
            <div class="safe-box">
                <div class="safe-title">✅ All Clear — Everyone is Awake</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("No faces detected in this image.")

        # ── Per-person cards ──────────────────────────────────────────────────
        if results:
            st.markdown("---")
            st.markdown("**Person-by-Person Results**")
            for r in results:
                card_cls = "sleeping-card" if r["is_sleeping"] else "awake-card"
                icon     = "😴" if r["is_sleeping"] else "👁"
                st.markdown(f"""
                <div class="person-card {card_cls}">
                    {icon} <b>Person {r['person_id']}</b> &nbsp;|&nbsp;
                    Status: <b>{r['status']}</b> &nbsp;|&nbsp;
                    Age group: <b>{r['age_label']}</b> &nbsp;|&nbsp;
                    Confidence: {r['sleep_conf']:.0%}
                </div>
                """, unsafe_allow_html=True)

            # Save option
            st.markdown("---")
            if st.button("💾 Save Result Image"):
                os.makedirs(config.OUTPUT_DIR, exist_ok=True)
                from datetime import datetime
                ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = f"{config.OUTPUT_DIR}/detected_{ts}.jpg"
                cv2.imwrite(path, annotated)
                st.success(f"Saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — VIDEO DETECTION
# ══════════════════════════════════════════════════════════════════════════════

with tab2:
    st.subheader("Upload a Video")
    vid_file = st.file_uploader("Choose a video",
                                type=["mp4","avi","mov","mkv"],
                                key="vid_up")

    if vid_file:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(vid_file.read())
        tfile.close()

        # Preview first frame
        cap0 = cv2.VideoCapture(tfile.name)
        ret0, first_frame = cap0.read()
        cap0.release()

        col_prev, col_info = st.columns([3, 1])
        if ret0:
            col_prev.markdown("**Preview (first frame)**")
            col_prev.image(cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB),
                           use_column_width=True)

        start_btn = col_info.button("▶ Start Detection")
        stop_btn  = col_info.button("⏹ Stop")

        if start_btn:
            frame_placeholder = st.empty()
            alert_placeholder = st.empty()
            stats_placeholder = st.empty()

            cap = cv2.VideoCapture(tfile.name)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25

            frame_idx       = 0
            skip            = 3
            session_sleeping= set()
            alerted         = False

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                if frame_idx % skip != 0:
                    continue

                annotated, results = detect_frame(
                    frame, drowsy_model, age_model,
                    eye_classes, age_classes,
                    face_cascade, eye_cascade
                )

                frame_placeholder.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    use_column_width=True
                )

                sleeping = [r for r in results if r["is_sleeping"]]
                for r in sleeping:
                    session_sleeping.add((r["person_id"], r["age_label"]))

                if sleeping and not alerted:
                    alerted = True
                    ages_str = ", ".join([f"P{r['person_id']} ({r['age_label']})"
                                          for r in sleeping])
                    alert_placeholder.error(
                        f"⚠️ SLEEPING DETECTED: {len(sleeping)} person(s) — {ages_str}"
                    )

                stats_placeholder.markdown(
                    f"Frame {frame_idx} | People: {len(results)} | "
                    f"Sleeping: {len(sleeping)} | Awake: {len(results)-len(sleeping)}"
                )
                time.sleep(max(0, 1.0/fps - 0.01))

            cap.release()
            os.unlink(tfile.name)

            st.markdown("---")
            st.markdown("**Session Summary**")
            if session_sleeping:
                st.error(f"⚠️ {len(session_sleeping)} sleeping person(s) detected in this video.")
            else:
                st.success("✅ No sleeping detected throughout the video.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL METRICS
# ══════════════════════════════════════════════════════════════════════════════

with tab3:
    st.subheader("Model Performance Metrics")

    plots = {
        "Drowsiness Model — Training History"   : "models/drowsiness_training.png",
        "Age Model — Training History"           : "models/age_training.png",
        "Drowsiness Model — Confusion Matrix"   : "models/drowsiness_confusion_matrix.png",
        "Age Model — Per-Class Accuracy"        : "models/age_per_class_accuracy.png",
        "Eye Class Distribution"                : "models/eye_class_distribution.png",
        "Age Distribution (UTKFace)"            : "models/age_distribution.png",
    }

    any_found = False
    for title, path in plots.items():
        if Path(path).exists():
            any_found = True
            st.markdown(f"**{title}**")
            st.image(path, use_column_width=True)
            st.markdown("---")

    if not any_found:
        st.info("""
No metrics available yet. Run all steps first:
```
python step2_data_analysis.py
python step3_preprocess.py
python step4_train.py
python step5_evaluate.py
```
        """)

    # Metrics cards
    for eval_file, label in [("models/drowsiness_eval.npy", "Drowsiness Model"),
                              ("models/age_eval.npy", "Age Model")]:
        if Path(eval_file).exists():
            m = np.load(eval_file, allow_pickle=True).item()
            st.markdown(f"**{label} — Test Set Metrics**")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy",  f"{m['accuracy']*100:.1f}%")
            c2.metric("Precision", f"{m['precision']*100:.1f}%")
            c3.metric("Recall",    f"{m['recall']*100:.1f}%")
            c4.metric("F1-Score",  f"{m['f1']*100:.1f}%")
            st.markdown("---")
