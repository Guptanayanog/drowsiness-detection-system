# 😴 Drowsiness Detection System — CNN + Streamlit

ML-based system that detects sleeping vs awake people in images and videos, predicts their age group, and alerts when drowsiness is detected.

---

## Features
- Detects **multiple people** in a single frame
- **Red box** → Sleeping / Drowsy person
- **Green box** → Awake person
- Predicts **age group** for each detected person
- **Popup alert** with sleeping count + person ages
- Streamlit UI with **image and video** support
- Frame-by-frame video preview
- Metrics dashboard tab

---

## Pipeline (Course-Aligned)

| Step | Script | Description |
|------|--------|-------------|
| 1 | `step1_download_dataset.py` | Download MRL Eye + UTKFace from Kaggle |
| 2 | `step2_data_analysis.py` | Class distribution, sample images, age analysis |
| 3 | `step3_preprocess.py` | Balance, augment, split both datasets |
| 4 | `step4_train.py` | Train Drowsiness CNN + Age CNN |
| 5 | `step5_evaluate.py` | Evaluate with confusion matrix, F1, accuracy |
| 6 | `streamlit run app.py` | Launch Streamlit GUI |

---

## Datasets Used

| Dataset | Purpose | Source | Images |
|---------|---------|--------|--------|
| **MRL Eye Dataset** | Drowsiness (eye open/closed) | [Kaggle](https://www.kaggle.com/datasets/prasadvpatil/mrl-dataset) | ~80,000 |
| **UTKFace** | Age group prediction | [Kaggle](https://www.kaggle.com/datasets/jangedoo/utkface-new) | ~20,000 |
| **Haar Cascades** | Face + Eye detection | Built into OpenCV | — |

---

## Setup

```bash
git clone https://github.com/<username>/drowsiness-detection.git
cd drowsiness-detection
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Kaggle API Key
1. kaggle.com → Settings → API → **Create New Token**
2. Place `kaggle.json` at `C:\Users\<you>\.kaggle\kaggle.json`

---

## Run Order

```bash
python step1_download_dataset.py
python step2_data_analysis.py
python step3_preprocess.py
python step4_train.py
python step5_evaluate.py
streamlit run app.py
```

---

## Model Architectures

**Drowsiness CNN** (Eye state → Open/Closed):
```
Input(24x24x1) → Conv32 → BN → Pool → Conv64 → BN → Pool → Conv128 → GAP → Dense(128) → Dense(2)
```

**Age CNN** (Face → 7 age groups):
```
Input(128x128x3) → Conv32x2 → Pool → Conv64x2 → Pool → Conv128 → GAP → Dense(256) → Dense(7)
```

**Face/Eye Detection**: Haar Cascade (built into OpenCV — no download needed)
