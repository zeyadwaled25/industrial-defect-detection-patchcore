<h1 align="center">🏭 Industrial Defect Detection · PatchCore</h1>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white" alt="Python"/></a>
  <a href="https://www.tensorflow.org/"><img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow"/></a>
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit"/></a>
  <a href="https://opencv.org/"><img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV"/></a>
  <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn"/></a>
</p>

<p align="center">
  An end-to-end visual inspection system that detects and localizes industrial defects<br/>
  using <strong>PatchCore</strong> deep feature embeddings and nearest-neighbour anomaly scoring,<br/>
  served through an interactive <strong>Streamlit</strong> web application.
</p>

<p align="center">
  <img src="docs/pipeline_animation.svg" alt="PatchCore Pipeline Animation" width="880"/>
</p>

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Architecture](#-architecture)
- [Quick Start](#-quick-start)
- [App Interface](#-app-interface)
- [Project Structure](#-project-structure)
- [Model Components](#-model-components)
- [Tech Stack](#-tech-stack)
- [Notes](#-notes)
- [Author](#-author)

---

## 🔍 Project Overview

This project implements a **zero-shot industrial anomaly detection** pipeline inspired by the PatchCore method.

The system learns what *normal* looks like from a set of defect-free training images, then flags any deviation from that baseline as a potential defect — all without ever seeing a labelled defective sample.

**How it works:**

1. **Training phase** — CNN backbone extracts multi-scale patch features from normal images; features are stored in a memory bank.
2. **Inference phase** — A test image goes through the same pipeline; each patch is compared to the memory bank via k-nearest-neighbour search; high distances indicate anomalies.
3. **Localization** — Per-patch distances are reshaped into a spatial map, blurred, and overlaid on the original image as a heatmap.

---

## ✨ Key Features

| Feature | Details |
|---|---|
| 🧠 **Multi-scale features** | Concatenates feature maps from two CNN layers for richer representation |
| 🗄️ **Memory bank** | Stores only normal-sample embeddings — no defective samples needed |
| 📉 **Dimensionality reduction** | PCA projector compresses features before similarity search |
| 🔥 **Defect heatmap** | Jet-colormap spatial anomaly map overlaid on the input image |
| ⚙️ **Adjustable threshold** | Real-time slider (0.0 – 5.0) to tune sensitivity without restarting |
| 🎚️ **Heatmap opacity** | Blend level slider (0.1 – 1.0) for visual clarity |
| ⚡ **Cached models** | `@st.cache_resource` prevents repeated model loading between uploads |

---

## 🏗️ Architecture

```
                    ┌─────────────────────────────────────────────────────────┐
                    │                   Training Phase                        │
                    │                                                         │
                    │   Normal Images ──► CNN Backbone ──► Patch Features     │
                    │                                           │              │
                    │                                    PCA Projector        │
                    │                                           │              │
                    │                                    Memory Bank ◄────────┤
                    └─────────────────────────────────────────────────────────┘

                    ┌─────────────────────────────────────────────────────────┐
                    │                   Inference Phase                       │
                    │                                                         │
                    │   Test Image ──► Preprocess ──► CNN ──► Patches         │
                    │                                           │              │
                    │                                    PCA Projector        │
                    │                                           │              │
                    │                              k-NN → Distance Map        │
                    │                                           │              │
                    │                         Gaussian Blur + Heatmap         │
                    │                                           │              │
                    │                    ┌──────────────────────┤             │
                    │                    ▼                      ▼             │
                    │              ✅ Normal              ❌ Defect           │
                    └─────────────────────────────────────────────────────────┘
```

### Preprocessing Pipeline

```
Raw Image (any size)
      │
      ▼
 Resize to 256×256
      │
      ▼
 Convert to Grayscale
      │
      ▼
 GaussianBlur (5×5, σ=0)
      │
      ▼
 Histogram Equalization
      │
      ▼
 Normalise ÷ 255
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/zeyadwaled25/industrial-defect-detection-patchcore.git
cd industrial-defect-detection-patchcore
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add model weights

Place the following files in the project root (available on request via Google Drive):

```
patchcore_feature_extractor.h5   ← pretrained CNN backbone
patchcore_memory.pkl             ← memory bank (normal embeddings)
patchcore_projector.pkl          ← PCA projector
```

### 4. Launch the app

```bash
streamlit run app.py
```

Open the URL printed in the terminal (default: `http://localhost:8501`).

---

## 🖥️ App Interface

```
┌─────────────────────────────────────────────────────────────────┐
│  ⚙️ Settings (sidebar)           🏭 Industrial Defect Detection  │
│  ─────────────────               ──────────────────────────────  │
│  Anomaly Threshold  [━━●───]     📥 Input Image │ 📊 Result      │
│  Heatmap Opacity    [━●─────]                   │                │
│                                  [upload image] │ [Analyze btn]  │
│                                                 │                │
│                                  Original img   │ ✅ / ❌ Score  │
│                                                 │                │
│                                                 │ 📍Overlay tab  │
│                                                 │ 🌡️Heatmap tab  │
└─────────────────────────────────────────────────────────────────┘
```

**Workflow:**
1. Upload a `.jpg`, `.png`, or `.jpeg` product image using the file uploader.
2. Adjust the **Anomaly Threshold** slider to set sensitivity.
3. Click **🔍 Analyze Image** — the pipeline runs in ~1–2 seconds.
4. Switch between the **Overlay** tab (heatmap blended onto original) and **Heatmap** tab (pure anomaly score map with colorbar).

---

## 📁 Project Structure

```
industrial-defect-detection-patchcore/
│
├── app.py                          # Streamlit web application
├── cv_v5_final.ipynb               # Full training & evaluation notebook
├── requirements.txt                # Python dependencies
├── run.txt                         # Quick launch command
│
├── docs/
│   ├── pipeline_animation.svg      # Animated pipeline diagram (this README)
│   ├── Visual-Defect-Localization-in-Industrial-Images.pdf
│   ├── Visual-Defect-Localization-in-Industrial-Images.pptx
│   └── cv_v5_final_documentaion.pdf
│
└── bottle/                         # Dataset (not tracked in git)
    ├── train/good/
    └── test/...
```

> **Note:** Model weight files (`*.h5`, `*.pkl`) and the dataset are excluded from the repository via `.gitignore` due to size limits.

---

## ⚙️ Model Components

### Feature Extractor (`patchcore_feature_extractor.h5`)
- Pretrained CNN backbone with **two intermediate output layers**.
- Second feature map is upsampled to match the first via `tf.image.resize`.
- Both maps are concatenated along the channel axis → rich multi-scale descriptor.

### Memory Bank (`patchcore_memory.pkl`)
- `numpy` array of shape `(N_patches × D_reduced)`.
- Contains projected patch embeddings from **all normal training images**.
- At inference a `sklearn.neighbors.NearestNeighbors(n_neighbors=1)` index is built over it.

### Projector (`patchcore_projector.pkl`)
- Fitted `sklearn` PCA transformer that reduces high-dimensional patch features to a compact space before similarity search, improving speed and reducing noise.

### Anomaly Score
```
score = max(anomaly_map)           # worst-case patch distance
is_defect = score > threshold      # user-configurable
```

---

## 🛠️ Tech Stack

| Library | Role |
|---|---|
| ![Python](https://img.shields.io/badge/-Python-3776AB?logo=python&logoColor=white) | Core language |
| ![TensorFlow](https://img.shields.io/badge/-TensorFlow-FF6F00?logo=tensorflow&logoColor=white) | CNN feature extraction |
| ![scikit-learn](https://img.shields.io/badge/-scikit--learn-F7931E?logo=scikitlearn&logoColor=white) | NearestNeighbors, PCA projector |
| ![OpenCV](https://img.shields.io/badge/-OpenCV-5C3EE8?logo=opencv&logoColor=white) | Image I/O, colour maps, Gaussian blur |
| ![NumPy](https://img.shields.io/badge/-NumPy-013243?logo=numpy&logoColor=white) | Array operations |
| ![Matplotlib](https://img.shields.io/badge/-Matplotlib-11557C?logo=matplotlib&logoColor=white) | Heatmap colorbar figure |
| ![Streamlit](https://img.shields.io/badge/-Streamlit-FF4B4B?logo=streamlit&logoColor=white) | Interactive web UI |
| ![Joblib](https://img.shields.io/badge/-Joblib-grey) | Model serialisation (`.pkl`) |

---

## 📝 Notes

- Model weight files (`.h5`, `.pkl`) are **not** included due to GitHub's file-size limits.  
  They can be shared on request via **Google Drive**.
- The dataset used is the **MVTec AD Bottle** category (normal vs. defective bottles).
- Inference runs on CPU; GPU acceleration is optional and transparent via TensorFlow.

---

## 👤 Author

**Zeyad Waled**  
Machine Learning Engineer · AI Engineer

---

<p align="center">
  Made with ❤️ using PatchCore anomaly detection
</p>
