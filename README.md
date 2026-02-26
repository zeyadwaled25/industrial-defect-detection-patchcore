# Industrial Defect Detection using PatchCore

An end-to-end industrial anomaly detection system using PatchCore-based feature extraction and memory bank modeling.

## Project Overview

This project implements a visual inspection system for detecting industrial defects using deep feature embeddings and nearest-neighbor anomaly scoring.

The system:

- Extracts deep features from normal samples
- Builds a memory bank of normal patterns
- Computes anomaly scores for test images
- Generates defect localization heatmaps

---

## Dataset

Industrial image dataset (Bottle category).

Normal images are used to build the memory bank.
Test images are evaluated for anomaly detection.

---

## Model Components

- Feature Extractor: Pretrained CNN backbone
- Memory Bank: Stores normal embeddings
- Projector: Dimensionality reduction for feature space
- Inference Pipeline: Computes anomaly score & visualization

---

## Tech Stack

- Python
- NumPy
- Scikit-learn
- TensorFlow / PyTorch
- OpenCV
- Matplotlib

---

## How to Run

1. Install dependencies:

```
pip install -r requirements.txt
```

2. Run the app:

```
python app.py
```

---

## Files Structure

```
├── app.py
├── requirements.txt
├── cv_v5_final.ipynb
├── docs/
├── bottle/
```

---

## Notes

Model weight files (.h5, .pkl) are excluded from the repository due to size limits.

If needed, they can be shared via Google Drive.

---

## Author

Zeyad Waled  
Machine Learning Engineer | AI Engineer
