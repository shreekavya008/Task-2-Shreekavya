# Data Classification Using AI
> **DecodeLabs Industrial Training Kit | Batch 2026**

A supervised machine learning project that classifies Iris flower species using the **K-Nearest Neighbors (KNN)** algorithm.

---

## Project Structure

```
iris-knn-classifier/
├── data/
│   └── iris_raw.csv            ← Auto-generated on first run
├── notebooks/
│   └── iris_knn_notebook.ipynb ← Interactive Jupyter notebook
├── outputs/
│   ├── confusion_matrix.png    ← Auto-generated
│   ├── elbow_curve.png         ← Auto-generated
│   ├── feature_distributions.png
│   ├── predictions.csv
│   ├── knn_model.pkl           ← Saved after train_save.py
│   └── scaler.pkl
├── src/
│   ├── train.py                ← Main training + evaluation script
│   ├── train_save.py           ← Train + save model to disk
│   └── predict.py              ← Predict on new samples
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Pipeline (IPO Framework)

| Stage | Details |
|-------|---------|
| **Input** | Iris dataset (150 samples, 4 features, 3 classes) |
| **Process** | StandardScaler → 80/20 Split → KNN (Optimal K via Elbow) |
| **Output** | Confusion Matrix, F1 Score, Prediction CSV |

---

## How to Run

### 1. Clone the repository
```bash
git clone https://github.com/shreekavya008/iris-knn-classifier.git
cd iris-knn-classifier
```

### 2. Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the main training script
```bash
python src/train.py
```

### 5. Save model to disk (for predictions)
```bash
python src/train_save.py
python src/predict.py
```


---

## Results

| Metric | Value |
|--------|-------|
| Algorithm | K-Nearest Neighbors |
| Dataset | Iris (sklearn built-in) |
| Train/Test Split | 80% / 20% |
| Scaler | StandardScaler |
| Accuracy | ~86% |
| F1 Score (weighted) | ~0.97 |

---

## Author

**Shreekavya** | B.E. CSE (AI & ML) | Kalaignar Karunanidhi Institute of Technology  
DecodeLabs Industrial Internship | Batch 2026