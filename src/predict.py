# ============================================================
#  predict.py  –  Run predictions on new / custom samples
#  DecodeLabs | Project 2
# ============================================================

import numpy as np
import joblib
from sklearn.datasets import load_iris

# Load saved model & scaler
try:
    model  = joblib.load("outputs/knn_model.pkl")
    scaler = joblib.load("outputs/scaler.pkl")
    iris   = load_iris()
    print("✔ Model and scaler loaded.")
except FileNotFoundError:
    print("❌ Model not found. Run  python src/train_save.py  first.")
    exit()

# ── Custom sample: [sepal_length, sepal_width, petal_length, petal_width]
sample = np.array([[5.1, 3.5, 1.4, 0.2]])   # Expected → setosa

sample_scaled = scaler.transform(sample)
prediction    = model.predict(sample_scaled)
probability   = model.predict_proba(sample_scaled)

print("\n── New Sample Prediction ──────────────────────────")
print(f"  Input    : {sample.tolist()}")
print(f"  Predicted: {iris.target_names[prediction[0]].upper()}")
print(f"  Confidence:")
for name, prob in zip(iris.target_names, probability[0]):
    bar = "█" * int(prob * 30)
    print(f"    {name:<12} {prob*100:5.1f}%  {bar}")
print("───────────────────────────────────────────────────")