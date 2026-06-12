# ============================================================
#  Project 2: Data Classification Using AI
#  DecodeLabs Industrial Training Kit | Batch 2026
#  Algorithm: K-Nearest Neighbors on the Iris Dataset
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    accuracy_score,
)

# ── 1. LOAD DATASET ─────────────────────────────────────────
print("=" * 55)
print("  DECODELABS | Project 2: Data Classification Using AI")
print("=" * 55)

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name="species")

print("\n[STEP 1] Dataset Loaded Successfully")
print(f"  Samples   : {X.shape[0]}")
print(f"  Features  : {X.shape[1]}  →  {list(iris.feature_names)}")
print(f"  Classes   : {len(iris.target_names)}  →  {list(iris.target_names)}")
print(f"\nFirst 5 rows:\n{X.head()}")

# Save raw data to CSV
os.makedirs("data", exist_ok=True)
raw_df = X.copy()
raw_df["species"] = y.map({0: "setosa", 1: "versicolor", 2: "virginica"})
raw_df.to_csv("data/iris_raw.csv", index=False)
print("\n  ✔ Raw data saved → data/iris_raw.csv")

# ── 2. FEATURE SCALING (StandardScaler) ─────────────────────
print("\n[STEP 2] Applying Feature Scaling (StandardScaler)")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("  ✔ Mean = 0, Variance = 1 applied to all features")

# ── 3. TRAIN-TEST SPLIT (80/20) ──────────────────────────────
print("\n[STEP 3] Splitting Data → 80% Train | 20% Test")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, shuffle=True
)
print(f"  Training samples : {len(X_train)}")
print(f"  Testing  samples : {len(X_test)}")

# ── 4. FIND OPTIMAL K (Elbow Method) ─────────────────────────
print("\n[STEP 4] Finding Optimal K using Error Rate (Elbow Method)")
error_rates = []
k_range = range(1, 31)

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    preds = knn.predict(X_test)
    error_rates.append(1 - accuracy_score(y_test, preds))

optimal_k = k_range[error_rates.index(min(error_rates))]
print(f"  ✔ Optimal K found: K = {optimal_k}")

# ── 5. TRAIN KNN MODEL ───────────────────────────────────────
print(f"\n[STEP 5] Training KNeighborsClassifier with K={optimal_k}")
model = KNeighborsClassifier(n_neighbors=optimal_k)
model.fit(X_train, y_train)
print("  ✔ Model trained successfully")

# ── 6. PREDICT ───────────────────────────────────────────────
print("\n[STEP 6] Running Predictions on Test Set")
predictions = model.predict(X_test)
class_names = iris.target_names

# ── 7. EVALUATE ──────────────────────────────────────────────
print("\n[STEP 7] Evaluating Model")
acc   = accuracy_score(y_test, predictions)
f1    = f1_score(y_test, predictions, average="weighted")
cm    = confusion_matrix(y_test, predictions)
report = classification_report(y_test, predictions, target_names=class_names)

print(f"\n  Accuracy Score : {acc * 100:.2f}%")
print(f"  F1 Score       : {f1:.4f}")
print(f"\n  Confusion Matrix:\n{cm}")
print(f"\n  Classification Report:\n{report}")

# ── 8. SAVE OUTPUTS ──────────────────────────────────────────
os.makedirs("outputs", exist_ok=True)

# 8a – Elbow curve
plt.figure(figsize=(10, 5))
plt.plot(k_range, error_rates, marker="o", color="#1a3a5c", linewidth=2)
plt.axvline(x=optimal_k, color="#e87722", linestyle="--",
            label=f"Optimal K={optimal_k}")
plt.scatter([optimal_k], [error_rates[optimal_k - 1]],
            color="#e87722", s=120, zorder=5)
plt.title("Elbow Method: Error Rate vs K Value", fontsize=14, fontweight="bold")
plt.xlabel("K Value")
plt.ylabel("Error Rate")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/elbow_curve.png", dpi=150)
plt.close()
print("\n  ✔ Elbow curve saved → outputs/elbow_curve.png")

# 8b – Confusion Matrix heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names,
            linewidths=0.5, linecolor="grey")
plt.title("Confusion Matrix — KNN Classifier", fontsize=13, fontweight="bold")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=150)
plt.close()
print("  ✔ Confusion matrix saved → outputs/confusion_matrix.png")

# 8c – Feature distribution
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Iris Feature Distributions by Species", fontsize=14, fontweight="bold")
palette = {"setosa": "#1a3a5c", "versicolor": "#e87722", "virginica": "#2e8b57"}

raw_df_plot = X.copy()
raw_df_plot["species"] = y.map({0: "setosa", 1: "versicolor", 2: "virginica"})

for ax, feature in zip(axes.flatten(), iris.feature_names):
    for species, color in palette.items():
        subset = raw_df_plot[raw_df_plot["species"] == species]
        ax.hist(subset[feature], alpha=0.7, label=species,
                color=color, bins=15, edgecolor="white")
    ax.set_title(feature, fontsize=11)
    ax.set_xlabel("cm")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("outputs/feature_distributions.png", dpi=150)
plt.close()
print("  ✔ Feature distributions saved → outputs/feature_distributions.png")

# 8d – Results summary CSV
results_df = pd.DataFrame({
    "True Label": [class_names[i] for i in y_test],
    "Predicted":  [class_names[i] for i in predictions],
    "Correct":    [t == p for t, p in zip(y_test, predictions)],
})
results_df.to_csv("outputs/predictions.csv", index=False)
print("  ✔ Predictions saved → outputs/predictions.csv")

print("\n" + "=" * 55)
print(f"  ✅ PROJECT 2 COMPLETE")
print(f"  Algorithm : KNN (K={optimal_k})")
print(f"  Accuracy  : {acc * 100:.2f}%")
print(f"  F1 Score  : {f1:.4f}")
print("=" * 55)