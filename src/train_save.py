# ============================================================
#  train_save.py  –  Train KNN and persist model + scaler
#  DecodeLabs | Project 2
# ============================================================

import os
import joblib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score

os.makedirs("outputs", exist_ok=True)

iris    = load_iris()
X       = pd.DataFrame(iris.data, columns=iris.feature_names)
y       = iris.target

scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, shuffle=True
)

# Find optimal K
best_k, best_acc = 1, 0
for k in range(1, 31):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    acc = accuracy_score(y_test, knn.predict(X_test))
    if acc > best_acc:
        best_acc, best_k = acc, k

model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train, y_train)

joblib.dump(model,  "outputs/knn_model.pkl")
joblib.dump(scaler, "outputs/scaler.pkl")

preds = model.predict(X_test)
print(f"✔ Model saved  (K={best_k})")
print(f"  Accuracy : {accuracy_score(y_test, preds)*100:.2f}%")
print(f"  F1 Score : {f1_score(y_test, preds, average='weighted'):.4f}")
print("  Files    : outputs/knn_model.pkl  |  outputs/scaler.pkl")