import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              classification_report, confusion_matrix,
                              ConfusionMatrixDisplay)
from sklearn.preprocessing import StandardScaler
import time, os

os.makedirs("models", exist_ok=True)

# ── Load embeddings ───────────────────────────────────────────
X = np.load("embeddings/embeddings.npy")
y = np.load("embeddings/labels.npy")
print(f"Loaded embeddings: {X.shape}, Labels: {y.shape}")

# ── Train/test split ──────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

# ── Scale (important for LR and SVM) ─────────────────────────
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── Define classifiers ────────────────────────────────────────
classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Linear SVM":          LinearSVC(dual=False, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
}

# ── Train, evaluate, and report ───────────────────────────────
results = {}
for name, clf in classifiers.items():
    print(f"\n{'─'*50}")
    print(f"Training: {name}")
    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred  = clf.predict(X_test)
    # Check if the classifier supports probabilities; if not, use the decision function
    if hasattr(clf, "predict_proba"):
        y_proba = clf.predict_proba(X_test)[:, 1]
    else:
        y_proba = clf.decision_function(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    results[name] = {"Accuracy": acc, "F1": f1, "AUC-ROC": auc, "Train Time": train_time}

    print(f"  Accuracy : {acc:.4f}")
    print(f"  F1 Score : {f1:.4f}")
    print(f"  AUC-ROC  : {auc:.4f}")
    print(f"  Train Time: {train_time:.2f}s")
    print(classification_report(y_test, y_pred, target_names=["Legitimate","Phishing"]))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Legitimate","Phishing"])
    disp.plot(cmap='Blues')
    plt.title(f'Confusion Matrix — {name}')
    plt.tight_layout()
    fname = name.lower().replace(' ', '_').replace('(','').replace(')','')
    plt.savefig(f'models/cm_{fname}.png')
    plt.close()
    print(f"  Saved confusion matrix → models/cm_{fname}.png")

# ── Summary table ─────────────────────────────────────────────
print(f"\n{'═'*60}")
print(f"{'Classifier':<25} {'Accuracy':>10} {'F1':>10} {'AUC-ROC':>10}")
print(f"{'─'*60}")
for name, r in results.items():
    print(f"{name:<25} {r['Accuracy']:>10.4f} {r['F1']:>10.4f} {r['AUC-ROC']:>10.4f}")