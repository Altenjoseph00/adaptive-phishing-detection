import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              classification_report, confusion_matrix,
                              ConfusionMatrixDisplay)
from sklearn.preprocessing import StandardScaler
import time, os

from url_features import build_url_feature_matrix

os.makedirs("models", exist_ok=True)

# ── Load DistilBERT embeddings ────────────────────────────────
print("Loading DistilBERT embeddings...")
X_bert = np.load("embeddings/embeddings.npy")   # (164940, 768)
y      = np.load("embeddings/labels.npy")

# ── Load URL features ─────────────────────────────────────────
print("Loading processed CSV for URL data...")
df = pd.read_csv("data/processed.csv")
X_url = build_url_feature_matrix(df['all_urls'])  # (164940, 15)

# ── Combine both feature sets ─────────────────────────────────
print(f"\nDistilBERT embeddings shape : {X_bert.shape}")
print(f"URL features shape          : {X_url.shape}")

X_combined = np.hstack([X_bert, X_url])           # (164940, 783)
print(f"Combined feature matrix     : {X_combined.shape}")

# ── Train/test split ──────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_combined, y, test_size=0.15, random_state=42, stratify=y
)

# ── Scale ─────────────────────────────────────────────────────
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── Train and evaluate ────────────────────────────────────────
print("\n" + "="*60)
print("RESULTS COMPARISON")
print("="*60)
print(f"\n{'Method':<30} {'Accuracy':>10} {'F1':>10} {'AUC-ROC':>10}")
print("-"*60)

# Previous results without URL features
print(f"{'LR  (text only)':<30} {'0.9656':>10} {'0.9671':>10} {'0.9941':>10}")
print(f"{'SVM (text only)':<30} {'0.9663':>10} {'0.9678':>10} {'0.9940':>10}")

# New results with URL features
classifiers = {
    "LR  (text + URL)": LogisticRegression(max_iter=1000, random_state=42),
    "SVM (text + URL)": LinearSVC(dual=False, random_state=42),
}

for name, clf in classifiers.items():
    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred = clf.predict(X_test)
    if hasattr(clf, "predict_proba"):
        y_proba = clf.predict_proba(X_test)[:, 1]
    else:
        y_proba = clf.decision_function(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"{name:<30} {acc:>10.4f} {f1:>10.4f} {auc:>10.4f}")
    print(f"  Train time: {train_time:.2f}s")
    print(classification_report(y_test, y_pred,
                                 target_names=["Legitimate","Phishing"]))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Legitimate","Phishing"])
    disp.plot(cmap='Blues')
    plt.title(f'Confusion Matrix — {name}')
    plt.tight_layout()
    fname = name.lower().replace(' ','_').replace('(','').replace(')','').replace('+','plus')
    plt.savefig(f'models/cm_{fname}.png')
    plt.close()
    print(f"  Saved → models/cm_{fname}.png")

# ── URL Feature Importance ────────────────────────────────────
print("\nURL Feature Importance (from LR coefficients):")
feature_names = [
    "URL count", "Avg length", "Max length",
    "Avg dots", "Avg hyphens", "@ symbols",
    "Digit ratio", "Avg subdomains", "Max subdomains",
    "Has IP URL", "HTTPS ratio", "Has non-HTTPS",
    "Suspicious words", "Avg path length", "Max path length"
]

lr_clf = classifiers["LR  (text + URL)"]
# URL feature coefficients are the last 15 dimensions
url_coefs = np.abs(lr_clf.coef_[0][-15:])

plt.figure(figsize=(10, 6))
plt.barh(feature_names, url_coefs, color='steelblue')
plt.xlabel('Absolute Coefficient (importance)')
plt.title('URL Feature Importance in Phishing Detection')
plt.tight_layout()
plt.savefig('models/url_feature_importance.png')
plt.close()
print("Saved → models/url_feature_importance.png")