import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

# ── Load embeddings ───────────────────────────────────────────
X = np.load("embeddings/embeddings.npy")
y = np.load("embeddings/labels.npy")

# ── Simulate concept drift by time split ─────────────────────
# First 60% = "old" data (Enron-style), Last 40% = "new" data (CEAS/SpamAssassin)
split1 = int(len(X) * 0.60)
split2 = int(len(X) * 0.75)

X_old, y_old = X[:split1],        y[:split1]
X_new, y_new = X[split1:split2],  y[split1:split2]
X_drift, y_drift = X[split2:],    y[split2:]

scaler = StandardScaler()
X_old_s   = scaler.fit_transform(X_old)
X_new_s   = scaler.transform(X_new)
X_drift_s = scaler.transform(X_drift)

# ── Step 1: Train on old data only ───────────────────────────
clf = LinearSVC(dual=False, random_state=42)
clf.fit(X_old_s, y_old)

f1_before = f1_score(y_drift, clf.predict(X_drift_s))
print(f"F1 on drifted data (before retraining): {f1_before:.4f}")

# ── Step 2: Detect drift — F1 drops below threshold ──────────
THRESHOLD = 0.92
if f1_before < THRESHOLD:
    print(f"\nDrift detected! F1 {f1_before:.4f} < threshold {THRESHOLD}")
    print("Triggering adaptive retraining...")

    # Incorporate new labelled data
    X_retrain = np.vstack([X_old_s, X_new_s])
    y_retrain = np.concatenate([y_old, y_new])

    clf.fit(X_retrain, y_retrain)
    f1_after = f1_score(y_drift, clf.predict(X_drift_s))
    print(f"F1 on drifted data (after retraining):  {f1_after:.4f}")
    print(f"Recovery gain: +{(f1_after - f1_before):.4f}")
else:
    print("No drift detected. Model performance is stable.")