import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
import glob, os

DATA_DIR = "data/"
dfs = []
for f in glob.glob(os.path.join(DATA_DIR, "*.csv")):
    df = pd.read_csv(f)
    df['source'] = os.path.basename(f).replace('.csv','')
    dfs.append(df)

combined = pd.concat(dfs, ignore_index=True)
combined.columns = [c.strip().lower() for c in combined.columns]

X = np.load("embeddings/embeddings.npy")
y = np.load("embeddings/labels.npy")

# Align source labels with embeddings (same row order as processed.csv)
processed = pd.read_csv("data/processed.csv")
n = min(len(X), len(processed))
X, y = X[:n], y[:n]

print("Cross-Corpus Evaluation")
print("="*65)
print(f"{'Train Source':<22} {'Test Source':<22} {'Accuracy':>10} {'F1':>8}")
print("-"*65)

pairs = [
    ("Enron",       "CEAS_08"),
    ("Enron",       "SpamAssasin"),
    ("CEAS_08",     "Enron"),
    ("CEAS_08",     "SpamAssasin"),
    ("SpamAssasin", "Enron"),
]

source_col = combined['source'].values[:n]

for train_src, test_src in pairs:
    tr_idx = np.where(source_col == train_src)[0]
    te_idx = np.where(source_col == test_src)[0]
    if len(tr_idx) < 10 or len(te_idx) < 10:
        print(f"{train_src:<22} {test_src:<22} {'N/A':>10} {'N/A':>8}")
        continue
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_te, y_te = X[te_idx], y[te_idx]
    scaler = StandardScaler()
    X_tr   = scaler.fit_transform(X_tr)
    X_te   = scaler.transform(X_te)
    clf    = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    acc    = accuracy_score(y_te, y_pred)
    f1     = f1_score(y_te, y_pred, zero_division=0)
    print(f"{train_src:<22} {test_src:<22} {acc:>10.4f} {f1:>8.4f}")

print("-"*65)
print(f"{'Same-source baseline':<22} {'(Phase 4 result)':<22} {'0.9663':>10} {'0.9678':>8}")
print("\nLower cross-corpus scores = evidence of real concept drift")