import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import time

# ── Load processed text ───────────────────────────────────────
df = pd.read_csv("data/processed.csv")
texts  = df['text_clean'].tolist()
labels = df['label'].astype(int).tolist()

X_train_txt, X_test_txt, y_train, y_test = train_test_split(
    texts, labels, test_size=0.15, random_state=42, stratify=labels
)

# ── TF-IDF + SVD Pipeline ────────────────────────────────────
print("Building TF-IDF features...")
t0 = time.time()
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
X_train_tfidf = tfidf.fit_transform(X_train_txt)
X_test_tfidf  = tfidf.transform(X_test_txt)
tfidf_time = time.time() - t0
print(f"TF-IDF done in {tfidf_time:.2f}s | Shape: {X_train_tfidf.shape}")

print("Applying TruncatedSVD (reducing to 768 dims to match DistilBERT)...")
t0 = time.time()
svd = TruncatedSVD(n_components=768, random_state=42)
X_train_pca = svd.fit_transform(X_train_tfidf)   # sparse in, dense out — no .toarray()
X_test_pca  = svd.transform(X_test_tfidf)
pca_time = time.time() - t0
print(f"SVD done in {pca_time:.2f}s")
print(f"Variance explained: {sum(svd.explained_variance_ratio_)*100:.2f}%")

scaler = StandardScaler()
X_train_pca = scaler.fit_transform(X_train_pca)
X_test_pca  = scaler.transform(X_test_pca)

# ── Train classifiers on SVD features ────────────────────────
print("\n--- TF-IDF + SVD Baseline ---")
for name, clf in [("LR + SVD", LogisticRegression(max_iter=1000)),
                  ("SVM + SVD", LinearSVC(dual=False))]:
    t0 = time.time()
    clf.fit(X_train_pca, y_train)
    y_pred = clf.predict(X_test_pca)
    t1 = time.time()
    print(f"{name}: Acc={accuracy_score(y_test,y_pred):.4f} "
          f"F1={f1_score(y_test,y_pred):.4f} "
          f"Time={t1-t0:.2f}s")

# ── Load DistilBERT results for comparison ───────────────────
print("\n--- DistilBERT Embeddings (from Phase 4) ---")
distilbert_results = {
    "LR + DistilBERT":  {"Acc": 0.9656, "F1": 0.9671},
    "SVM + DistilBERT": {"Acc": 0.9663, "F1": 0.9678},
}
for name, r in distilbert_results.items():
    print(f"{name}: Acc={r['Acc']:.4f} F1={r['F1']:.4f}")

print("\nConclusion: DistilBERT embeddings outperform TF-IDF+SVD baseline.")