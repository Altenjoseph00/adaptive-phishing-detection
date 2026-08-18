import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
import os

os.makedirs("models/adversarial", exist_ok=True)

# ── Load original embeddings ──────────────────────────────
X_orig = np.load("embeddings/embeddings.npy")
y_orig = np.load("embeddings/labels.npy")

# ── Load adversarial embeddings ───────────────────────────
X_adv  = np.load("data/adversarial/adv_embeddings.npy")
y_adv  = np.ones(len(X_adv), dtype=int)

# ── Split original into train/test ────────────────────────
split  = int(len(X_orig) * 0.85)
X_train_orig, X_test = X_orig[:split], X_orig[split:]
y_train_orig, y_test = y_orig[:split], y_orig[split:]

# ── Baseline: trained on original only ───────────────────
scaler   = StandardScaler()
X_tr_s   = scaler.fit_transform(X_train_orig)
X_te_s   = scaler.transform(X_test)
X_adv_s  = scaler.transform(X_adv)

clf_base = LogisticRegression(max_iter=1000, random_state=42)
clf_base.fit(X_tr_s, y_train_orig)

f1_orig_test = f1_score(y_test, clf_base.predict(X_te_s))
f1_adv_base  = f1_score(y_adv,  clf_base.predict(X_adv_s))

print(f"BEFORE adversarial defence training:")
print(f"  F1 on normal test set  : {f1_orig_test:.4f}")
print(f"  F1 on adversarial set  : {f1_adv_base:.4f}")
print(f"  Adversarial drop       : {f1_orig_test - f1_adv_base:.4f}")

# ── Defence: augment training with adversarial examples ──
adv_split   = int(len(X_adv) * 0.80)
X_adv_train = X_adv[:adv_split]
y_adv_train = y_adv[:adv_split]
X_adv_test  = X_adv[adv_split:]
y_adv_test  = y_adv[adv_split:]

X_aug = np.vstack([X_train_orig, X_adv_train])
y_aug = np.concatenate([y_train_orig, y_adv_train])

X_aug_s = scaler.fit_transform(X_aug)
X_te_s2 = scaler.transform(X_test)
X_adv_te_s = scaler.transform(X_adv_test)

clf_robust = LogisticRegression(max_iter=1000, random_state=42)
clf_robust.fit(X_aug_s, y_aug)

f1_robust_test = f1_score(y_test,     clf_robust.predict(X_te_s2))
f1_robust_adv  = f1_score(y_adv_test, clf_robust.predict(X_adv_te_s))

print(f"\nAFTER adversarial defence training:")
print(f"  F1 on normal test set  : {f1_robust_test:.4f}")
print(f"  F1 on adversarial set  : {f1_robust_adv:.4f}")
print(f"  Robustness improvement : +{f1_robust_adv - f1_adv_base:.4f}")

print(f"\n{'='*55}")
print(f"ADVERSARIAL DEFENCE SUMMARY")
print(f"{'='*55}")
print(f"{'Metric':<35} {'Before':>8} {'After':>8}")
print(f"{'-'*55}")
print(f"{'F1 on normal emails':<35} {f1_orig_test:>8.4f} {f1_robust_test:>8.4f}")
print(f"{'F1 on adversarial emails':<35} {f1_adv_base:>8.4f} {f1_robust_adv:>8.4f}")
print(f"{'Adversarial robustness gain':<35} {'':>8} {f1_robust_adv-f1_adv_base:>+8.4f}")