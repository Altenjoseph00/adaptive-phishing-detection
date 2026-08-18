import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
import os

os.makedirs("models/active_learning", exist_ok=True)

X = np.load("embeddings/embeddings.npy")
y = np.load("embeddings/labels.npy")

split1 = int(len(X) * 0.60)
split2 = int(len(X) * 0.75)

X_old,   y_old   = X[:split1],       y[:split1]
X_pool,  y_pool  = X[split1:split2], y[split1:split2]
X_drift, y_drift = X[split2:],       y[split2:]

scaler    = StandardScaler()
X_old_s   = scaler.fit_transform(X_old)
X_pool_s  = scaler.transform(X_pool)
X_drift_s = scaler.transform(X_drift)

# Baseline — train on old only
clf_base = LogisticRegression(max_iter=1000, random_state=42)
clf_base.fit(X_old_s, y_old)
f1_base  = f1_score(y_drift, clf_base.predict(X_drift_s))
print(f"F1 baseline (no retrain): {f1_base:.4f}")

# Passive — retrain on ALL new data
clf_passive  = LogisticRegression(max_iter=1000, random_state=42)
X_pass = np.vstack([X_old_s, X_pool_s])
y_pass = np.concatenate([y_old, y_pool])
clf_passive.fit(X_pass, y_pass)
f1_passive = f1_score(y_drift, clf_passive.predict(X_drift_s))
print(f"F1 passive retrain (all {len(X_pool)} emails): {f1_passive:.4f}")

# Active Learning — uncertainty sampling at different budgets
budgets     = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.00]
f1_active   = []
labels_used = []

probs       = clf_base.predict_proba(X_pool_s)[:, 1]
uncertainty = np.abs(probs - 0.5)
sorted_idx  = np.argsort(uncertainty)  # most uncertain first

print(f"\nActive Learning Results:")
print(f"{'Budget':<12} {'Labels Used':<15} {'F1 Score':<12} {'vs Passive'}")
print("-"*55)

for budget in budgets:
    n_select   = max(1, int(len(X_pool) * budget))
    sel_idx    = sorted_idx[:n_select]

    clf_active = LogisticRegression(max_iter=1000, random_state=42)
    X_act = np.vstack([X_old_s, X_pool_s[sel_idx]])
    y_act = np.concatenate([y_old, y_pool[sel_idx]])
    clf_active.fit(X_act, y_act)

    f1 = f1_score(y_drift, clf_active.predict(X_drift_s))
    f1_active.append(f1)
    labels_used.append(n_select)

    vs = f1 - f1_passive
    print(f"{budget*100:>5.0f}%{'':<7} {n_select:<15} {f1:<12.4f} {vs:+.4f}")

# ── Plot: Active vs Passive ───────────────────────────────
plt.figure(figsize=(10,6))
plt.axhline(f1_passive, color='tomato',    linewidth=2,
            linestyle='--', label=f'Passive retrain (F1={f1_passive:.4f})')
plt.axhline(f1_base,    color='gray',      linewidth=1.5,
            linestyle=':',  label=f'No retrain baseline (F1={f1_base:.4f})')
plt.plot([b*100 for b in budgets], f1_active,
         color='steelblue', linewidth=2, marker='o', markersize=8,
         label='Active Learning (uncertainty sampling)')

plt.xlabel("Percentage of New Emails Labelled (%)")
plt.ylabel("F1 Score on Drifted Data")
plt.title("Active Learning vs Passive Retraining\nSame F1 recovery with fewer labelled emails")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("models/active_learning/active_vs_passive.png", dpi=150)
plt.close()
print("\nSaved → models/active_learning/active_vs_passive.png")

print(f"\n{'='*55}")
print(f"ACTIVE LEARNING SUMMARY")
print(f"{'='*55}")
print(f"Passive retrain F1     : {f1_passive:.4f} (used {len(X_pool)} labels)")
at_10pct = f1_active[1]
print(f"Active at 10% budget   : {at_10pct:.4f} (used {labels_used[1]} labels)")
saving   = (1 - 0.10) * 100
print(f"Label saving           : {saving:.0f}% fewer labels")
efficiency = (at_10pct - f1_base) / max(f1_passive - f1_base, 0.0001) * 100
print(f"Efficiency             : {efficiency:.1f}% of passive recovery")
print(f"                         using only 10% of the labels")