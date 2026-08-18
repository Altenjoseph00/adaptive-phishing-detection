import numpy as np
import shap
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os

os.makedirs("models/shap", exist_ok=True)

print("Loading embeddings...")
X = np.load("embeddings/embeddings.npy")
y = np.load("embeddings/labels.npy")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y)

scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print("Training Logistic Regression...")
clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train_s, y_train)

print("Creating SHAP explainer (takes ~15-20 mins)...")
background   = shap.sample(X_train_s, 200, random_state=42)
explainer    = shap.KernelExplainer(clf.predict_proba, background)
X_explain    = X_test_s[:100]
shap_values  = explainer.shap_values(X_explain, nsamples=100)
shap_phishing = np.array(shap_values[:, :, 1]) #shap values for the phishing class


# ── Plot 1: Top 20 most important dimensions ──────────────
mean_abs_shap = np.mean(np.abs(shap_phishing), axis=0)
top_idx       = np.argsort(mean_abs_shap)[-20:][::-1]

plt.figure(figsize=(10,6))
plt.barh([f"Dim {i}" for i in top_idx], mean_abs_shap[top_idx], color='steelblue')
plt.xlabel("Mean |SHAP Value|")
plt.title("Top 20 Most Influential Embedding Dimensions\n(Phishing Class — Logistic Regression)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("models/shap/shap_summary_bar.png", dpi=150)
plt.close()
print("Saved → models/shap/shap_summary_bar.png")

# ── Plot 2: Phishing vs Legitimate comparison ─────────────
phishing_idx = np.where(y_test[:100] == 1)[0][:5]
legit_idx    = np.where(y_test[:100] == 0)[0][:5]

fig, axes = plt.subplots(2, 5, figsize=(20,6))
fig.suptitle("SHAP Values per Email\nTop row = Phishing  |  Bottom row = Legitimate",
             fontsize=12)

for col, idx in enumerate(phishing_idx):
    top10  = np.argsort(np.abs(shap_phishing[idx]))[-10:]
    vals   = shap_phishing[idx][top10]
    colors = ['tomato' if v > 0 else 'steelblue' for v in vals]
    axes[0,col].barh([f"D{i}" for i in top10], vals, color=colors)
    axes[0,col].set_title(f"Phishing #{idx}", fontsize=9)
    axes[0,col].axvline(0, color='black', linewidth=0.5)

for col, idx in enumerate(legit_idx):
    top10  = np.argsort(np.abs(shap_phishing[idx]))[-10:]
    vals   = shap_phishing[idx][top10]
    colors = ['tomato' if v > 0 else 'steelblue' for v in vals]
    axes[1,col].barh([f"D{i}" for i in top10], vals, color=colors)
    axes[1,col].set_title(f"Legit #{idx}", fontsize=9)
    axes[1,col].axvline(0, color='black', linewidth=0.5)

red_patch  = mpatches.Patch(color='tomato',    label='Pushes toward Phishing')
blue_patch = mpatches.Patch(color='steelblue', label='Pushes toward Legitimate')
fig.legend(handles=[red_patch, blue_patch], loc='lower center', ncol=2, fontsize=10)
plt.tight_layout()
plt.savefig("models/shap/shap_individual_comparison.png", dpi=150)
plt.close()
print("Saved → models/shap/shap_individual_comparison.png")

# ── Plot 3: Distribution ──────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14,5))
phish_shap = shap_phishing[y_test[:100]==1]
legit_shap = shap_phishing[y_test[:100]==0]
ax1.hist(phish_shap.mean(axis=1), bins=30, color='tomato',
         alpha=0.7, label='Phishing')
ax1.hist(legit_shap.mean(axis=1), bins=30, color='steelblue',
         alpha=0.7, label='Legitimate')
ax1.set_xlabel("Mean SHAP Value")
ax1.set_ylabel("Count")
ax1.set_title("Distribution of SHAP Values by Class")
ax1.legend()
ax2.scatter(range(len(phish_shap)), phish_shap.mean(axis=1),
            color='tomato',    alpha=0.5, s=15, label='Phishing')
ax2.scatter(range(len(legit_shap)), legit_shap.mean(axis=1),
            color='steelblue', alpha=0.5, s=15, label='Legitimate')
ax2.axhline(0, color='black', linewidth=0.8)
ax2.set_xlabel("Email Index")
ax2.set_ylabel("Mean SHAP Value")
ax2.set_title("SHAP Values per Email")
ax2.legend()
plt.tight_layout()
plt.savefig("models/shap/shap_distribution.png", dpi=150)
plt.close()
print("Saved → models/shap/shap_distribution.png")

# ── Summary ───────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"SHAP ANALYSIS SUMMARY")
print(f"{'='*55}")
print(f"Emails explained            : 100")
print(f"Top influential dimension   : Dim {top_idx[0]}")
print(f"Max mean |SHAP|             : {mean_abs_shap[top_idx[0]]:.4f}")
print(f"Phishing mean SHAP          : {phish_shap.mean():.4f}")
print(f"Legitimate mean SHAP        : {legit_shap.mean():.4f}")