import numpy as np
import pandas as pd
import torch
from transformers import DistilBertTokenizer, DistilBertModel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tqdm import tqdm
import os

os.makedirs("models/adversarial", exist_ok=True)

# ── Load original classifier ──────────────────────────────
X = np.load("embeddings/embeddings.npy")
y = np.load("embeddings/labels.npy")

scaler = StandardScaler()
X_s    = scaler.fit_transform(X)
clf    = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_s, y)
print("Classifier trained on original data.")

# ── Embed adversarial emails ──────────────────────────────
adv_df    = pd.read_csv("data/adversarial/adversarial_emails.csv")
adv_texts = adv_df['text_clean'].tolist()

device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
model     = DistilBertModel.from_pretrained("distilbert-base-uncased")
model.eval()
model.to(device)

print(f"Embedding {len(adv_texts)} adversarial emails...")
adv_embeddings = []
BATCH_SIZE = 16

with torch.no_grad():
    for i in tqdm(range(0, len(adv_texts), BATCH_SIZE)):
        batch = adv_texts[i:i+BATCH_SIZE]
        enc   = tokenizer(batch, padding=True, truncation=True,
                          max_length=128, return_tensors="pt")
        ids   = enc['input_ids'].to(device)
        mask  = enc['attention_mask'].to(device)
        out   = model(input_ids=ids, attention_mask=mask)
        cls   = out.last_hidden_state[:, 0, :].cpu().numpy()
        adv_embeddings.append(cls)

X_adv   = np.vstack(adv_embeddings)
X_adv_s = scaler.transform(X_adv)
y_adv   = adv_df['label'].values

np.save("data/adversarial/adv_embeddings.npy", X_adv)

# ── Evaluate ──────────────────────────────────────────────
y_pred = clf.predict(X_adv_s)
acc    = accuracy_score(y_adv, y_pred)
f1     = f1_score(y_adv, y_pred, zero_division=0)
caught = y_pred.sum()
evaded = len(y_pred) - caught

print(f"\n{'='*55}")
print(f"ADVERSARIAL EVALUATION RESULTS")
print(f"{'='*55}")
print(f"Total adversarial emails : {len(y_adv)}")
print(f"Correctly caught         : {caught} ({caught/len(y_adv)*100:.1f}%)")
print(f"Successfully evaded      : {evaded} ({evaded/len(y_adv)*100:.1f}%)")
print(f"Accuracy on adversarial  : {acc:.4f}")
print(f"F1 on adversarial        : {f1:.4f}")
print(f"\nOriginal system F1       : 0.9678")
print(f"Adversarial F1 drop      : {0.9678 - f1:.4f}")
print(classification_report(y_adv, y_pred,
      target_names=["Legitimate","Phishing"]))