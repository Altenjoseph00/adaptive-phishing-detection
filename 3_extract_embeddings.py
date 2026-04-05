import pandas as pd
import numpy as np
import torch
from transformers import DistilBertTokenizer, DistilBertModel
from tqdm import tqdm
import os

# ── Config ────────────────────────────────────────────────────
PROCESSED_CSV  = "data/processed.csv"
EMBEDDINGS_OUT = "embeddings/embeddings.npy"
LABELS_OUT     = "embeddings/labels.npy"
BATCH_SIZE     = 16       # safe for GTX 1650 4GB
MAX_LEN        = 128      # as per Damatie et al. (2024)
MODEL_NAME     = "distilbert-base-uncased"

os.makedirs("embeddings", exist_ok=True)

# ── Device ────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ── Load data ─────────────────────────────────────────────────
df = pd.read_csv(PROCESSED_CSV)
texts  = df['text_clean'].tolist()
labels = df['label'].astype(int).tolist()
print(f"Loaded {len(texts)} emails")

# ── Load DistilBERT ───────────────────────────────────────────
print("Loading DistilBERT tokenizer and model...")
tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
model     = DistilBertModel.from_pretrained(MODEL_NAME)
model.eval()
model.to(device)
print("Model loaded. Extracting embeddings...")

# ── Extract [CLS] embeddings in batches ──────────────────────
all_embeddings = []

with torch.no_grad():
    for i in tqdm(range(0, len(texts), BATCH_SIZE)):
        batch_texts = texts[i : i + BATCH_SIZE]

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt"
        )
        input_ids      = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        # [CLS] token = first token of last hidden state → shape: (batch, 768)
        cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        all_embeddings.append(cls_embeddings)

# ── Save ──────────────────────────────────────────────────────
X = np.vstack(all_embeddings)   # shape: (N, 768)
y = np.array(labels)

np.save(EMBEDDINGS_OUT, X)
np.save(LABELS_OUT,     y)

print(f"\nDone! Embeddings shape: {X.shape}")
print(f"Saved to {EMBEDDINGS_OUT} and {LABELS_OUT}")