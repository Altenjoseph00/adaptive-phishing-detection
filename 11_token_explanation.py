import numpy as np
import pandas as pd
import torch
from transformers import DistilBertTokenizer, DistilBertModel
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os

os.makedirs("models/shap", exist_ok=True)

df        = pd.read_csv("data/processed.csv")
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model     = DistilBertModel.from_pretrained("distilbert-base-uncased",
                                             output_attentions=True)
model.eval()
model.to(device)

def get_token_importance(text):
    encoded = tokenizer(text, return_tensors="pt", truncation=True,
                        max_length=128, padding=True)
    input_ids      = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    all_att    = torch.stack(outputs.attentions)
    avg_att    = all_att.mean(dim=[0,1,2])
    cls_att    = avg_att[0, :].cpu().numpy()
    tokens     = tokenizer.convert_ids_to_tokens(input_ids[0])
    return tokens, cls_att

def visualise(text, label_str, save_path):
    tokens, importance = get_token_importance(text)
    display_tokens, display_scores = [], []
    for t, s in zip(tokens, importance):
        if t in ("[CLS]","[SEP]","[PAD]"):
            continue
        clean = t.replace("##","")
        if clean.strip():
            display_tokens.append(clean)
            display_scores.append(float(s))

    scores = np.array(display_scores)
    if scores.max() > scores.min():
        scores = (scores - scores.min()) / (scores.max() - scores.min())

    fig, ax = plt.subplots(figsize=(14, max(2, len(display_tokens)//10)))
    ax.axis("off")
    cmap   = plt.cm.RdYlGn_r
    x, y   = 0.0, 0.95
    max_x  = 0.98
    w_step = 0.065

    for token, score in zip(display_tokens, scores):
        color = cmap(score)
        bg    = mcolors.to_hex(color)
        ax.text(x, y, token + " ", ha='left', va='top', fontsize=9,
                bbox=dict(boxstyle='round,pad=0.2', facecolor=bg,
                          alpha=0.8, edgecolor='none'),
                transform=ax.transAxes)
        x += w_step * max(1, len(token)/4)
        if x > max_x:
            x  = 0.0
            y -= 0.12

    color_cls = "tomato" if label_str == "PHISHING" else "steelblue"
    ax.set_title(f"Token Attention Heatmap — {label_str}\n"
                 f"Red = High attention  |  Green = Low attention",
                 fontsize=10, color=color_cls, pad=10)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0,vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation='horizontal',
                        fraction=0.03, pad=0.02)
    cbar.set_label("Attention Weight", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved → {save_path}")

print("Generating token heatmaps...")
phishing_samples = df[df['label']==1]['text_clean'].dropna().head(3)
legit_samples    = df[df['label']==0]['text_clean'].dropna().head(3)

for i, text in enumerate(phishing_samples):
    visualise(text, "PHISHING",
              f"models/shap/token_heatmap_phishing_{i+1}.png")
for i, text in enumerate(legit_samples):
    visualise(text, "LEGITIMATE",
              f"models/shap/token_heatmap_legit_{i+1}.png")

print("\nDone! Check models/shap/ for all heatmaps.")