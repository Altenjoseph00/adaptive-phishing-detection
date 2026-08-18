import pandas as pd
import glob, os, re

DATA_DIR = "data/"

def clean_email(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()

def extract_urls_from_text(text):
    if not isinstance(text, str):
        return ""
    pattern = r'http[s]?://\S+|www\.\S+'
    urls = re.findall(pattern, text)
    return ' '.join(urls)

# ── Load all CSVs — skip processed.csv and adversarial folder ────
dfs = []
for f in glob.glob(os.path.join(DATA_DIR, "*.csv")):
    if 'processed' in f or 'adversarial' in f:
        print(f"  Skipping: {os.path.basename(f)}")
        continue
    df_temp = pd.read_csv(f)
    print(f"  Loaded: {os.path.basename(f)} — {len(df_temp):,} rows")
    dfs.append(df_temp)

df = pd.concat(dfs, ignore_index=True)
df.columns = [c.strip().lower() for c in df.columns]
print(f"\nTotal rows loaded: {len(df):,}")

# ── Build unified text column ─────────────────────────────────────
def build_text(row):
    if pd.notna(row.get('text_combined')) and str(row.get('text_combined')).strip():
        return str(row['text_combined'])
    parts = []
    if pd.notna(row.get('subject')) and str(row.get('subject')).strip():
        parts.append(str(row['subject']))
    if pd.notna(row.get('body')) and str(row.get('body')).strip():
        parts.append(str(row['body']))
    return ' '.join(parts)

print("Building unified text column...")
df['text'] = df.apply(build_text, axis=1)

# ── Extract URLs from raw text ────────────────────────────────────
print("Extracting URLs from email text...")
df['urls_extracted'] = df['text'].apply(extract_urls_from_text)

# Also use the existing 'urls' column if present in the dataset
def get_url_string(row):
    urls_col = row.get('urls', '')
    urls_ext = row.get('urls_extracted', '')
    parts = []
    if pd.notna(urls_col) and str(urls_col).strip():
        parts.append(str(urls_col))
    if pd.notna(urls_ext) and str(urls_ext).strip():
        parts.append(str(urls_ext))
    return ' '.join(parts)

df['all_urls'] = df.apply(get_url_string, axis=1)

# ── Handle labels ────────────────────────────────────────────────
if df['label'].dtype == object:
    df['label'] = df['label'].map({'Safe Email': 0, 'Phishing Email': 1})
df['label'] = pd.to_numeric(df['label'], errors='coerce')
df.dropna(subset=['text', 'label'], inplace=True)
df = df[df['text'].str.strip().str.len() > 10]

# ── Clean text ───────────────────────────────────────────────────
print("Cleaning emails...")
df['text_clean'] = df['text'].apply(clean_email)
df = df[df['text_clean'].str.len() > 10]

# ── Save with all_urls column ────────────────────────────────────
os.makedirs(DATA_DIR, exist_ok=True)
df[['text_clean', 'all_urls', 'label']].to_csv('data/processed.csv', index=False)
print(f"\n Saved {len(df):,} rows to data/processed.csv")
print(f"   Columns: {['text_clean', 'all_urls', 'label']}")
print(f"   Rows with URLs: {(df['all_urls'].str.len() > 0).sum():,}")
print(f"\nLabel distribution:\n{df['label'].value_counts()}")