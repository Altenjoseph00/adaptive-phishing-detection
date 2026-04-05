import pandas as pd
import os
import glob
import matplotlib.pyplot as plt

# ── Point this to your data folder ──────────────────────────
DATA_DIR = "data/"

# Load all CSVs and combine
csv_files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
print(f"Found {len(csv_files)} CSV files:\n")

if not csv_files:
    print("Empty! Please make sure your .csv files are inside the 'data' folder.")
else:
    dfs = []
    for f in csv_files:
        df = pd.read_csv(f)
        print(f"  {os.path.basename(f)}: {df.shape[0]} rows | columns: {list(df.columns)}")
        dfs.append(df)

    # Combine
    combined = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal rows: {len(combined)}")
    print(f"Columns:    {list(combined.columns)}")
    print(f"\nLabel distribution:\n{combined['label'].value_counts()}")
    print(f"\nNull values:\n{combined.isnull().sum()}")
    print(f"\nSample:\n{combined.head(3)}")

    # Plot label balance
    combined['label'].value_counts().plot(kind='bar', color=['steelblue','tomato'])
    plt.title('Label Distribution')
    plt.xlabel('Label (0=Legit, 1=Phishing)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig('label_distribution.png')
    print("\nSaved label_distribution.png")