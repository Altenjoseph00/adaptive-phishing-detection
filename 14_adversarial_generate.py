import pandas as pd
import numpy as np
import random
import re
import os

os.makedirs("data/adversarial", exist_ok=True)

df       = pd.read_csv("data/processed.csv")
phishing = df[df['label']==1]['text_clean'].dropna().head(500).tolist()

# Substitution dictionary — replace suspicious words with innocent ones
substitutions = {
    'verify'    : 'confirm',
    'account'   : 'profile',
    'suspended' : 'reviewed',
    'click'     : 'visit',
    'urgent'    : 'important',
    'password'  : 'credentials',
    'login'     : 'access',
    'free'      : 'complimentary',
    'winner'    : 'recipient',
    'prize'     : 'reward',
    'immediately': 'promptly',
    'bank'      : 'financial institution',
    'credit'    : 'payment',
    'expire'    : 'lapse',
    'update'    : 'refresh',
}

def mutate_email(text):
    """Apply word substitution to make phishing less obvious."""
    words = text.split()
    new_words = []
    for word in words:
        clean = word.lower().strip('.,!?')
        if clean in substitutions and random.random() < 0.7:
            # Replace with synonym but keep original capitalisation
            replacement = substitutions[clean]
            if word[0].isupper():
                replacement = replacement.capitalize()
            new_words.append(replacement)
        else:
            new_words.append(word)
    return ' '.join(new_words)

print(f"Generating adversarial emails from {len(phishing)} phishing samples...")
adversarial_texts  = [mutate_email(text) for text in phishing]

adv_df = pd.DataFrame({
    'text_clean' : adversarial_texts,
    'original'   : phishing,
    'label'      : 1,  # still phishing — just disguised
    'all_urls'   : ''
})

adv_df.to_csv("data/adversarial/adversarial_emails.csv", index=False)
print(f"Saved {len(adv_df)} adversarial emails")
print("\nSample mutation:")
print(f"  Original   : {phishing[0][:120]}")
print(f"  Adversarial: {adversarial_texts[0][:120]}")