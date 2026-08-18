import re
import numpy as np
import pandas as pd

def extract_url_features(url_string):
    """
    Extract 15 numerical features from a string of URLs.
    Returns a numpy array of shape (15,)
    """
    if not isinstance(url_string, str) or url_string.strip() == '':
        return np.zeros(15)

    urls = url_string.split()
    
    if len(urls) == 0:
        return np.zeros(15)

    # ── Per-URL features (averaged across all URLs in email) ──
    all_lengths        = []
    all_dot_counts     = []
    all_hyphen_counts  = []
    all_at_counts      = []
    all_digit_counts   = []
    all_subdomain_counts = []
    all_has_ip         = []
    all_has_https      = []
    all_has_suspicious = []
    all_path_lengths   = []

    suspicious_keywords = [
        'login', 'verify', 'secure', 'update', 'account',
        'confirm', 'banking', 'password', 'signin', 'wallet',
        'paypal', 'amazon', 'microsoft', 'apple', 'google'
    ]

    for url in urls:
        url_lower = url.lower()

        # 1. URL length (longer = more suspicious)
        all_lengths.append(len(url))

        # 2. Number of dots (many dots = many subdomains)
        all_dot_counts.append(url.count('.'))

        # 3. Number of hyphens (hyphens used to fake domains)
        all_hyphen_counts.append(url.count('-'))

        # 4. @ symbol (used to deceive: http://paypal.com@evil.com)
        all_at_counts.append(1 if '@' in url else 0)

        # 5. Digit ratio (IP addresses have many digits)
        digits = sum(c.isdigit() for c in url)
        all_digit_counts.append(digits / max(len(url), 1))

        # 6. Number of subdomains
        try:
            domain_part = url.split('/')[2] if '/' in url else url
            subdomains = domain_part.count('.') - 1
            all_subdomain_counts.append(max(subdomains, 0))
        except:
            all_subdomain_counts.append(0)

        # 7. IP address in URL (very suspicious)
        ip_pattern = r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}'
        all_has_ip.append(1 if re.search(ip_pattern, url) else 0)

        # 8. Uses HTTPS (legitimate sites usually do)
        all_has_https.append(1 if url_lower.startswith('https') else 0)

        # 9. Contains suspicious keyword
        has_susp = any(kw in url_lower for kw in suspicious_keywords)
        all_has_suspicious.append(1 if has_susp else 0)

        # 10. Path length after domain
        try:
            path = '/'.join(url.split('/')[3:])
            all_path_lengths.append(len(path))
        except:
            all_path_lengths.append(0)

    # ── Email-level aggregated features ──────────────────────
    features = [
        len(urls),                          # F1:  Total URL count
        np.mean(all_lengths),               # F2:  Average URL length
        np.max(all_lengths),                # F3:  Max URL length
        np.mean(all_dot_counts),            # F4:  Average dot count
        np.mean(all_hyphen_counts),         # F5:  Average hyphen count
        np.sum(all_at_counts),              # F6:  Total @ symbols
        np.mean(all_digit_counts),          # F7:  Average digit ratio
        np.mean(all_subdomain_counts),      # F8:  Average subdomain count
        np.max(all_subdomain_counts),       # F9:  Max subdomain count
        float(np.any(all_has_ip)),          # F10: Any IP-based URL
        np.mean(all_has_https),             # F11: Proportion using HTTPS
        float(np.any(np.array(all_has_https) == 0)),  # F12: Any non-HTTPS
        np.mean(all_has_suspicious),        # F13: Proportion with suspicious words
        np.mean(all_path_lengths),          # F14: Average path length
        np.max(all_path_lengths),           # F15: Max path length
    ]

    return np.array(features, dtype=np.float32)


def build_url_feature_matrix(url_series):
    """
    Takes a pandas Series of URL strings.
    Returns numpy array of shape (n_samples, 15)
    """
    print("Extracting URL features...")
    features = [extract_url_features(u) for u in url_series]
    X_url = np.vstack(features)
    print(f"URL feature matrix shape: {X_url.shape}")
    return X_url