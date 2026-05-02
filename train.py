"""
Run this once to train PhishNet and save weights to phishnet.pt
"""

import math
import re
import urllib.parse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from datasets import load_dataset


SUSPICIOUS_TLDS = {
    ".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".pw",
    ".club", ".work", ".date", ".review", ".loan", ".win", ".stream",
    ".download", ".racing", ".accountant", ".science", ".faith",
}

LEGITIMATE_BRANDS = [
    "google", "microsoft", "apple", "amazon", "facebook", "paypal",
    "ebay", "netflix", "instagram", "twitter", "linkedin", "dropbox",
    "icloud", "outlook", "office365", "wellsfargo", "bankofamerica",
    "chase", "citibank", "hsbc",
]

IP_PATTERN = re.compile(r"^(\d{1,3}\.){3}\d{1,3}$")


def extract_features(url: str) -> list:
    url = url.strip()
    try:
        parsed = urllib.parse.urlparse(url if "://" in url else "http://" + url)
    except Exception:
        return [0.0] * 30

    scheme   = parsed.scheme.lower()
    netloc   = parsed.netloc.lower()
    path     = parsed.path.lower()
    query    = parsed.query.lower()
    fragment = parsed.fragment.lower()
    full     = url.lower()
    host     = netloc.split(":")[0] if netloc else ""

    f_url_len    = min(len(url) / 200, 1.0)
    f_host_len   = min(len(host) / 50,  1.0)
    f_path_len   = min(len(path) / 100, 1.0)
    f_query_len  = min(len(query) / 100, 1.0)

    f_dots        = min(full.count(".") / 10, 1.0)
    f_hyphens     = min(full.count("-") / 10, 1.0)
    f_underscores = min(full.count("_") / 10, 1.0)
    f_slashes     = min(full.count("/") / 10, 1.0)
    f_at_sign     = 1.0 if "@" in full else 0.0
    f_dbl_slash   = 1.0 if "//" in path  else 0.0

    f_digit_ratio    = min(sum(c.isdigit() for c in url) / max(len(url), 1), 1.0)
    f_digits_in_host = min(sum(c.isdigit() for c in host) / max(len(host), 1), 1.0)

    def shannon(s):
        if not s:
            return 0.0
        freq = {}
        for c in s:
            freq[c] = freq.get(c, 0) + 1
        return -sum((v / len(s)) * math.log2(v / len(s)) for v in freq.values())

    f_host_entropy = min(shannon(host) / 5, 1.0)
    f_path_entropy = min(shannon(path) / 5, 1.0)

    parts = host.split(".")
    f_subdomain_depth = min(max(len(parts) - 2, 0) / 5, 1.0)
    f_is_ip           = 1.0 if IP_PATTERN.match(host) else 0.0
    f_has_https       = 1.0 if scheme == "https" else 0.0
    f_has_port        = 1.0 if ":" in netloc else 0.0
    f_has_fragment    = 1.0 if fragment else 0.0
    f_query_params    = min(query.count("=") / 5, 1.0)

    tld = "." + host.split(".")[-1] if "." in host else ""
    f_suspicious_tld = 1.0 if tld in SUSPICIOUS_TLDS else 0.0

    brand_hits  = sum(1 for b in LEGITIMATE_BRANDS if b in host)
    domain_root = ".".join(parts[-2:]) if len(parts) >= 2 else host
    legit       = any(b in domain_root for b in LEGITIMATE_BRANDS)
    f_brand_impersonation = 1.0 if (brand_hits > 0 and not legit) else 0.0

    PHISH_KW = [
        "login", "signin", "verify", "secure", "account", "update",
        "confirm", "password", "banking", "paypal", "ebay", "apple",
        "microsoft", "suspended", "unusual", "activity",
    ]
    hits = sum(1 for kw in PHISH_KW if kw in path or kw in query)
    f_phish_keywords = min(hits / 3, 1.0)

    OBFUSC_KW = ["encode", "base64", "eval", "exec", "redirect", "url=", "goto="]
    f_obfuscation = 1.0 if any(kw in full for kw in OBFUSC_KW) else 0.0
    f_hex_chars   = 1.0 if re.search(r"%[0-9a-f]{2}", full) else 0.0

    f_ip_in_path = 1.0 if re.search(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", path) else 0.0
    SHORTENERS   = ["bit.ly", "goo.gl", "tinyurl", "t.co", "ow.ly",
                    "is.gd", "buff.ly", "adf.ly", "shorte.st", "clck.ru"]
    f_shortener    = 1.0 if any(s in host for s in SHORTENERS) else 0.0
    f_dots_in_path = min(path.count(".") / 5, 1.0)

    special = sum(1 for c in url if not c.isalnum() and c not in "/:.-_?=&#@%+")
    f_special_ratio = min(special / max(len(url), 1), 1.0)
    f_deep_sub      = float(len(parts) > 3)

    # leet-speak / homoglyph substitutions in path (e.g. amaz0n, pr1me, g00gle)
    f_leet = 1.0 if re.search(r"[a-z][0-9][a-z]|[a-z]{2}[0-9]{1,2}[a-z]", path + query) else 0.0

    # brand name appearing in path/query but NOT in the legitimate root domain
    brand_in_path = sum(1 for b in LEGITIMATE_BRANDS if b in path or b in query)
    f_brand_in_path = 1.0 if (brand_in_path > 0 and not legit) else 0.0

    return [
        f_url_len, f_host_len, f_path_len, f_query_len,
        f_dots, f_hyphens, f_underscores, f_slashes,
        f_at_sign, f_dbl_slash,
        f_digit_ratio, f_digits_in_host,
        f_host_entropy, f_path_entropy,
        f_subdomain_depth, f_is_ip, f_has_https, f_has_port,
        f_has_fragment, f_query_params,
        f_suspicious_tld, f_brand_impersonation,
        f_phish_keywords, f_obfuscation, f_hex_chars,
        f_ip_in_path, f_shortener,
        f_dots_in_path, f_special_ratio,
        f_deep_sub,
        f_leet, f_brand_in_path,
    ]


class PhishNet(nn.Module):
    def __init__(self, input_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading dataset from HuggingFace...")
    ds     = load_dataset("pirocheto/phishing-url", split="train")
    urls   = ds["url"]
    raw    = ds["status"]
    print(f"Loaded {len(urls):,} URLs")

    # labels may be int (0/1) or strings ("legitimate"/"phishing")
    if raw and isinstance(raw[0], str):
        labels = [1.0 if s.lower() == "phishing" else 0.0 for s in raw]
    else:
        labels = [float(s) for s in raw]

    print("Extracting features...")
    X = np.array([extract_features(u) for u in urls], dtype=np.float32)
    y = np.array(labels, dtype=np.float32)

    n     = len(X)
    idx   = np.random.permutation(n)
    split = int(0.85 * n)
    tr_idx, val_idx = idx[:split], idx[split:]

    X_tr  = torch.tensor(X[tr_idx]);  y_tr  = torch.tensor(y[tr_idx]).unsqueeze(1)
    X_val = torch.tensor(X[val_idx]); y_val = torch.tensor(y[val_idx]).unsqueeze(1)

    train_loader = DataLoader(TensorDataset(X_tr, y_tr),   batch_size=256, shuffle=True)
    val_loader   = DataLoader(TensorDataset(X_val, y_val), batch_size=512)

    model     = PhishNet(input_dim=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=3e-3, epochs=30, steps_per_epoch=len(train_loader)
    )

    best_val_acc = 0.0
    best_state   = None

    print("Training for 30 epochs...")
    for epoch in range(30):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
            scheduler.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds   = (torch.sigmoid(model(xb)) >= 0.5).float()
                correct += (preds == yb).sum().item()
                total   += yb.size(0)
        val_acc = correct / total

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}

        print(f"Epoch {epoch+1:2d}/30 — val acc: {val_acc*100:.2f}%")

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), "phishnet.pt")
    print(f"\nDone! Best val accuracy: {best_val_acc*100:.2f}%")
    print("Weights saved to phishnet.pt")


if __name__ == "__main__":
    main()
