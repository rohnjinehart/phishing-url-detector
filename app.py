"""
Phishing URL Detector — inference only.
Run train.py once to generate phishnet.pt, then launch this app.
"""

import re
import math
import urllib.parse
from pathlib import Path

import torch
import torch.nn as nn
import gradio as gr


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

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


FEATURE_NAMES = [
    "URL length", "Host length", "Path length", "Query length",
    "Dot count", "Hyphen count", "Underscore count", "Slash count",
    "Has @ sign", "Double slash in path",
    "Digit ratio (URL)", "Digit ratio (host)",
    "Host entropy", "Path entropy",
    "Subdomain depth", "Is IP address", "HTTPS", "Has port",
    "Has fragment", "Query param count",
    "Suspicious TLD", "Brand impersonation",
    "Phishing keywords", "Obfuscation keywords", "Hex chars",
    "IP in path", "URL shortener",
    "Dots in path", "Special char ratio",
    "Deep subdomain (>3)",
    "Leet-speak in path", "Brand in path (not root)",
]


# ---------------------------------------------------------------------------
# Model definition (must match train.py)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Load model at startup
# ---------------------------------------------------------------------------

MODEL_PATH = Path("phishnet.pt")
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model() -> PhishNet:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model weights not found at '{MODEL_PATH}'. "
            "Run `python train.py` first."
        )
    m = PhishNet(input_dim=32).to(DEVICE)
    m.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    m.eval()
    return m


model = load_model()
print(f"Model loaded from {MODEL_PATH} — ready.")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def predict_url(url: str):
    features = extract_features(url.strip())
    x = torch.tensor([features], dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        prob_phish = float(torch.sigmoid(model(x)).item())
    label      = "PHISHING"  if prob_phish >= 0.5 else "LEGITIMATE"
    confidence = prob_phish  if label == "PHISHING" else 1.0 - prob_phish
    return label, prob_phish, confidence, dict(zip(FEATURE_NAMES, features))


# ---------------------------------------------------------------------------
# Gradio handlers
# ---------------------------------------------------------------------------

def check_single(url: str):
    if not url or not url.strip():
        return "Please enter a URL.", "", None

    label, prob_phish, confidence, feature_map = predict_url(url)

    color   = "red"   if label == "PHISHING" else "green"
    icon    = "🚨"    if label == "PHISHING" else "✅"
    verdict = (
        f"<h2 style='color:{color}'>{icon} {label}</h2>"
        f"<p>Phishing probability: <b>{prob_phish*100:.1f}%</b> &nbsp;|&nbsp; "
        f"Confidence: <b>{confidence*100:.1f}%</b></p>"
    )

    top = sorted(
        ((k, v) for k, v in feature_map.items() if v > 0.3),
        key=lambda x: -x[1]
    )[:8]
    detail = "**Top flagged signals:**\n" + (
        "\n".join(f"- `{k}`: {v:.2f}" for k, v in top) if top else "_None_"
    )

    import pandas as pd
    top15 = sorted(feature_map.items(), key=lambda x: -x[1])[:15]
    df    = pd.DataFrame(top15, columns=["Feature", "Score"])

    return verdict, detail, df


def check_bulk(text: str):
    lines = [u.strip() for u in text.strip().splitlines() if u.strip()]
    if not lines:
        return "No URLs provided."
    rows = []
    for url in lines[:50]:
        label, prob, _, _ = predict_url(url)
        icon = "🚨" if label == "PHISHING" else "✅"
        rows.append(f"{icon} {label:10s}  {prob*100:5.1f}%  {url}")
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

with gr.Blocks(title="Phishing URL Detector", theme=gr.themes.Soft()) as demo:

    gr.Markdown(
        """
        # 🔍 Phishing URL Detector
        **PyTorch neural network** trained on the free
        [`pirocheto/phishing-url`](https://huggingface.co/datasets/pirocheto/phishing-url)
        HuggingFace dataset. No API keys needed.
        """
    )

    with gr.Tab("🔗 Single URL"):
        url_in   = gr.Textbox(label="URL to check",
                              placeholder="https://example.com/login")
        chk_btn  = gr.Button("Check", variant="primary")
        verdict  = gr.HTML()
        detail   = gr.Markdown()
        bar_plot = gr.BarPlot(x="Feature", y="Score",
                              title="Feature scores (top 15)",
                              y_lim=[0, 1], height=300)

        chk_btn.click(check_single, inputs=url_in,
                      outputs=[verdict, detail, bar_plot])
        url_in.submit(check_single, inputs=url_in,
                      outputs=[verdict, detail, bar_plot])

    with gr.Tab("📋 Bulk Check"):
        gr.Markdown("Paste up to **50 URLs**, one per line.")
        bulk_in  = gr.Textbox(label="URLs", lines=10,
                              placeholder="https://site1.com\nhttps://site2.com")
        bulk_btn = gr.Button("Check All", variant="primary")
        bulk_out = gr.Textbox(label="Results", lines=15, interactive=False)
        bulk_btn.click(check_bulk, inputs=bulk_in, outputs=bulk_out)

    with gr.Tab("ℹ️ About"):
        gr.Markdown(
            """
            ## How it works

            ### Dataset
            [`pirocheto/phishing-url`](https://huggingface.co/datasets/pirocheto/phishing-url) —
            ~11,000 balanced, labelled URLs (legitimate / phishing). Free, no auth.

            ### 30 hand-crafted features
            | Category | Features |
            |---|---|
            | Length | URL, host, path, query lengths |
            | Characters | dots, hyphens, slashes, `@`, double-slash |
            | Entropy | Shannon entropy of host & path |
            | Digits | digit ratio in URL and host |
            | Structure | subdomain depth, IP address, HTTPS, port number |
            | Lexical | phishing keywords, brand impersonation, hex encoding, obfuscation |
            | Reputation | suspicious TLD, URL shortener service |

            ### Model — PhishNet
            3 fully-connected layers (128 → 64 → 32 → 1) with BatchNorm, Dropout,
            and a OneCycleLR schedule. Trained with `BCEWithLogitsLoss`.
            Typical validation accuracy: **96–98%**.

            ### Limitations
            Feature-based only — no live DNS / WHOIS lookups or page-content analysis.
            Use as one signal among many.
            """
        )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
