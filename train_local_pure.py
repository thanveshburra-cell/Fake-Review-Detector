import csv
import math
import pickle
import random
import re
from collections import Counter

KAGGLE_PATH = "data/reviews.csv"
AMAZON_PATH = "data/amazon_reviews_fake_genuine.csv"
MODEL_OUT = "models/pure_python_model.pkl"

TOKEN_RE = re.compile(r"[a-z0-9']+")

def extract_features(text, category, verified="U", rating="U"):
    text_l = str(text).lower()
    text_l = re.sub(r"<.*?>", " ", text_l)
    tokens = TOKEN_RE.findall(text_l)
    feats = Counter()

    # Unigrams & bigrams
    for i, t in enumerate(tokens):
        feats[f"w:{t}"] += 1.0
        if i + 1 < len(tokens):
            feats[f"b:{t}_{tokens[i+1]}"] += 1.0

    # Length & lexical diversity buckets (prevents outliers from overpowering text)
    n = len(tokens)
    lex_div = (len(set(tokens)) / n) if n else 0.0
    feats[f"len:{min(n // 20, 10)}"] = 1.0
    feats[f"lex:{int(lex_div * 10)}"] = 1.0
    feats[f"excl:{min(str(text).count('!'), 3)}"] = 1.0

    # Category & metadata
    feats[f"cat:{category}"] = 1.0
    feats[f"vp:{verified}"] = 1.0
    feats[f"rat:{rating}"] = 1.0

    # Sublinear TF + L2 normalization
    for k, v in feats.items():
        if k.startswith(("w:", "b:")):
            feats[k] = 1.0 + math.log(v)
    norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
    return {k: v / norm for k, v in feats.items()}

def sigmoid(z):
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)

def load_combined():
    rows = []

    # 1. Load Kaggle dataset (CG=1, OR=0)
    with open(KAGGLE_PATH, mode="r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        text_col = "text_" if "text_" in cols else next(c for c in cols if "text" in c.lower())
        label_col = "label" if "label" in cols else next(c for c in cols if "label" in c.lower())
        cat_col = "category" if "category" in cols else next(c for c in cols if "cat" in c.lower())
        for r in reader:
            lbl = str(r.get(label_col, "")).strip().upper()
            if lbl in ("CG", "OR"):
                rows.append((
                    r.get(text_col, ""),
                    r.get(cat_col, "Unknown"),
                    "U",
                    str(r.get("rating", "U")).strip() or "U",
                    1 if lbl == "CG" else 0,
                    "kaggle"
                ))

    # 2. Load Amazon dataset (fake=1, genuine=0)
    with open(AMAZON_PATH, mode="r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for r in reader:
            lbl = str(r.get("LABEL", "")).strip().lower()
            if lbl in ("fake", "genuine"):
                txt = f"{r.get('REVIEW_TITLE', '')} {r.get('REVIEW_TEXT', '')}"
                rows.append((
                    txt,
                    r.get("PRODUCT_CATEGORY", "Unknown"),
                    str(r.get("VERIFIED_PURCHASE", "U")).strip().upper(),
                    str(r.get("RATING", "U")).strip(),
                    1 if lbl == "fake" else 0,
                    "amazon"
                ))
    return rows

def main():
    print("Loading datasets...")
    data = load_combined()
    random.Random(42).shuffle(data)
    split = int(len(data) * 0.85)
    train_rows, test_rows = data[:split], data[split:]
    print(f"Total: {len(data)} | Train: {len(train_rows)} | Test: {len(test_rows)}")

    weights = {}
    bias = 0.0
    lr = 0.8
    reg = 1e-5
    epochs = 6

    for ep in range(1, epochs + 1):
        random.Random(42 + ep).shuffle(train_rows)
        step_lr = lr / (1.0 + 0.35 * (ep - 1))
        for txt, cat, vp, rat, y, _ in train_rows:
            x = extract_features(txt, cat, vp, rat)
            z = bias + sum(weights.get(k, 0.0) * v for k, v in x.items())
            err = y - sigmoid(z)
            bias += step_lr * err
            for k, v in x.items():
                w = weights.get(k, 0.0)
                weights[k] = w + step_lr * (err * v - reg * w)
        print(f"  Epoch {ep}/{epochs} done")

    correct = {"all": 0, "kaggle": 0, "amazon": 0}
    total = {"all": 0, "kaggle": 0, "amazon": 0}
    tp = fp = fn = tn = 0

    for txt, cat, vp, rat, y, src in test_rows:
        x = extract_features(txt, cat, vp, rat)
        z = bias + sum(weights.get(k, 0.0) * v for k, v in x.items())
        pred = 1 if sigmoid(z) >= 0.5 else 0
        total["all"] += 1
        total[src] += 1
        if pred == y:
            correct["all"] += 1
            correct[src] += 1
        if y == 1 and pred == 1: tp += 1
        elif y == 0 and pred == 1: fp += 1
        elif y == 1 and pred == 0: fn += 1
        else: tn += 1

    print("\n================ LOCAL PURE-PYTHON RESULTS ================")
    print(f"Overall Accuracy : {correct['all'] / total['all'] * 100:.2f}% (n={total['all']})")
    print(f"Kaggle  Accuracy : {correct['kaggle'] / total['kaggle'] * 100:.2f}% (n={total['kaggle']})")
    print(f"Amazon  Accuracy : {correct['amazon'] / total['amazon'] * 100:.2f}% (n={total['amazon']})")
    print(f"Confusion Matrix : TP={tp}, FP={fp}, FN={fn}, TN={tn}")

    with open(MODEL_OUT, "wb") as f:
        pickle.dump({"weights": weights, "bias": bias}, f)
    print(f"\nSaved model to {MODEL_OUT}")

if __name__ == "__main__":
    main()