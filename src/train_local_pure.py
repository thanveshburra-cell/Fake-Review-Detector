import csv
import math
import pickle
import random
import re
from collections import Counter

KAGGLE_PATH = "data/reviews.csv"
AMAZON_PATH = "data/amazon_reviews_fake_genuine.csv"
MODEL_OUT = "models/pure_python_model.pkl"
CURVES_OUT = "training_curves.png"

TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text):
    t = re.sub(r"<.*?>", " ", str(text).lower())
    return TOKEN_RE.findall(t)


def extract_text_features(text, category):
    raw = str(text)
    tokens = tokenize(raw)
    tf = Counter()

    for i, tok in enumerate(tokens):
        tf[f"w:{tok}"] += 1.0
        if i + 1 < len(tokens):
            tf[f"b:{tok}_{tokens[i+1]}"] += 1.0
        if i + 2 < len(tokens):
            tf[f"t:{tok}_{tokens[i+1]}_{tokens[i+2]}"] += 1.0

    for tok in tokens[:55]:
        padded = f"<{tok}>"
        for n in (3, 4, 5):
            if len(padded) >= n:
                for j in range(len(padded) - n + 1):
                    tf[f"c{n}:{padded[j:j+n]}"] += 1.0

    for k, v in tf.items():
        tf[k] = 1.0 + math.log(v)

    n_tok = len(tokens)
    lex_div = (len(set(tokens)) / n_tok) if n_tok else 0.0
    extra = {
        f"len:{min(n_tok // 20, 10)}": 0.25,
        f"lex:{int(lex_div * 10)}": 0.25,
        f"excl:{min(raw.count('!'), 3)}": 0.20,
        f"ques:{min(raw.count('?'), 2)}": 0.20,
        f"cat:{category}": 0.30,
    }
    return tf, extra


def extract_meta_features(text, category, verified="U", rating="U", title=""):
    tokens = tokenize(text)
    title_toks = set(tokenize(title)) if title else set()
    tf = Counter()

    for i, tok in enumerate(tokens):
        tf[f"w:{tok}"] += 1.0
        if i + 1 < len(tokens):
            tf[f"b:{tok}_{tokens[i+1]}"] += 1.0

    for k, v in tf.items():
        tf[k] = 1.0 + math.log(v)

    n_tok = len(tokens)
    overlap = len(title_toks.intersection(tokens)) / (len(title_toks) + 1e-6) if title_toks else 0.0
    extra = {
        f"len:{min(n_tok // 25, 8)}": 0.20,
        f"tov:{int(min(overlap, 1.0) * 5)}": 0.15,
        f"cat:{category}": 0.35,
        f"vp:{verified}": 1.60,
        f"rat:{rating}": 0.30,
        f"vp_rat:{verified}_{rating}": 0.55,
        f"vp_cat:{verified}_{category}": 0.35,
    }
    return tf, extra


def extract_features(text, category, verified="U", rating="U"):
    """Kept for compatibility with app.py imports."""
    tf, extra = extract_meta_features(text, category, verified, rating)
    norm = math.sqrt(sum(v * v for v in tf.values())) or 1.0
    feats = {k: v / norm for k, v in tf.items()}
    feats.update(extra)
    return feats


def sigmoid(z):
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def binary_log_loss(y, p):
    p = min(max(p, 1e-7), 1.0 - 1e-7)
    return -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))


def build_tfidf_and_cache(rows, feat_fn, min_df=2):
    df_counts = Counter()
    raw_cache = []
    for item in rows:
        tf, extra = feat_fn(item)
        raw_cache.append((tf, extra, item[4]))
        for k in tf:
            df_counts[k] += 1

    N = len(rows)
    idf = {k: math.log((1.0 + N) / (1.0 + c)) + 1.0 for k, c in df_counts.items() if c >= min_df}

    cached = []
    for tf, extra, y in raw_cache:
        weighted = {k: v * idf[k] for k, v in tf.items() if k in idf}
        norm = math.sqrt(sum(v * v for v in weighted.values())) or 1.0
        feats = {k: v / norm for k, v in weighted.items()}
        feats.update(extra)
        cached.append((feats, y))
    return idf, cached


def cache_with_idf(rows, feat_fn, idf):
    cached = []
    for item in rows:
        tf, extra = feat_fn(item)
        cached.append((apply_tfidf(tf, extra, idf), item[4]))
    return cached


def apply_tfidf(tf, extra, idf):
    weighted = {k: v * idf[k] for k, v in tf.items() if k in idf}
    norm = math.sqrt(sum(v * v for v in weighted.values())) or 1.0
    feats = {k: v / norm for k, v in weighted.items()}
    feats.update(extra)
    return feats


def eval_logistic(weights, bias, dataset):
    loss_sum = 0.0
    correct = 0
    for x, y in dataset:
        z = bias + sum(weights.get(k, 0.0) * v for k, v in x.items())
        p = sigmoid(z)
        loss_sum += binary_log_loss(y, p)
        if (1 if p >= 0.5 else 0) == y:
            correct += 1
    n = len(dataset) or 1
    return loss_sum / n, (correct / n) * 100.0


def train_adagrad_logistic(train_data, val_data, epochs=7, lr=0.65, reg=1e-5, seed=42):
    weights = {}
    grad_sq = {}
    bias = 0.0
    bias_sq = 1e-8

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    for ep in range(1, epochs + 1):
        random.Random(seed + ep).shuffle(train_data)
        tr_loss_sum = 0.0
        tr_correct = 0

        for x, y in train_data:
            z = bias + sum(weights.get(k, 0.0) * v for k, v in x.items())
            p = sigmoid(z)
            tr_loss_sum += binary_log_loss(y, p)
            if (1 if p >= 0.5 else 0) == y:
                tr_correct += 1

            err = y - p
            bias_sq += err * err
            bias += (lr / math.sqrt(bias_sq)) * err

            for k, v in x.items():
                w = weights.get(k, 0.0)
                g = err * v - reg * w
                gs = grad_sq.get(k, 1e-8) + g * g
                grad_sq[k] = gs
                weights[k] = w + (lr / math.sqrt(gs)) * g

        tr_loss = tr_loss_sum / len(train_data)
        tr_acc = (tr_correct / len(train_data)) * 100.0
        val_loss, val_acc = eval_logistic(weights, bias, val_data)

        history["epoch"].append(ep)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)

        print(
            f"    [Logistic] Epoch {ep}/{epochs} | "
            f"Train Loss: {tr_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Train Acc: {tr_acc:.2f}% | Val Acc: {val_acc:.2f}%"
        )

    return {"weights": weights, "bias": bias}, history


def train_pa_svm(train_data, val_data, epochs=5, c_cap=0.5, seed=99):
    """Pure-Python Passive-Aggressive linear margin classifier (SVM-style)."""
    weights = {}
    bias = 0.0
    for ep in range(1, epochs + 1):
        random.Random(seed + ep).shuffle(train_data)
        loss_sum = 0.0
        tr_correct = 0

        for x, y in train_data:
            y_s = 1.0 if y == 1 else -1.0
            score = bias + sum(weights.get(k, 0.0) * v for k, v in x.items())
            if (1 if score >= 0 else 0) == y:
                tr_correct += 1
            loss = max(0.0, 1.0 - y_s * score)
            loss_sum += loss
            if loss > 0.0:
                norm_sq = 1.0 + sum(v * v for v in x.values())
                tau = min(c_cap, loss / norm_sq)
                bias += tau * y_s
                for k, v in x.items():
                    weights[k] = weights.get(k, 0.0) + tau * y_s * v

        val_loss, val_acc = eval_logistic(weights, bias, val_data)
        print(
            f"    [PA-SVM]   Epoch {ep}/{epochs} | "
            f"Hinge Loss: {loss_sum / len(train_data):.4f} | "
            f"Train Acc: {tr_correct / len(train_data) * 100:.2f}% | "
            f"Val Acc: {val_acc:.2f}%"
        )
    return {"weights": weights, "bias": bias}


def score_ensemble(head, feats):
    m_lr = head["lr"]
    z_lr = m_lr["bias"] + sum(m_lr["weights"].get(k, 0.0) * v for k, v in feats.items())
    p_lr = sigmoid(z_lr)

    m_pa = head["pa"]
    z_pa = m_pa["bias"] + sum(m_pa["weights"].get(k, 0.0) * v for k, v in feats.items())
    p_pa = sigmoid(z_pa)
    return 0.65 * p_lr + 0.35 * p_pa


def predict_proba_dual(bundle, text, category, verified="U", rating="U", title=""):
    if verified in ("Y", "N"):
        head = bundle["meta_head"]
        tf, extra = extract_meta_features(text, category, verified, rating, title)
        feats = apply_tfidf(tf, extra, head["idf"])
        return score_ensemble(head, feats)
    head = bundle["text_head"]
    tf, extra = extract_text_features(text, category)
    feats = apply_tfidf(tf, extra, head["idf"])
    return score_ensemble(head, feats)


def print_classification_report(tp, fp, fn, tn, title="Classification Report"):
    total = tp + fp + fn + tn

    # Class 0: Genuine
    p0 = tn / (tn + fn) if (tn + fn) else 0.0
    r0 = tn / (tn + fp) if (tn + fp) else 0.0
    f0 = (2 * p0 * r0 / (p0 + r0)) if (p0 + r0) else 0.0
    s0 = tn + fp

    # Class 1: Fake
    p1 = tp / (tp + fp) if (tp + fp) else 0.0
    r1 = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * p1 * r1 / (p1 + r1)) if (p1 + r1) else 0.0
    s1 = tp + fn

    acc = (tp + tn) / total if total else 0.0
    mp, mr, mf = (p0 + p1) / 2, (r0 + r1) / 2, (f0 + f1) / 2
    wp = (p0 * s0 + p1 * s1) / total if total else 0.0
    wr = (r0 * s0 + r1 * s1) / total if total else 0.0
    wf = (f0 * s0 + f1 * s1) / total if total else 0.0

    print(f"\n================ {title.upper()} ================")
    print(f"{'':<18}{'precision':>10}{'recall':>10}{'f1-score':>10}{'support':>10}")
    print("-" * 58)
    print(f"{'Genuine (0)':<18}{p0:>10.4f}{r0:>10.4f}{f0:>10.4f}{s0:>10}")
    print(f"{'Fake (1)':<18}{p1:>10.4f}{r1:>10.4f}{f1:>10.4f}{s1:>10}")
    print()
    print(f"{'accuracy':<18}{'':>10}{'':>10}{acc:>10.4f}{total:>10}")
    print(f"{'macro avg':<18}{mp:>10.4f}{mr:>10.4f}{mf:>10.4f}{total:>10}")
    print(f"{'weighted avg':<18}{wp:>10.4f}{wr:>10.4f}{wf:>10.4f}{total:>10}")


def plot_training_curves(kaggle_hist, amazon_hist, out_path=CURVES_OUT):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=180)
    fig.patch.set_facecolor("#0f172a")

    panels = [
        (axes[0, 0], kaggle_hist, "loss", "Head 1 (Kaggle) — Loss Curve", "Log Loss"),
        (axes[0, 1], kaggle_hist, "acc", "Head 1 (Kaggle) — Accuracy Curve", "Accuracy (%)"),
        (axes[1, 0], amazon_hist, "loss", "Head 2 (Amazon) — Loss Curve", "Log Loss"),
        (axes[1, 1], amazon_hist, "acc", "Head 2 (Amazon) — Accuracy Curve", "Accuracy (%)"),
    ]

    for ax, hist, metric, title, ylabel in panels:
        ax.set_facecolor("#111827")
        ep = hist["epoch"]
        tr_key = f"train_{metric}"
        va_key = f"val_{metric}"

        ax.plot(ep, hist[tr_key], marker="o", linewidth=2.2, color="#38bdf8", label="Train")
        ax.plot(ep, hist[va_key], marker="s", linewidth=2.2, linestyle="--", color="#22c55e", label="Validation")

        ax.set_title(title, color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Epoch", color="#cbd5e1", fontsize=10)
        ax.set_ylabel(ylabel, color="#cbd5e1", fontsize=10)
        ax.set_xticks(ep)
        ax.tick_params(colors="#cbd5e1")
        ax.grid(True, linestyle="--", alpha=0.18, color="#94a3b8")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

    fig.suptitle(
        "Dual-Head Pure-Python TF-IDF Ensemble — Training & Validation Curves",
        color="#ffffff", fontsize=14, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=180, facecolor="#0f172a")
    print(f"Saved training curves plot to {out_path}")
    plt.show()


def load_combined():
    kaggle_rows, amazon_rows = [], []

    with open(KAGGLE_PATH, mode="r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        text_col = "text_" if "text_" in cols else next(c for c in cols if "text" in c.lower())
        label_col = "label" if "label" in cols else next(c for c in cols if "label" in c.lower())
        cat_col = "category" if "category" in cols else next(c for c in cols if "cat" in c.lower())
        for r in reader:
            lbl = str(r.get(label_col, "")).strip().upper()
            if lbl in ("CG", "OR"):
                kaggle_rows.append((
                    r.get(text_col, ""),
                    r.get(cat_col, "Unknown"),
                    "U",
                    str(r.get("rating", "U")).strip() or "U",
                    1 if lbl == "CG" else 0,
                    "kaggle",
                    "",
                ))

    with open(AMAZON_PATH, mode="r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for r in reader:
            lbl = str(r.get("LABEL", "")).strip().lower()
            if lbl in ("fake", "genuine"):
                title = r.get("REVIEW_TITLE", "")
                txt = f"{title} {r.get('REVIEW_TEXT', '')}"
                amazon_rows.append((
                    txt,
                    r.get("PRODUCT_CATEGORY", "Unknown"),
                    str(r.get("VERIFIED_PURCHASE", "U")).strip().upper(),
                    str(r.get("RATING", "U")).strip(),
                    1 if lbl == "fake" else 0,
                    "amazon",
                    title,
                ))
    return kaggle_rows, amazon_rows


def main():
    print("Loading datasets...")
    kaggle_rows, amazon_rows = load_combined()

    random.Random(42).shuffle(kaggle_rows)
    random.Random(42).shuffle(amazon_rows)

    k_split = int(len(kaggle_rows) * 0.85)
    a_split = int(len(amazon_rows) * 0.85)

    k_train, k_test = kaggle_rows[:k_split], kaggle_rows[k_split:]
    a_train, a_test = amazon_rows[:a_split], amazon_rows[a_split:]

    print(f"Kaggle -> Train: {len(k_train)} | Val/Test: {len(k_test)}")
    print(f"Amazon -> Train: {len(a_train)} | Val/Test: {len(a_test)}")

    print("\nTraining Head 1 (Kaggle TF-IDF + Char 3-5 + Ensemble)...")
    k_feat_fn = lambda r: extract_text_features(r[0], r[1])
    k_idf, k_cached = build_tfidf_and_cache(k_train, k_feat_fn, min_df=2)
    k_val_cached = cache_with_idf(k_test, k_feat_fn, k_idf)

    k_lr, k_hist = train_adagrad_logistic(k_cached, k_val_cached, epochs=7, lr=0.70, reg=5e-6)
    k_pa = train_pa_svm(k_cached, k_val_cached, epochs=5, c_cap=0.5)
    text_head = {"idf": k_idf, "lr": k_lr, "pa": k_pa}

    print("\nTraining Head 2 (Amazon TF-IDF + Metadata + Ensemble)...")
    a_feat_fn = lambda r: extract_meta_features(r[0], r[1], r[2], r[3], r[6])
    a_idf, a_cached = build_tfidf_and_cache(a_train, a_feat_fn, min_df=3)
    a_val_cached = cache_with_idf(a_test, a_feat_fn, a_idf)

    a_lr, a_hist = train_adagrad_logistic(a_cached, a_val_cached, epochs=7, lr=0.45, reg=4e-5)
    a_pa = train_pa_svm(a_cached, a_val_cached, epochs=4, c_cap=0.25)
    meta_head = {"idf": a_idf, "lr": a_lr, "pa": a_pa}

    bundle = {
        "mode": "dual_ensemble",
        "text_head": text_head,
        "meta_head": meta_head,
        "weights": text_head["lr"]["weights"],
        "bias": text_head["lr"]["bias"],
        "history": {"kaggle": k_hist, "amazon": a_hist},
    }

    test_rows = k_test + a_test
    correct = {"all": 0, "kaggle": 0, "amazon": 0}
    total = {"all": 0, "kaggle": 0, "amazon": 0}
    tp = fp = fn = tn = 0

    for txt, cat, vp, rat, y, src, title in test_rows:
        prob = predict_proba_dual(bundle, txt, cat, vp, rat, title)
        pred = 1 if prob >= 0.5 else 0
        total["all"] += 1
        total[src] += 1
        if pred == y:
            correct["all"] += 1
            correct[src] += 1
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 1:
            fp += 1
        elif y == 1 and pred == 0:
            fn += 1
        else:
            tn += 1

    print("\n================ TF-IDF ENSEMBLE RESULTS ================")
    print(f"Overall Accuracy : {correct['all'] / total['all'] * 100:.2f}% (n={total['all']})")
    print(f"Kaggle  Accuracy : {correct['kaggle'] / total['kaggle'] * 100:.2f}% (n={total['kaggle']})")
    print(f"Amazon  Accuracy : {correct['amazon'] / total['amazon'] * 100:.2f}% (n={total['amazon']})")
    print(f"Confusion Matrix : TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    print_classification_report(tp, fp, fn, tn, title="Combined Classification Report")

    with open(MODEL_OUT, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\nSaved TF-IDF ensemble to {MODEL_OUT}")

    plot_training_curves(k_hist, a_hist, CURVES_OUT)


if __name__ == "__main__":
    main()