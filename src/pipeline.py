"""
Review Intelligence pipeline.

Turns thousands of free-text product reviews into structured insight:

  1. Clean the text.
  2. Sentiment: train a TF-IDF + Logistic Regression classifier using the star
     rating as a weak label (>=4 -> positive, <=2 -> negative), report held-out
     accuracy, and also keep a transparent lexicon score as a sanity check.
  3. Themes: TF-IDF + KMeans to discover latent topics; label each cluster by
     its top terms and pull representative reviews.
  4. Intent tags: rule-based complaint vs. feature-request detection.
  5. Urgency: score reviews that are negative AND contain risk/urgency signals.
  6. Aspect breakdown: keyword-based tagging (shipping, quality, price, ...)
     with average sentiment per aspect.

Outputs: outputs/results.json, outputs/themes.csv, outputs/reviews_scored.csv,
charts, and dashboard/data.js for the interactive dashboard.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from textutils import clean_tokens, lexicon_label, STOPWORDS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "reviews.csv")
OUT = os.path.join(ROOT, "outputs")
DASH = os.path.join(ROOT, "dashboard")

ASPECT_KEYWORDS = {
    "shipping / delivery": ["shipping", "delivery", "arrived", "courier", "tracking", "transit"],
    "quality / durability": ["quality", "build", "durable", "flimsy", "broke", "defective", "material"],
    "price / value": ["price", "value", "expensive", "overpriced", "affordable", "worth", "money", "pricey"],
    "sizing / fit": ["sizing", "size", "fit", "tight", "small"],
    "customer support": ["support", "service", "refund", "responded", "reply", "customer"],
    "battery / charging": ["battery", "charge", "charging", "drains"],
    "packaging": ["packaging", "box", "package", "wasteful"],
}
FEATURE_REQUEST_CUES = [
    "wish", "would be nice", "would be great", "please add", "should have",
    "it needs", "needs a", "hope", "add a", "add an", "in a future",
]
URGENT_CUES = [
    "refund", "hazard", "dangerous", "unusable", "defective", "caught fire",
    "safety", "overheat", "broke", "stopped working", "never responded",
]


def load():
    df = pd.read_csv(DATA)
    df["text"] = df["text"].astype(str)
    df["clean"] = df["text"].apply(lambda t: " ".join(clean_tokens(t)))
    return df


def train_sentiment(df):
    """TF-IDF + LogisticRegression, weakly labeled by star rating."""
    labeled = df[df["rating"] != 3].copy()
    labeled["label"] = np.where(labeled["rating"] >= 4, "positive", "negative")
    X_tr, X_te, y_tr, y_te = train_test_split(
        labeled["clean"], labeled["label"], test_size=0.25,
        random_state=42, stratify=labeled["label"])
    vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2),
                          stop_words=list(STOPWORDS))
    Xtr = vec.fit_transform(X_tr)
    Xte = vec.transform(X_te)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(Xtr, y_tr)
    acc = clf.score(Xte, y_te)
    report = classification_report(y_te, clf.predict(Xte), output_dict=True)
    df["model_sentiment"] = clf.predict(vec.transform(df["clean"]))
    proba = clf.predict_proba(vec.transform(df["clean"]))
    pos_idx = list(clf.classes_).index("positive")
    df["sentiment_score"] = proba[:, pos_idx] * 2 - 1  # -> [-1, 1]
    df["lexicon_sentiment"] = df["text"].apply(lexicon_label)
    return acc, report


def _theme_label(top_terms):
    # Score each aspect by the position of its best-matching top term
    # (term 0 is the strongest), so a cluster dominated by "packaging" is
    # labelled packaging even if a weaker term also matches another aspect.
    best_aspect, best_rank = None, 99
    for rank, term in enumerate(top_terms):
        for aspect, kws in ASPECT_KEYWORDS.items():
            if any(k in term for k in kws) and rank < best_rank:
                best_aspect, best_rank = aspect, rank
    return best_aspect or top_terms[0]


def discover_themes(df, k=8):
    vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), min_df=5,
                          stop_words=list(STOPWORDS))
    X = vec.fit_transform(df["clean"])
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["theme_id"] = km.fit_predict(X)
    terms = np.array(vec.get_feature_names_out())
    centers = km.cluster_centers_
    theme_rows = []
    for cid in range(k):
        top_terms = terms[centers[cid].argsort()[::-1][:6]]
        sub = df[df["theme_id"] == cid]
        sims = np.asarray(X[sub.index] @ centers[cid]).ravel()
        reps = sub.iloc[np.argsort(sims)[::-1][:3]]["text"].tolist()
        theme_rows.append({
            "theme_id": int(cid),
            "label": _theme_label(top_terms),
            "top_terms": ", ".join(top_terms),
            "size": int(len(sub)),
            "avg_sentiment": round(float(sub["sentiment_score"].mean()), 3),
            "avg_rating": round(float(sub["rating"].mean()), 2),
            "examples": reps,
        })
    theme_rows.sort(key=lambda r: r["size"], reverse=True)
    return theme_rows


def tag_intents(df):
    def is_feature_request(t):
        tl = t.lower()
        return any(c in tl for c in FEATURE_REQUEST_CUES)
    df["is_feature_request"] = df["text"].apply(is_feature_request)

    def urgency(row):
        tl = row["text"].lower()
        cues = sum(1 for c in URGENT_CUES if c in tl)
        neg = row["sentiment_score"] < -0.2
        score = cues + (1 if neg else 0)
        return int(score) if neg or cues else 0
    df["urgency"] = df.apply(urgency, axis=1)


def aspect_breakdown(df):
    rows = []
    for aspect, kws in ASPECT_KEYWORDS.items():
        pat = re.compile(r"\b(?:" + "|".join(map(re.escape, kws)) + r")\b", re.I)
        mask = df["text"].str.contains(pat)
        sub = df[mask]
        if len(sub) == 0:
            continue
        rows.append({
            "aspect": aspect,
            "mentions": int(len(sub)),
            "avg_sentiment": round(float(sub["sentiment_score"].mean()), 3),
            "pct_negative": round(float((sub["sentiment_score"] < -0.2).mean()) * 100, 1),
        })
    rows.sort(key=lambda r: r["avg_sentiment"])
    return rows


def make_charts(df, themes, aspects):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25})

    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["model_sentiment"].value_counts()
    ax.bar(counts.index, counts.values, color=["#16a34a", "#dc2626"])
    ax.set_title("Predicted sentiment distribution"); ax.set_ylabel("reviews")
    fig.tight_layout(); fig.savefig("/tmp/rev_sentiment.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    a = aspects
    ax.barh([r["aspect"] for r in a][::-1], [r["avg_sentiment"] for r in a][::-1],
            color=["#dc2626" if r["avg_sentiment"] < 0 else "#16a34a" for r in a][::-1])
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_title("Average sentiment by aspect"); ax.set_xlabel("avg sentiment (-1..1)")
    fig.tight_layout(); fig.savefig("/tmp/rev_aspects.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([t["label"] for t in themes][::-1], [t["size"] for t in themes][::-1],
            color="#2563eb")
    ax.set_title("Discovered themes by volume"); ax.set_xlabel("reviews")
    fig.tight_layout(); fig.savefig("/tmp/rev_themes.png"); plt.close(fig)


def run():
    os.makedirs(OUT, exist_ok=True)
    df = load()
    print(f"Loaded {len(df):,} reviews")
    acc, report = train_sentiment(df)
    print(f"Sentiment model held-out accuracy: {acc:.3f}")
    themes = discover_themes(df)
    tag_intents(df)
    aspects = aspect_breakdown(df)
    make_charts(df, themes, aspects)

    urgent = (df[df["urgency"] > 0].sort_values("urgency", ascending=False)
              .head(10)[["review_id", "product", "rating", "urgency", "text"]])

    results = {
        "n_reviews": int(len(df)),
        "sentiment_model_accuracy": round(float(acc), 3),
        "sentiment_precision_negative": round(report["negative"]["precision"], 3),
        "sentiment_recall_negative": round(report["negative"]["recall"], 3),
        "pct_positive": round(float((df["model_sentiment"] == "positive").mean()) * 100, 1),
        "n_feature_requests": int(df["is_feature_request"].sum()),
        "n_urgent": int((df["urgency"] > 0).sum()),
        "themes": themes,
        "aspects": aspects,
        "top_urgent": urgent.to_dict(orient="records"),
        "worst_aspect": aspects[0]["aspect"] if aspects else None,
    }

    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    pd.DataFrame([{k: v for k, v in t.items() if k != "examples"} for t in themes]) \
        .to_csv(os.path.join(OUT, "themes.csv"), index=False)
    df[["review_id", "product", "category", "rating", "date", "model_sentiment",
        "sentiment_score", "theme_id", "is_feature_request", "urgency", "text"]] \
        .to_csv(os.path.join(OUT, "reviews_scored.csv"), index=False)

    os.makedirs(DASH, exist_ok=True)
    with open(os.path.join(DASH, "data.js"), "w") as f:
        f.write("window.REVIEW_DATA = " + json.dumps(results) + ";")

    print(f"Feature requests: {results['n_feature_requests']:,} | "
          f"Urgent: {results['n_urgent']:,} | Worst aspect: {results['worst_aspect']}")
    return results


if __name__ == "__main__":
    run()
