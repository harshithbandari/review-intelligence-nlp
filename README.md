# Review Intelligence — NLP Analyzer for Customer Reviews

### ▶ Live interactive dashboard: **https://harshithbandari.github.io/review-intelligence-nlp/**

An NLP pipeline that turns 6,000 free-text reviews into decisions — sentiment (87.9% accuracy), theme discovery, aspect-level sentiment, urgency triage and an auto-extracted feature backlog.

Every number on the dashboard is produced by the pipeline in this repo — nothing is hand-typed.

---

An end-to-end NLP pipeline that turns thousands of free-text product reviews into
decisions: **what customers feel, which themes drive complaints, what features
they're asking for, and which reviews need action today**. Built with **Python,
pandas, and scikit-learn** (TF-IDF, Logistic Regression, KMeans).

```
raw reviews -> clean text -> sentiment model -> theme clustering
            -> feature-request + urgency tagging -> aspect breakdown -> dashboard
```

Complements my other analytics projects (churn, patient no-show, demand
forecasting), which are all structured/tabular; this one works on **unstructured
text** and adds NLP and unsupervised learning.

## Key results (from the latest run on 6,000 reviews)

- **Sentiment model: 87.9% held-out accuracy** (TF-IDF 1–2 grams + Logistic
  Regression, *weakly supervised* by star rating — no manual labeling). Negative
  class precision 0.85 / recall 0.85. 62% of reviews are positive.
- **8 themes discovered unsupervised** with KMeans. Largest: customer support
  (1,651), packaging (868), quality/durability (784), battery/charging (695).
- **Aspect-based sentiment** ranks pain points: **packaging is the worst aspect**
  (avg sentiment −0.03, 47% negative), then sizing/fit (44% negative).
- **753 feature requests** and **2,294 urgent reviews** automatically flagged and
  prioritized, so a support team can act on the right ones first.

## Why this design

- **Weak supervision from star ratings.** Reviews come with a rating but not a
  clean sentiment label, so I derive labels from stars (≥4 positive, ≤2 negative)
  and train on those. That's how you get a labeled dataset for free — and it's a
  real interview talking point about noisy labels. The data deliberately contains
  ~9% rating noise and mixed reviews, which is why accuracy is a realistic ~88%
  rather than a suspicious 100%.
- **Unsupervised themes, then human-readable labels.** KMeans finds latent topics;
  each cluster is labeled by its strongest TF-IDF terms mapped to a business
  aspect, so the output reads like "packaging" not "cluster 3".
- **Rules where rules are right.** Feature-request and urgency detection use
  transparent keyword logic (e.g. "wish", "please add"; "refund", "defective",
  "safety hazard"), which is more auditable than a model for a support triage queue.
- **A transparent lexicon sentiment scorer** runs alongside the ML model as a
  sanity check / fallback when no training labels exist.

## Visuals

![Sentiment distribution](outputs/rev_sentiment.png)
![Sentiment by aspect](outputs/rev_aspects.png)
![Themes by volume](outputs/rev_themes.png)

An **interactive dashboard** (`dashboard/index.html`) summarizes KPIs, aspect
sentiment, themes with representative quotes, and the urgent-review queue. Open it
in any browser after running the pipeline.

## How to run

```bash
pip install -r requirements.txt
python src/generate_reviews.py     # builds data/reviews.csv (6,000 reviews)
python src/pipeline.py             # trains model, clusters, writes outputs + dashboard
python -m pytest -q                # 7 tests

# then open dashboard/index.html in a browser
```

## Files

| File | What it does |
|------|--------------|
| `src/generate_reviews.py` | Builds a realistic review dataset with latent themes, mixed sentiment, and rating noise |
| `src/textutils.py` | Tokenizing, stopwords, and a transparent lexicon sentiment scorer with negation handling |
| `src/pipeline.py` | Sentiment model, KMeans themes, feature-request/urgency tagging, aspect breakdown, charts, dashboard data |
| `dashboard/index.html` | Interactive summary dashboard (reads generated `data.js`) |
| `outputs/results.json` | All metrics from the latest run |
| `outputs/themes.csv`, `reviews_scored.csv` | Per-theme summary and per-review scores |
| `tests/test_pipeline.py` | Unit + smoke tests |

## Tech stack

Python, pandas, NumPy, scikit-learn (TfidfVectorizer, LogisticRegression, KMeans),
matplotlib, HTML/JS dashboard.

> Reviews are synthetic but modeled on the structure of the public **Amazon
> Reviews** and **Olist** review datasets (same columns and text patterns), so the
> pipeline runs unchanged on the real files — just point `generate_reviews` at a CSV.