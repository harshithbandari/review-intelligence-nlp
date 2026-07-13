"""
Tests for the Review Intelligence pipeline components.

Run:  python -m pytest -q
Sentiment/lexicon and intent-tagging logic are tested directly; a small
smoke test runs the clustering + sentiment model end-to-end on a mini frame.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from textutils import lexicon_label, lexicon_score, clean_tokens  # noqa: E402
import pipeline  # noqa: E402


def test_lexicon_positive():
    assert lexicon_label("great quality, love it and it is durable") == "positive"


def test_lexicon_negative():
    assert lexicon_label("cheap and broke, terrible and defective") == "negative"


def test_lexicon_negation_flips():
    # "not great" should not read as positive
    assert lexicon_score("this is not great at all") <= 0


def test_clean_tokens_drops_stopwords():
    toks = clean_tokens("the battery is amazing and it lasts")
    assert "the" not in toks and "battery" in toks and "amazing" in toks


def test_feature_request_cue():
    df = pd.DataFrame({"text": ["I wish it had a case", "works fine"],
                       "sentiment_score": [0.1, 0.2]})
    pipeline.tag_intents(df)
    assert bool(df.loc[0, "is_feature_request"]) is True
    assert bool(df.loc[1, "is_feature_request"]) is False


def test_urgency_scoring():
    df = pd.DataFrame({
        "text": ["it is defective and I want a refund immediately",
                 "great product, very happy"],
        "sentiment_score": [-0.8, 0.7]})
    pipeline.tag_intents(df)
    assert df.loc[0, "urgency"] > 0
    assert df.loc[1, "urgency"] == 0


def test_end_to_end_smoke():
    # tiny synthetic frame exercises sentiment model + clustering + aspects
    pos = ["great quality and fast shipping"] * 30
    neg = ["cheap broke defective terrible refund"] * 30
    df = pd.DataFrame({
        "text": pos + neg,
        "rating": [5] * 30 + [1] * 30,
    })
    df["clean"] = df["text"].apply(lambda t: " ".join(clean_tokens(t)))
    acc, _ = pipeline.train_sentiment(df)
    assert 0.0 <= acc <= 1.0
    assert "model_sentiment" in df and "sentiment_score" in df
    themes = pipeline.discover_themes(df, k=2)
    assert len(themes) == 2
    aspects = pipeline.aspect_breakdown(df)
    assert any(a["aspect"] == "quality / durability" for a in aspects)
