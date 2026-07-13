"""Text cleaning + a small lexicon sentiment scorer (no external API)."""
import re

STOPWORDS = set("""
a an the and or but if then else for to of in on at by with without from into
is are was were be been being it its this that these those i you he she they we
my your our their me him her them as so too very just also about over under more
most much many few some any not no nor only own same than out up down off again
""".split())

_TOKEN = re.compile(r"[a-z']+")

# Compact polarity lexicon. Small on purpose and fully inspectable.
POS = {
    "great", "excellent", "amazing", "perfect", "love", "loved", "premium",
    "sturdy", "durable", "fast", "quick", "helpful", "responsive", "affordable",
    "worth", "comfortable", "solid", "impressed", "recommend", "good", "best",
    "reasonable", "reliable", "long", "tidy", "neat", "kind",
}
NEG = {
    "cheap", "broke", "broken", "flimsy", "defective", "poor", "late", "damaged",
    "overpriced", "expensive", "useless", "terrible", "awful", "waste", "wasteful",
    "small", "tight", "wrong", "drains", "dead", "crushed", "hazard", "dangerous",
    "unusable", "return", "returned", "refund", "bad", "worst", "fell", "stopped",
    "never", "hate", "disappointed", "pricey", "broke",
}
NEGATORS = {"not", "no", "never", "hardly", "barely"}


def tokenize(text):
    return _TOKEN.findall(text.lower())


def clean_tokens(text):
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2]


def lexicon_score(text):
    """Return a sentiment score in [-1, 1] with simple negation handling."""
    toks = tokenize(text)
    score = 0
    for i, t in enumerate(toks):
        val = 0
        if t in POS:
            val = 1
        elif t in NEG:
            val = -1
        if val:
            # flip if a negator appears in the previous two tokens
            if any(toks[j] in NEGATORS for j in range(max(0, i - 2), i)):
                val = -val
            score += val
    if score > 0:
        return min(1.0, score / 3.0)
    if score < 0:
        return max(-1.0, score / 3.0)
    return 0.0


def lexicon_label(text):
    s = lexicon_score(text)
    if s > 0.15:
        return "positive"
    if s < -0.15:
        return "negative"
    return "neutral"
