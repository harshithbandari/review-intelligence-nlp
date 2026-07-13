"""
Generate a realistic product-review dataset for the Review Intelligence pipeline.

Reviews are composed from real review *aspects* (shipping, quality, price, sizing,
support, battery, packaging) crossed with sentiment, plus feature-request phrasing,
shared neutral filler, mixed-sentiment clauses, and rating noise. That gives the
unsupervised model real latent themes to discover and keeps the sentiment task
realistically hard (a perfectly separable dataset would give a misleading ~100%).

Synthetic but modeled on the structure of the public Amazon Reviews and Olist
review datasets (columns: review_id, product, category, rating, date, text).
"""
import csv
import os
import random
from datetime import date, timedelta

random.seed(7)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "data")
os.makedirs(OUT, exist_ok=True)

PRODUCTS = [
    ("Aurora Wireless Earbuds", "Electronics"),
    ("Nomad Backpack 30L", "Bags"),
    ("PeakFit Running Shoes", "Apparel"),
    ("BrewMax Coffee Maker", "Home & Kitchen"),
    ("LumiDesk LED Lamp", "Home & Kitchen"),
    ("TrailPro Water Bottle", "Sports & Outdoors"),
    ("SilkTouch Face Serum", "Beauty"),
    ("PowerCore 20K Charger", "Electronics"),
]

ASPECTS = {
    "shipping": (
        ["shipping was fast and arrived a day early",
         "delivery was quick and well tracked",
         "arrived on time and the courier was great"],
        ["shipping took three weeks and tracking never updated",
         "delivery was late and the package was left in the rain",
         "it took forever to arrive and arrived damaged in transit"]),
    "quality": (
        ["the build quality feels premium and solid",
         "excellent quality, sturdy and well made",
         "materials feel durable and high quality"],
        ["the quality is cheap and it broke after a week",
         "poor build quality, it feels flimsy and fell apart",
         "stopped working after a few days, clearly defective"]),
    "price": (
        ["great value for the price, worth every penny",
         "affordable and does exactly what it should",
         "reasonably priced for what you get"],
        ["overpriced for what it is, not worth the money",
         "too expensive and the value just is not there",
         "way too pricey compared to competitors"]),
    "sizing": (
        ["the fit is perfect and true to size",
         "sizing was accurate and comfortable",
         "fits great, exactly as described"],
        ["the sizing runs small and does not fit right",
         "fit is off, way too tight and uncomfortable",
         "size chart is wrong, had to return it"]),
    "support": (
        ["customer support was helpful and responsive",
         "support resolved my issue quickly and kindly",
         "great service, they answered within an hour"],
        ["customer service never responded to my emails",
         "support was useless and refused a refund",
         "terrible service, waited days with no reply"]),
    "battery": (
        ["battery life is amazing and lasts all day",
         "the battery holds a charge for hours, very impressed",
         "long battery life and charges fast"],
        ["the battery drains in an hour and barely charges",
         "battery life is awful and dies constantly",
         "charging stopped working and the battery is dead"]),
    "packaging": (
        ["packaging was neat and eco friendly",
         "came in tidy recyclable packaging",
         "well packaged and protected"],
        ["packaging was wasteful with tons of plastic",
         "the box was crushed and packaging was a mess",
         "excessive packaging, very wasteful"]),
}

FEATURE_REQUESTS = [
    "I wish it came in more colors",
    "it would be great if you added a mobile app",
    "please add a longer cable in the box",
    "would be nice to have a carrying case included",
    "it needs a louder alarm and a timer feature",
    "should have a waterproof version",
    "hope a future model adds bluetooth 5.3",
]

URGENT_TAILS = [
    " it is a safety hazard and overheated dangerously.",
    " I want a full refund immediately.",
    " this is completely unusable and defective.",
    " it caught fire, do not buy this.",
]

# Neutral/ambiguous filler shared across BOTH classes -> overlapping vocabulary
# so the sentiment classifier can't trivially separate the data.
NEUTRAL_FILLER = [
    "I bought this last month for my daily commute",
    "ordered it during a sale and used it a few times",
    "this was my second purchase from this brand",
    "I had high expectations going in",
    "honestly it is fine, nothing special either way",
    "it does the job most of the time",
    "not sure I would buy it again but we will see",
    "my partner picked it and I have mixed feelings",
    "it is okay for the price I suppose",
    "gave it a couple of weeks before writing this",
]


def rating_for(polarity):
    if polarity == "pos":
        return random.choices([5, 4, 3], weights=[60, 30, 10])[0]
    return random.choices([1, 2, 3], weights=[55, 33, 12])[0]


def build(n=6000):
    start = date(2023, 1, 1)
    rows = []
    for i in range(1, n + 1):
        product, category = random.choice(PRODUCTS)
        polarity = random.choices(["pos", "neg"], weights=[62, 38])[0]
        aspect = random.choice(list(ASPECTS.keys()))
        pos_t, neg_t = ASPECTS[aspect]
        text = random.choice(pos_t if polarity == "pos" else neg_t)
        # ~30% open with shared neutral filler
        if random.random() < 0.30:
            text = random.choice(NEUTRAL_FILLER) + ". " + text
        # ~35% stack a second same-polarity aspect
        if random.random() < 0.35:
            a2 = random.choice(list(ASPECTS.keys()))
            p2, n2 = ASPECTS[a2]
            text += ". " + random.choice(p2 if polarity == "pos" else n2)
        # ~16% genuinely MIXED: append an opposing-sentiment clause
        if random.random() < 0.16:
            a3 = random.choice(list(ASPECTS.keys()))
            p3, n3 = ASPECTS[a3]
            text += ", but " + random.choice(n3 if polarity == "pos" else p3)
        # ~12% carry a feature request
        if random.random() < 0.12:
            text += ". " + random.choice(FEATURE_REQUESTS)
        # some negative reviews are urgent
        if polarity == "neg" and random.random() < 0.18:
            text += random.choice(URGENT_TAILS)
        # Rating noise: ~9% rate inconsistently with their text, so the
        # star-derived weak label is imperfect, as in real marketplace data.
        if random.random() < 0.09:
            rating = rating_for("neg" if polarity == "pos" else "pos")
        else:
            rating = rating_for(polarity)
        d = start + timedelta(days=random.randint(0, 730))
        rows.append({"review_id": i, "product": product, "category": category,
                     "rating": rating, "date": d.isoformat(),
                     "text": text[0].upper() + text[1:]})
    path = os.path.join(OUT, "reviews.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows):,} reviews to {path}")


if __name__ == "__main__":
    build()
