# DAX measures — Review Intelligence

Tables: `reviews_scored` (one row per review: `review_id, product, category, rating, date,
model_sentiment, sentiment_score, theme_id, is_feature_request, urgency, text`),
`themes` (`theme_id, label, size, avg_sentiment, avg_rating`), `Date`.

## Volume & sentiment
```DAX
Reviews          = DISTINCTCOUNT ( reviews_scored[review_id] )
Positive %       = DIVIDE ( CALCULATE ( [Reviews], reviews_scored[model_sentiment] = "positive" ), [Reviews] )
Avg Sentiment    = AVERAGE ( reviews_scored[sentiment_score] )          -- range -1..1
% Negative       = DIVIDE ( CALCULATE ( [Reviews], reviews_scored[sentiment_score] < -0.2 ), [Reviews] )
Avg Rating       = AVERAGE ( reviews_scored[rating] )
```

## Action queue
```DAX
Urgent Reviews   = CALCULATE ( [Reviews], reviews_scored[urgency] > 0 )
Feature Requests = CALCULATE ( [Reviews], reviews_scored[is_feature_request] = TRUE() )
Urgent %         = DIVIDE ( [Urgent Reviews], [Reviews] )
```

## Aspect / theme helpers
```DAX
Theme Size       = SUM ( themes[size] )
Theme Sentiment  = AVERAGE ( themes[avg_sentiment] )
```
Use `sentiment_score` on a diverging color scale (bad `#fb7185` → good `#34d399`).