# Build the Review Intelligence report in Power BI

1. **Load** `outputs/reviews_scored.csv` and `outputs/themes.csv`; add a `Date` table (`CALENDARAUTO()`).
2. **Model:** relate `reviews_scored[theme_id]` → `themes[theme_id]`; relate `reviews_scored[date]` → `Date[Date]`.
3. **Measures:** paste from `dax_measures.md`.
4. **Theme:** View → Themes → Browse → `review_intelligence_theme.json`.
5. **Page 1 (Overview):** KPI cards (Reviews, Positive %, % Negative, Urgent Reviews, Feature Requests); a sentiment donut; a bar of themes by size colored by Theme Sentiment; a diverging bar of Avg Sentiment by aspect/category.
6. **Page 2 (Action Queue):** a table of reviews filtered to `urgency > 0`, sorted descending, with product / rating / urgency / text; slicers for product and category.

`index.html` (the live web dashboard) shows the exact target layout, rendered from the same computed metrics.