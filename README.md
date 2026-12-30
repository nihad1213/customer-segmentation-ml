# Customer Segmentation (Online Retail)

Grouping the customers of a UK-based online shop by purchasing behaviour, using its sales transactions (unsupervised learning).

**Dataset:** [Online Retail, UCI](https://archive.ics.uci.edu/dataset/352/online+retail). Place `Online Retail.xlsx` in `data/raw/`.

## How to Run

```bash
pip install -r requirements-dev.txt   # or requirements.txt to run without tests
python main.py
pytest -v
```

Results are written to `data/processed/` (CSV files) and `reports/` (charts).

## Methodology

1. **Cleaning:** removes duplicates, rows without a `CustomerID`, non-product codes (`POST`, `DOT`, `M`, `C2`, `BANK CHARGES`, `PADS`) and rows with a zero or negative price or quantity. Cancelled quantities are subtracted from the same customer's earlier purchases of the same product, starting with the most recent.
2. **RFM:** Recency (days since the last purchase), Frequency (number of invoices), Monetary (total spend, GBP).
3. **Preprocessing:** `log1p` and `StandardScaler`.
4. **Models:** K-Means (Elbow and Silhouette) and DBSCAN.

## Choosing the Number of Clusters

| k | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Silhouette | 0.433 | 0.340 | 0.337 | 0.318 | 0.313 |

The highest Silhouette score is at k=2, but two groups are not detailed enough for marketing. k=4 was chosen because its segments are easier to interpret.

![K selection](reports/kmeans_k_selection.png)

## Segments and Marketing Suggestions

4324 customers. R, F and M values are medians.

| Segment | Customers | R (days) | F | M (GBP) | Revenue share |
|---|---|---|---|---|---|
| VIP / Loyal | 707 (16%) | 8 | 10 | 3558 | 65.0% |
| Promising, cooling off | 1188 (27%) | 54 | 4 | 1304 | 23.3% |
| Recent, low activity | 843 (19%) | 18 | 2 | 440 | 5.3% |
| Dormant / Lost | 1586 (37%) | 180 | 1 | 287 | 6.4% |

**VIP / Loyal.** Goal: retention. Offer a loyalty programme, early access to new products and personalised offers. General discounts are not recommended, as these customers already buy.

**Promising, cooling off.** Goal: reactivation. Recommend products based on past purchases, run limited-time offers and offer free shipping above a set order value.

**Recent, low activity.** Goal: repeat purchases. Send a welcome email series, give a small discount on the second order and introduce popular products.

**Dormant / Lost.** Goal: win back at low cost. Run a "we miss you" campaign and seasonal offers. Reduce ad spend on those who do not respond.

These suggestions are hypotheses based on RFM profiles. Their effect should be verified with A/B tests.

## DBSCAN

`eps=0.5`, `min_samples=10`: 2 clusters, 77 noise points, Silhouette 0.30 (noise excluded).

The data forms a dense, continuous cloud, so DBSCAN does not separate clear segments. K-Means is therefore the main model. However, the 77 customers marked as noise (median M = 12394 GBP) generate 30.3% of revenue. They should be considered for a dedicated account manager and special terms.

## Limitations

- The data covers about one year (2010-12 to 2011-12), so seasonality cannot be compared across years.
- Sales without a `CustomerID` are excluded from the analysis.
- Cancellations of purchases made before the dataset period cannot be matched.
- The Silhouette score is about 0.34, so the boundaries between segments are not sharp.