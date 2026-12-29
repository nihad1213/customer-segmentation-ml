from src.data_loader import load_data
from src.data_cleaning import clean_data, save_cleaned_data
from src.rfm import build_rfm, scale_rfm, save_rfm
from src.clustering import (
    evaluate_k, fit_kmeans, plot_k_selection, profile_clusters, save_segments
)
from src.dbscan import plot_k_distance, evaluate_dbscan, fit_dbscan
from src import eda

N_CLUSTERS = 4
DBSCAN_EPS = 0.5
DBSCAN_MIN_SAMPLES = 10


def run_eda(df):
    eda.plot_quantity_distribution(df)
    eda.plot_quantity_boxplot(df)
    eda.plot_unit_price_distribution(df)
    eda.plot_unit_price_boxplot(df)
    eda.plot_customer_orders_distribution(df)
    eda.plot_customer_monetary_distribution(df)
    eda.plot_customer_monetary_boxplot(df)
    eda.plot_customer_recency_distribution(df)
    eda.plot_customer_recency_boxplot(df)


def main():
    df = clean_data(load_data())
    save_cleaned_data(df)
    run_eda(df)

    rfm = build_rfm(df)
    scaled = scale_rfm(rfm)
    save_rfm(rfm, scaled)

    print(rfm.describe().round(2))
    print("\nSkewness before:", rfm.skew().round(2).to_dict())
    print("Skewness after:", scaled.skew().round(2).to_dict())

    scores = evaluate_k(scaled)
    plot_k_selection(scores)
    print("\n", scores.round(3))

    labels = fit_kmeans(scaled, N_CLUSTERS).labels_
    save_segments(rfm, labels)
    print("\n", profile_clusters(rfm, labels).round(1))

    plot_k_distance(scaled, DBSCAN_MIN_SAMPLES)
    grid = evaluate_dbscan(scaled, [0.2, 0.3, 0.4, 0.5, 0.6, 0.8], [5, 10, 20])
    print("\n", grid.round(2).to_string(index=False))

    dbscan_labels = fit_dbscan(scaled, DBSCAN_EPS, DBSCAN_MIN_SAMPLES)
    print("\n", profile_clusters(rfm, dbscan_labels).round(1))


if __name__ == "__main__":
    main()