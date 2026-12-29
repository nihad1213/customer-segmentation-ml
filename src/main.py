from src.data_loader import load_data
from src.data_cleaning import clean_data, save_cleaned_data
from src.rfm import build_rfm, scale_rfm, save_rfm
from src.clustering import (
    evaluate_k, fit_kmeans, plot_k_selection, profile_clusters, save_segments
)

N_CLUSTERS = 4


def main():
    df = clean_data(load_data())
    save_cleaned_data(df)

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


if __name__ == "__main__":
    main() 