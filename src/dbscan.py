import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from src.config import REPORTS_DIR


def plot_k_distance(scaled: pd.DataFrame, min_samples: int) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    neighbors = NearestNeighbors(n_neighbors=min_samples).fit(scaled)
    distances, _ = neighbors.kneighbors(scaled)

    plt.figure(figsize=(10, 5))
    plt.plot(np.sort(distances[:, -1]))
    plt.title("K-Distance Plot")
    plt.xlabel("Customers (sorted)")
    plt.ylabel(f"Distance to neighbor {min_samples}")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "dbscan_k_distance.png", dpi=300)
    plt.close()


def fit_dbscan(scaled: pd.DataFrame, eps: float, min_samples: int) -> np.ndarray:
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(scaled)


def evaluate_dbscan(scaled: pd.DataFrame, eps_values, min_samples_values) -> pd.DataFrame:
    rows = []
    for min_samples in min_samples_values:
        for eps in eps_values:
            labels = fit_dbscan(scaled, eps, min_samples)
            core = labels != -1
            clusters = len(set(labels[core]))

            score = np.nan
            if 2 <= clusters < core.sum():
                score = silhouette_score(scaled[core], labels[core])

            rows.append({
                "eps": eps,
                "min_samples": min_samples,
                "clusters": clusters,
                "noise_percent": (~core).mean() * 100,
                "largest_percent": (
                    pd.Series(labels[core]).value_counts().max() / len(labels) * 100
                    if clusters else 0
                ),
                "silhouette": score,
            })

    return pd.DataFrame(rows)