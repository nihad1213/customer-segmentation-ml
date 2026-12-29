import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.config import REPORTS_DIR, SEGMENTS_DATA_PATH

RANDOM_STATE = 42


def fit_kmeans(scaled: pd.DataFrame, k: int) -> KMeans:
    return KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(scaled)


def evaluate_k(scaled: pd.DataFrame, k_values=range(2, 11)) -> pd.DataFrame:
    rows = []
    for k in k_values:
        model = fit_kmeans(scaled, k)
        rows.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(scaled, model.labels_),
        })

    return pd.DataFrame(rows).set_index("k")


def plot_k_selection(scores: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))

    left.plot(scores.index, scores["inertia"], marker="o")
    left.set(title="Elbow Method", xlabel="k", ylabel="Inertia")

    right.plot(scores.index, scores["silhouette"], marker="o")
    right.set(title="Silhouette Score", xlabel="k", ylabel="Score")

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "kmeans_k_selection.png", dpi=300)
    plt.close(fig)


def profile_clusters(rfm: pd.DataFrame, labels) -> pd.DataFrame:
    grouped = rfm.assign(Cluster=labels).groupby("Cluster")

    profile = grouped[["Recency", "Frequency", "Monetary"]].median()
    profile["Customers"] = grouped.size()
    profile["RevenueShare"] = grouped["Monetary"].sum() / rfm["Monetary"].sum() * 100

    return profile


def save_segments(rfm: pd.DataFrame, labels) -> None:
    SEGMENTS_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    rfm.assign(Cluster=labels).to_csv(SEGMENTS_DATA_PATH)