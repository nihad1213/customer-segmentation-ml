import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

import src.clustering as clustering


def make_scaled():
    return pd.DataFrame({
        "Recency": [-1.0, -1.1, -0.9, 1.0, 1.1, 0.9],
        "Frequency": [1.0, 1.1, 0.9, -1.0, -1.1, -0.9],
        "Monetary": [1.0, 0.9, 1.1, -1.0, -0.9, -1.1]
    })


def test_fit_kmeans():

    labels = clustering.fit_kmeans(make_scaled(), 2).labels_

    assert len(set(labels[:3])) == 1
    assert len(set(labels[3:])) == 1
    assert labels[0] != labels[3]


def test_evaluate_k():

    scores = clustering.evaluate_k(make_scaled(), range(2, 5))

    assert scores.index.tolist() == [2, 3, 4]
    assert scores["silhouette"].idxmax() == 2
    assert scores["inertia"].is_monotonic_decreasing


def test_plot_k_selection(monkeypatch, tmp_path):
    monkeypatch.setattr("src.clustering.REPORTS_DIR", tmp_path)

    clustering.plot_k_selection(
        clustering.evaluate_k(make_scaled(), range(2, 5))
    )

    assert (tmp_path / "kmeans_k_selection.png").exists()


def test_profile_clusters():

    rfm = pd.DataFrame({
        "Recency": [1, 3, 100],
        "Frequency": [5, 7, 1],
        "Monetary": [400.0, 500.0, 100.0]
    })

    profile = clustering.profile_clusters(rfm, [0, 0, 1])

    assert profile["Customers"].tolist() == [2, 1]
    assert profile["RevenueShare"].tolist() == pytest.approx([90.0, 10.0])
    assert profile.loc[0, "Monetary"] == 450.0


def test_save_segments(monkeypatch, tmp_path):
    path = tmp_path / "processed" / "segments.csv"
    monkeypatch.setattr("src.clustering.SEGMENTS_DATA_PATH", path)

    clustering.save_segments(make_scaled(), [0, 0, 0, 1, 1, 1])

    assert pd.read_csv(path)["Cluster"].tolist() == [0, 0, 0, 1, 1, 1]