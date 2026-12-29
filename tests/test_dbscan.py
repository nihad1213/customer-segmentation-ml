import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

import src.dbscan as dbscan


def make_scaled():
    values = [0.0, 0.1, 0.2, 5.0, 5.1, 5.2, 20.0]
    return pd.DataFrame({
        "Recency": values,
        "Frequency": values,
        "Monetary": values
    })


def test_fit_dbscan():

    labels = dbscan.fit_dbscan(make_scaled(), eps=0.5, min_samples=3)

    assert labels.tolist() == [0, 0, 0, 1, 1, 1, -1]


def test_evaluate_dbscan():

    result = dbscan.evaluate_dbscan(make_scaled(), [0.5, 100.0], [3])

    assert result["clusters"].tolist() == [2, 1]
    assert np.isclose(result.loc[0, "noise_percent"], 100 / 7)
    assert result.loc[0, "silhouette"] > 0.9
    assert np.isnan(result.loc[1, "silhouette"])


def test_plot_k_distance(monkeypatch, tmp_path):
    monkeypatch.setattr("src.dbscan.REPORTS_DIR", tmp_path)

    dbscan.plot_k_distance(make_scaled(), 3)

    assert (tmp_path / "dbscan_k_distance.png").exists()