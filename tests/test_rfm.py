import pandas as pd
import pytest

import src.data_cleaning as dc
import src.rfm as rfm_module


def make_df():
    return pd.DataFrame({
        "InvoiceNo": ["100", "100", "101", "102"],
        "CustomerID": [1, 1, 1, 2],
        "TotalPrice": [10.0, 20.0, 30.0, 50.0],
        "InvoiceDate": pd.to_datetime([
            "2011-01-02", "2011-01-02", "2011-01-10", "2011-01-01"
        ])
    })


def test_build_rfm():

    result = rfm_module.build_rfm(make_df())

    assert result.loc[1].tolist() == [1, 2, 60.0]
    assert result.loc[2].tolist() == [10, 1, 50.0]


def test_scale_rfm():

    rfm = rfm_module.build_rfm(make_df())

    result = rfm_module.scale_rfm(rfm)

    assert result.index.equals(rfm.index)
    assert result.mean().tolist() == pytest.approx([0, 0, 0], abs=1e-9)
    assert result.std(ddof=0).tolist() == pytest.approx([1, 1, 1])


def test_save_rfm(monkeypatch, tmp_path):
    rfm_path = tmp_path / "processed" / "rfm.csv"
    scaled_path = tmp_path / "processed" / "rfm_scaled.csv"
    monkeypatch.setattr("src.rfm.RFM_DATA_PATH", rfm_path)
    monkeypatch.setattr("src.rfm.RFM_SCALED_DATA_PATH", scaled_path)

    rfm = rfm_module.build_rfm(make_df())
    rfm_module.save_rfm(rfm, rfm_module.scale_rfm(rfm))

    assert rfm_path.exists()
    assert scaled_path.exists()


def test_remove_non_product_rows():

    df = pd.DataFrame({"StockCode": ["85123A", "POST", "M", 22423]})

    result = dc.remove_non_product_rows(df)

    assert result["StockCode"].tolist() == ["85123A", 22423]


def test_apply_cancellations():

    df = pd.DataFrame({
        "InvoiceNo": ["100", "101", "C102", "103"],
        "CustomerID": [1, 1, 1, 1],
        "StockCode": ["A", "A", "A", "A"],
        "Quantity": [5, 3, -4, 2],
        "InvoiceDate": pd.to_datetime([
            "2011-01-01", "2011-01-02", "2011-01-03", "2011-01-04"
        ])
    })

    result = dc.apply_cancellations(df)

    assert result["InvoiceNo"].tolist() == ["100", "101", "103"]
    assert result["Quantity"].tolist() == [4, 0, 2]
    assert df["Quantity"].tolist() == [5, 3, -4, 2]