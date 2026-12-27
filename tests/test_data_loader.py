import pandas as pd
import pytest

import src.data_loader as dl


def test_load_processed_data(monkeypatch, tmp_path):
    fake_path = tmp_path / "processed" / "cleaned.csv"
    fake_path.parent.mkdir(parents=True)

    expected_df = pd.DataFrame({
        "InvoiceNo": ["536365", "536366"],
        "InvoiceDate": [
            "2010-12-01 08:26:00",
            "2010-12-01 08:28:00"
        ],
        "CustomerID": [17850, 13047],
        "Quantity": [2, 3],
        "UnitPrice": [10.0, 15.0],
        "TotalPrice": [20.0, 45.0]
    })

    expected_df.to_csv(fake_path, index=False)

    monkeypatch.setattr(dl, "PROCESSED_DATA_PATH", fake_path)

    result = dl.load_processed_data()

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2

    assert result["InvoiceNo"].dtype == "string"
    assert pd.api.types.is_datetime64_any_dtype(result["InvoiceDate"])
    assert str(result["CustomerID"].dtype) == "Int64"

    assert result["TotalPrice"].tolist() == [20.0, 45.0]

def test_load_processed_data_file_not_found(monkeypatch, tmp_path):
    fake_path = tmp_path / "missing.csv"

    monkeypatch.setattr(dl, "PROCESSED_DATA_PATH", fake_path)

    with pytest.raises(FileNotFoundError):
        dl.load_processed_data()

def test_load_data(monkeypatch, tmp_path):
    fake_path = tmp_path / "Online Retail.xlsx"
    fake_path.touch()

    expected_df = pd.DataFrame({
        "InvoiceNo": ["536365", "536366"],
        "Quantity": [2, 3],
        "UnitPrice": [10.0, 15.0]
    })

    def mock_read_excel(path, engine):
        return expected_df

    monkeypatch.setattr(dl, "RAW_DATA_PATH", fake_path)
    monkeypatch.setattr(pd, "read_excel", mock_read_excel)

    result = dl.load_data()

    assert isinstance(result, pd.DataFrame)
    assert result.equals(expected_df)


def test_load_data_file_not_found(monkeypatch, tmp_path):
    fake_path = tmp_path / "missing.xlsx"

    monkeypatch.setattr(dl, "RAW_DATA_PATH", fake_path)

    with pytest.raises(FileNotFoundError):
        dl.load_data()


def test_get_data_quality_report(capsys):
    df = pd.DataFrame({
        "InvoiceNo": ["536365", "536366"],
        "Quantity": [2, 3],
        "UnitPrice": [10.0, 15.0]
    })

    dl.get_data_quality_report(df)

    captured = capsys.readouterr()

    assert "DATASET OVERVIEW" in captured.out
    assert "DATA TYPES" in captured.out
    assert "MISSING VALUES" in captured.out
    assert "DUPLICATES" in captured.out
    assert "STATISTICAL SUMMARY" in captured.out