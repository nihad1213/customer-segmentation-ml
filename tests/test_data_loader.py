import pandas as pd
import pytest

import src.data_loader as dl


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