import pandas as pd

import src.data_cleaning as dc
from src.data_cleaning import save_cleaned_data

def test_remove_duplicates():

    df = pd.DataFrame({
        "InvoiceNo": ["536365", "536365", "536366"],
        "Quantity": [2, 2, 3],
        "UnitPrice": [10.0, 10.0, 15.0]
    })

    result = dc.remove_duplicates(df)

    assert len(result) == 2
    assert result.duplicated().sum() == 0
    assert len(df) == 3

def test_handle_missing_values():

    df = pd.DataFrame({
        "InvoiceNo": ["536365", "536366", "536367"],
        "CustomerID": [17850.0, None, 13047.0],
        "Description": ["Product A", "Product B", None]
    })

    result = dc.handle_missing_values(df)

    assert result["CustomerID"].isnull().sum() == 0
    assert result["Description"].isnull().sum() == 1
    assert len(result) == 2
    assert len(df) == 3


def test_convert_data_types():

    df = pd.DataFrame({
        "InvoiceDate": ["2010-12-01 08:26:00", "2010-12-01 08:28:00"],
        "CustomerID": [17850.0, 13047.0]
    })

    result = dc.convert_data_types(df)

    assert pd.api.types.is_datetime64_any_dtype(result["InvoiceDate"])
    assert str(result["CustomerID"].dtype) == "Int64"

    assert len(df) == len(result)

def test_get_cancelled_invoices():

    df = pd.DataFrame({
        "InvoiceNo": ["536365", "C536379", "536366", "C536380"],
        "Quantity": [2, -1, 3, -2]
    })

    result = dc.get_cancelled_invoices(df)

    assert len(result) == 2
    assert all(result["InvoiceNo"].str.startswith("C"))

def test_remove_cancelled_invoices():

    df = pd.DataFrame({
        "InvoiceNo": ["536365", "C536379", "536366", "C536380"],
        "Quantity": [2, -1, 3, -2]
    })

    result = dc.remove_cancelled_invoices(df)

    assert len(result) == 2
    assert not result["InvoiceNo"].str.startswith("C").any()
    assert len(df) == 4

def test_remove_invalid_transactions():

    df = pd.DataFrame({
        "InvoiceNo": ["536365", "536366", "536367", "536368"],
        "Quantity": [2, -1, 3, 0],
        "UnitPrice": [10.0, 15.0, 0.0, 20.0]
    })

    result = dc.remove_invalid_transactions(df)

    assert len(result) == 1
    assert (result["Quantity"] > 0).all()
    assert (result["UnitPrice"] > 0).all()
    assert len(df) == 4

def test_calculate_total_price():

    df = pd.DataFrame({
        "Quantity": [2, 3, 5],
        "UnitPrice": [10.0, 15.0, 20.0]
    })

    result = dc.calculate_total_price(df)

    assert "TotalPrice" in result.columns
    assert result["TotalPrice"].tolist() == [20.0, 45.0, 100.0]

    assert "TotalPrice" not in df.columns


def test_clean_data():

    df = pd.DataFrame({
        "InvoiceNo": [
            "536365",
            "536365",
            "C536379",
            "536366",
            "536367",
            "536368"
        ],
        "StockCode": ["A", "A", "B", "C", "D", "E"],
        "Description": [
            "Product A",
            "Product A",
            "Product B",
            "Product C",
            "Product D",
            "Product E"
        ],
        "Quantity": [2, 2, -1, 3, 0, 5],
        "InvoiceDate": [
            "2010-12-01 08:26:00",
            "2010-12-01 08:26:00",
            "2010-12-01 08:30:00",
            "2010-12-01 08:35:00",
            "2010-12-01 08:40:00",
            "2010-12-01 08:45:00"
        ],
        "UnitPrice": [10.0, 10.0, 15.0, 15.0, 20.0, 0.0],
        "CustomerID": [17850.0, 17850.0, 17850.0, 13047.0, 13047.0, 13047.0],
        "Country": ["United Kingdom"] * 6
    })

    result = dc.clean_data(df)

    assert len(result) == 2
    assert result.iloc[0]["InvoiceNo"] == "536365"
    assert result.iloc[0]["TotalPrice"] == 20.0
    assert pd.api.types.is_datetime64_any_dtype(result["InvoiceDate"])
    assert str(result["CustomerID"].dtype) == "Int64"

    assert len(df) == 6
    assert "TotalPrice" not in df.columns

def test_save_cleaned_data(monkeypatch, tmp_path):
    output_path = tmp_path / "processed" / "cleaned.csv"

    monkeypatch.setattr(
        "src.data_cleaning.PROCESSED_DATA_PATH",
        output_path
    )

    df = pd.DataFrame({
        "InvoiceNo": pd.Series(["536365", "536366"], dtype="string"),
        "CustomerID": [17850, 13047],
        "TotalPrice": [20.0, 45.0]
    })

    save_cleaned_data(df)

    assert output_path.exists()

    saved_df = pd.read_csv(
        output_path,
        dtype={"InvoiceNo": "string"}
    )

    pd.testing.assert_frame_equal(saved_df, df)