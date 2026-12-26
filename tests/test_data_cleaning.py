import pandas as pd

import src.data_cleaning as dc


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