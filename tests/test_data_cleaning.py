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

