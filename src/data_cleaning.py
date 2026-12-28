import pandas as pd
from src.config import PROCESSED_DATA_PATH

def save_cleaned_data(df: pd.DataFrame) -> None:
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(PROCESSED_DATA_PATH, index=False)

    print(f"Cleaned dataset saved to: {PROCESSED_DATA_PATH}")

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df = convert_data_types(df)
    df = remove_non_product_rows(df)
    df = apply_cancellations(df)
    df = remove_invalid_transactions(df)
    df = calculate_total_price(df)

    return df

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates().copy()

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(subset=["CustomerID"]).copy()

def convert_data_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["CustomerID"] = df["CustomerID"].astype("Int64")

    return df

def get_cancelled_invoices(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["InvoiceNo"].astype(str).str.startswith("C")].copy()


def remove_cancelled_invoices(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df["InvoiceNo"].astype(str).str.startswith("C")].copy()

NON_PRODUCT_CODES = {"POST", "DOT", "M", "C2", "BANK CHARGES", "PADS"}

def remove_non_product_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df["StockCode"].astype(str).isin(NON_PRODUCT_CODES)].copy()

def apply_cancellations(df: pd.DataFrame) -> pd.DataFrame:
    is_cancel = df["InvoiceNo"].astype(str).str.startswith("C")
    purchases = df[~is_cancel].sort_values("InvoiceDate", kind="stable").copy()
    cancels = df[is_cancel].sort_values("InvoiceDate", kind="stable")

    rows_by_key = purchases.groupby(["CustomerID", "StockCode"], sort=False).indices
    quantity = purchases["Quantity"].to_numpy().copy()
    dates = purchases["InvoiceDate"].to_numpy()

    for row in cancels.itertuples():
        remaining = -row.Quantity
        for i in reversed(rows_by_key.get((row.CustomerID, row.StockCode), [])):
            if remaining <= 0:
                break
            if dates[i] > row.InvoiceDate.to_datetime64():
                continue
            used = min(quantity[i], remaining)
            quantity[i] -= used
            remaining -= used

    purchases["Quantity"] = quantity
    return purchases

def remove_invalid_transactions(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()

def calculate_total_price(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    return df