import pandas as pd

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

def remove_invalid_transactions(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()

def calculate_total_price(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    return df