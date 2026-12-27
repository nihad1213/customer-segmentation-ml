import pandas as pd
from src.config import PROCESSED_DATA_PATH


def load_cleaned_data() -> pd.DataFrame:
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {PROCESSED_DATA_PATH}")

    df = pd.read_csv(PROCESSED_DATA_PATH,dtype={"InvoiceNo": "string"})

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["CustomerID"] = df["CustomerID"].astype("Int64")

    return df


def save_cleaned_data(df: pd.DataFrame) -> None:
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(PROCESSED_DATA_PATH, index=False)

    print(f"Cleaned dataset saved to: {PROCESSED_DATA_PATH}")

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df = convert_data_types(df)
    df = remove_cancelled_invoices(df)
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

def remove_invalid_transactions(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()

def calculate_total_price(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    return df