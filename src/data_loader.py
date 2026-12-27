import pandas as pd
from src.config import RAW_DATA_PATH, PROCESSED_DATA_PATH


def load_data() -> pd.DataFrame:
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_DATA_PATH}")

    return pd.read_excel(RAW_DATA_PATH, engine="openpyxl")


def load_processed_data() -> pd.DataFrame:
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {PROCESSED_DATA_PATH}"
        )

    df = pd.read_csv(PROCESSED_DATA_PATH, dtype={"InvoiceNo": "string"})

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["CustomerID"] = df["CustomerID"].astype("Int64")

    return df

def get_data_quality_report(df: pd.DataFrame) -> None:
    print("\n************* DATASET OVERVIEW *************")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\n************* DATA TYPES *************")
    print(df.dtypes)

    print("\n************* MISSING VALUES *************")
    print(df.isnull().sum())

    print("\n************* DUPLICATES *************")
    print(f"Duplicate rows: {df.duplicated().sum()}")

    print("\n************* STATISTICAL SUMMARY *************")
    print(df.describe(include="all"))