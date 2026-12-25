import pandas as pd
from src.config import RAW_DATA_PATH

def load_data() -> pd.DataFrame:
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_DATA_PATH}")

    return pd.read_excel(RAW_DATA_PATH, engine="openpyxl")

