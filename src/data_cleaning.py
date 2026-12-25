import pandas as pd

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates().copy()

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(subset=["CustomerID"]).copy()