import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import RFM_DATA_PATH, RFM_SCALED_DATA_PATH

RFM_COLUMNS = ["Recency", "Frequency", "Monetary"]


def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = df.groupby("CustomerID").agg(
        LastPurchase=("InvoiceDate", "max"),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum"),
    )
    rfm["Recency"] = (reference_date - rfm["LastPurchase"]).dt.days

    return rfm[RFM_COLUMNS]


def scale_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    logged = np.log1p(rfm[RFM_COLUMNS])
    scaled = StandardScaler().fit_transform(logged)

    return pd.DataFrame(scaled, index=rfm.index, columns=RFM_COLUMNS)


def save_rfm(rfm: pd.DataFrame, scaled: pd.DataFrame) -> None:
    RFM_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    rfm.to_csv(RFM_DATA_PATH)
    scaled.to_csv(RFM_SCALED_DATA_PATH)