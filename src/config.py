from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_DATA_PATH = RAW_DATA_DIR / "Online Retail.xlsx"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "online_retail_cleaned.csv"

REPORTS_DIR = PROJECT_ROOT / "reports"
RFM_DATA_PATH = PROCESSED_DATA_DIR / "rfm.csv"
RFM_SCALED_DATA_PATH = PROCESSED_DATA_DIR / "rfm_scaled.csv"
SEGMENTS_DATA_PATH = PROCESSED_DATA_DIR / "customer_segments.csv"