# from src.data_loader import load_data
# from src.data_cleaning import clean_data, save_cleaned_data

# def main():
#     df = load_data()
#     cleaned_df = clean_data(df)
#     save_cleaned_data(cleaned_df)

# if __name__ == "__main__":
#     main()

import pandas as pd
from src.config import PROCESSED_DATA_PATH

df = pd.read_csv(
    PROCESSED_DATA_PATH,
    dtype={"InvoiceNo": "string"}
)

print("\n========== CLEANED DATASET ==========")

print(f"Shape: {df.shape}")

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATES ==========")
print(f"Duplicate rows: {df.duplicated().sum()}")

print("\n========== INVALID VALUES ==========")
print(f"Non-positive Quantity: {(df['Quantity'] <= 0).sum()}")
print(f"Non-positive UnitPrice: {(df['UnitPrice'] <= 0).sum()}")

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())