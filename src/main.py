from src.data_loader import load_data
from src.data_cleaning import clean_data, save_cleaned_data

def main():
    df = load_data()
    cleaned_df = clean_data(df)
    save_cleaned_data(cleaned_df)

if __name__ == "__main__":
    main()