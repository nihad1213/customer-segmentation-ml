from src.data_loader import load_processed_data, get_data_quality_report


def main():
    df = load_processed_data()

    get_data_quality_report(df)


if __name__ == "__main__":
    main()