import src.data_loader as dl

# Loading data and see report
df = dl.load_data()

dl.get_data_quality_report(df)