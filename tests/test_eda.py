import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

import src.eda as eda


def make_df():
    return pd.DataFrame({
        "InvoiceNo": ["100", "100", "101", "102", "103", "104", "105"],
        "CustomerID": [1, 1, 1, 1, 2, 3, 3],
        "Quantity": [1, 2, 3, 4, 5, 6, 7],
        "UnitPrice": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
        "TotalPrice": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
        "InvoiceDate": pd.to_datetime([
            "2011-01-02", "2011-01-02", "2011-01-03", "2011-01-10",
            "2011-01-01", "2011-01-04", "2011-01-05"
        ])
    })


@pytest.fixture
def reports_dir(monkeypatch, tmp_path):
    path = tmp_path / "reports"
    monkeypatch.setattr("src.eda.REPORTS_DIR", path)
    return path


def capture_x(monkeypatch, plot_name):
    captured = {}
    monkeypatch.setattr(
        f"src.eda.sns.{plot_name}",
        lambda *args, **kwargs: captured.update(x=kwargs["x"])
    )
    return captured


def test_analyze_quantity(capsys):

    df = make_df()

    eda.analyze_quantity(df)
    output = capsys.readouterr().out

    assert "QUANTITY ANALYSIS" in output
    assert f"Skewness: {df['Quantity'].skew():.2f}" in output


def test_analyze_unit_price(capsys):

    df = make_df()

    eda.analyze_unit_price(df)
    output = capsys.readouterr().out

    assert "UNIT PRICE ANALYSIS" in output
    assert f"Skewness: {df['UnitPrice'].skew():.2f}" in output


def test_analyze_customer_orders(capsys):

    eda.analyze_customer_orders(make_df())
    output = capsys.readouterr().out

    expected = pd.Series([3, 1, 2])

    assert "Total customers: 3" in output
    assert f"Skewness: {expected.skew():.2f}" in output


def test_analyze_customer_monetary(capsys):

    eda.analyze_customer_monetary(make_df())
    output = capsys.readouterr().out

    expected = pd.Series([100.0, 50.0, 130.0])

    assert "Total customers: 3" in output
    assert f"Skewness: {expected.skew():.2f}" in output


def test_analyze_customer_recency(capsys):

    eda.analyze_customer_recency(make_df())
    output = capsys.readouterr().out

    expected = pd.Series([1, 10, 6])

    assert "Reference date: 2011-01-11" in output
    assert "Total customers: 3" in output
    assert f"Skewness: {expected.skew():.2f}" in output


@pytest.mark.parametrize("function_name, file_name", [
    ("plot_quantity_distribution", "quantity_distribution.png"),
    ("plot_quantity_boxplot", "quantity_boxplot.png"),
    ("plot_unit_price_distribution", "unit_price_distribution.png"),
    ("plot_unit_price_boxplot", "unit_price_boxplot.png"),
    ("plot_customer_orders_distribution", "customer_orders_distribution.png"),
    ("plot_customer_monetary_distribution", "customer_monetary_distribution.png"),
    ("plot_customer_monetary_boxplot", "customer_monetary_boxplot.png"),
    ("plot_customer_recency_distribution", "customer_recency_distribution.png"),
    ("plot_customer_recency_boxplot", "customer_recency_boxplot.png"),
])
def test_plot_is_saved(reports_dir, function_name, file_name):

    df = make_df()
    original = df.copy()

    getattr(eda, function_name)(df)

    assert (reports_dir / file_name).stat().st_size > 0
    assert eda.plt.get_fignums() == []
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("function_name, plot_name, expected", [
    ("plot_customer_orders_distribution", "histplot", [3, 1, 2]),
    ("plot_customer_monetary_distribution", "histplot", [100.0, 50.0, 130.0]),
    ("plot_customer_monetary_boxplot", "boxplot", [100.0, 50.0, 130.0]),
    ("plot_customer_recency_distribution", "histplot", [1, 10, 6]),
    ("plot_customer_recency_boxplot", "boxplot", [1, 10, 6]),
])
def test_plot_uses_customer_values(
    monkeypatch, reports_dir, function_name, plot_name, expected
):

    captured = capture_x(monkeypatch, plot_name)

    getattr(eda, function_name)(make_df())

    assert captured["x"].tolist() == expected