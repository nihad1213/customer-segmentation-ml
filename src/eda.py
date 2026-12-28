import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import REPORTS_DIR


def analyze_quantity(df: pd.DataFrame) -> None:
    quantity = df["Quantity"]

    print("\n************* QUANTITY ANALYSIS *************")
    print(quantity.describe())

    print(f"\nSkewness: {quantity.skew():.2f}")


def plot_quantity_distribution(df: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))

    sns.histplot(data=df, x="Quantity", bins=50)

    plt.title("Quantity Distribution")
    plt.xlabel("Quantity")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "quantity_distribution.png", dpi=300)
    plt.close()

def plot_quantity_boxplot(df: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 4))

    sns.boxplot(data=df, x="Quantity")

    plt.title("Quantity Boxplot")
    plt.xlabel("Quantity")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "quantity_boxplot.png", dpi=300)
    plt.close()

def analyze_unit_price(df: pd.DataFrame) -> None:
    unit_price = df["UnitPrice"]

    print("\n************* UNIT PRICE ANALYSIS *************")
    print(unit_price.describe())

    print(f"\nSkewness: {unit_price.skew():.2f}")

def plot_unit_price_distribution(df: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))

    sns.histplot(data=df, x="UnitPrice", bins=50)

    plt.title("UnitPrice Distribution")
    plt.xlabel("UnitPrice")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "unit_price_distribution.png", dpi=300)
    plt.close()

def plot_unit_price_boxplot(df: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 4))

    sns.boxplot(data=df, x="UnitPrice")

    plt.title("UnitPrice Boxplot")
    plt.xlabel("UnitPrice")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "unit_price_boxplot.png", dpi=300)
    plt.close()


def analyze_customer_orders(df: pd.DataFrame) -> None:
    customer_orders = (df.groupby("CustomerID")["InvoiceNo"].nunique())

    print("\n************* CUSTOMER ORDERS ANALYSIS *************")
    print(customer_orders.describe())

    print(f"\nTotal customers: {customer_orders.count()}")
    print(f"Skewness: {customer_orders.skew():.2f}")


def plot_customer_orders_distribution(df: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    customer_orders = (df.groupby("CustomerID")["InvoiceNo"].nunique())

    plt.figure(figsize=(10, 5))

    sns.histplot(x=customer_orders,bins=50
    )

    plt.title("Customer Orders Distribution")
    plt.xlabel("Number of Orders")
    plt.ylabel("Number of Customers")

    plt.tight_layout()
    plt.savefig(
        REPORTS_DIR / "customer_orders_distribution.png",
        dpi=300
    )
    plt.close()

def analyze_customer_monetary(df: pd.DataFrame) -> None:
    customer_monetary = (df.groupby("CustomerID")["TotalPrice"].sum())

    print("\n************* CUSTOMER MONETARY ANALYSIS *************")
    print(customer_monetary.describe())

    print(f"\nTotal customers: {customer_monetary.count()}")
    print(f"Skewness: {customer_monetary.skew():.2f}")

def plot_customer_monetary_distribution(df: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    customer_monetary = df.groupby("CustomerID")["TotalPrice"].sum()

    plt.figure(figsize=(10, 5))

    sns.histplot(x=customer_monetary, bins=50)

    plt.title("Customer Monetary Distribution")
    plt.xlabel("Total Spending")
    plt.ylabel("Number of Customers")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "customer_monetary_distribution.png", dpi=300)
    plt.close()


def plot_customer_monetary_boxplot(df: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    customer_monetary = df.groupby("CustomerID")["TotalPrice"].sum()

    plt.figure(figsize=(10, 4))

    sns.boxplot(x=customer_monetary)

    plt.title("Customer Monetary Boxplot")
    plt.xlabel("Total Spending")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "customer_monetary_boxplot.png", dpi=300)
    plt.close()

def analyze_customer_recency(df: pd.DataFrame) -> None:
    reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    customer_recency = (
        df.groupby("CustomerID")["InvoiceDate"]
        .max()
        .rsub(reference_date)
        .dt.days
    )

    print("\n************* CUSTOMER RECENCY ANALYSIS *************")
    print(customer_recency.describe())

    print(f"\nReference date: {reference_date}")
    print(f"Total customers: {customer_recency.count()}")
    print(f"Skewness: {customer_recency.skew():.2f}")

def plot_customer_recency_distribution(df: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    customer_recency = (
        reference_date - df.groupby("CustomerID")["InvoiceDate"].max()
    ).dt.days

    plt.figure(figsize=(10, 5))

    sns.histplot(x=customer_recency, bins=50)

    plt.title("Customer Recency Distribution")
    plt.xlabel("Recency (Days)")
    plt.ylabel("Number of Customers")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "customer_recency_distribution.png", dpi=300)
    plt.close()

def plot_customer_recency_boxplot(df: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    customer_recency = (
        reference_date - df.groupby("CustomerID")["InvoiceDate"].max()
    ).dt.days

    plt.figure(figsize=(10, 4))

    sns.boxplot(x=customer_recency)

    plt.title("Customer Recency Boxplot")
    plt.xlabel("Recency (Days)")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "customer_recency_boxplot.png", dpi=300)
    plt.close()