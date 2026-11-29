
import random
from datetime import datetime, timedelta
from decimal import Decimal

import pandas as pd
from faker import Faker


# Reproducible synthetic data
SEED = 42
random.seed(SEED)
fake = Faker("en_IN")
Faker.seed(SEED)

# Dataset sizes
NUM_CUSTOMERS = 100
NUM_PRODUCTS = 30
NUM_ORDERS = 250

START_DATE = datetime(2025, 1, 1)
END_DATE = datetime(2026, 10, 31)

CATEGORIES = [
    "Electronics",
    "Fashion",
    "Home & Kitchen",
    "Books",
    "Sports",
    "Beauty",
]

PRODUCT_NAMES = {
    "Electronics": ["Wireless Mouse", "Keyboard", "Headphones", "Smart Watch", "Speaker"],
    "Fashion": ["T-Shirt", "Jeans", "Sneakers", "Jacket", "Backpack"],
    "Home & Kitchen": ["Cookware Set", "Blender", "Lamp", "Bedsheet", "Water Bottle"],
    "Books": ["Python Programming", "Data Science Handbook", "Business Strategy", "Novel", "History Book"],
    "Sports": ["Yoga Mat", "Dumbbells", "Football", "Cricket Bat", "Running Shoes"],
    "Beauty": ["Face Wash", "Moisturizer", "Sunscreen", "Shampoo", "Perfume"],
}

ORDER_STATUSES = [
    "Processing",
    "Shipped",
    "Delivered",
    "Cancelled",
]

ORDER_STATUS_WEIGHTS = [15, 20, 55, 10]

PAYMENT_METHODS = [
    "UPI",
    "Credit Card",
    "Debit Card",
    "Net Banking",
    "Cash on Delivery",
]

WAREHOUSES = [
    "Jaipur Warehouse",
    "Delhi Warehouse",
    "Mumbai Warehouse",
]

RETURN_REASONS = [
    "Damaged Product",
    "Wrong Item",
    "Quality Issue",
    "Size Issue",
    "Changed Mind",
]


def random_date(start: datetime, end: datetime) -> datetime:
    """Generate a random datetime within the supplied range."""
    seconds = int((end - start).total_seconds())
    return start + timedelta(seconds=random.randint(0, seconds))


def generate_customers() -> pd.DataFrame:
    records = []

    for customer_id in range(1, NUM_CUSTOMERS + 1):
        records.append({
            "customer_id": customer_id,
            "full_name": fake.name(),
            "email": f"customer{customer_id}@shopsphere.example",
            "city": fake.city(),
            "state": fake.state(),
            "country": "India",
            "signup_date": random_date(
                START_DATE,
                END_DATE,
            ).date(),
        })

    return pd.DataFrame(records)


def generate_products() -> pd.DataFrame:
    records = []

    for product_id in range(1, NUM_PRODUCTS + 1):
        category = random.choice(CATEGORIES)
        product_name = random.choice(PRODUCT_NAMES[category])

        price = Decimal(str(random.randrange(200, 10001, 50))).quantize(
            Decimal("0.01")
        )

        cost = (price * Decimal(str(random.uniform(0.4, 0.8)))).quantize(
            Decimal("0.01")
        )

        records.append({
            "product_id": product_id,
            "product_name": f"{product_name} {product_id}",
            "category": category,
            "price": price,
            "cost": cost,
            "created_at": random_date(START_DATE, END_DATE),
        })

    return pd.DataFrame(records)



def generate_orders(customers: pd.DataFrame) -> pd.DataFrame:
    records = []

    for order_id in range(1, NUM_ORDERS + 1):
        customer = customers.sample(
            n=1,
            random_state=random.randint(0, 1_000_000),
        ).iloc[0]

        signup_datetime = datetime.combine(
            customer["signup_date"],
            datetime.min.time(),
        )

        records.append({
            "order_id": order_id,
            "customer_id": int(customer["customer_id"]),
            "order_date": random_date(signup_datetime, END_DATE),
            "status": random.choices(
                ORDER_STATUSES,
                weights=ORDER_STATUS_WEIGHTS,
                k=1,
            )[0],
            "payment_method": random.choice(PAYMENT_METHODS),
        })

    return pd.DataFrame(records)



def generate_order_items(
    orders: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:
    records = []
    order_item_id = 1

    product_prices = products.set_index("product_id")["price"].to_dict()
    product_ids = products["product_id"].tolist()

    for order_id in orders["order_id"]:
        num_items = random.randint(1, 4)
        selected_products = random.sample(
            product_ids,
            k=num_items,
        )

        for product_id in selected_products:
            base_price = product_prices[product_id]

            # Apply a random discount of 0% to 20%.
            discount = Decimal(str(random.uniform(0, 0.20)))
            sale_price = (
                base_price * (Decimal("1") - discount)
            ).quantize(Decimal("0.01"))

            records.append({
                "order_item_id": order_item_id,
                "order_id": order_id,
                "product_id": product_id,
                "quantity": random.randint(1, 5),
                "sale_price": sale_price,
            })

            order_item_id += 1

    return pd.DataFrame(records)


def generate_inventory(products: pd.DataFrame) -> pd.DataFrame:
    records = []
    inventory_id = 1

    for product_id in products["product_id"]:
        for warehouse in WAREHOUSES:
            records.append({
                "inventory_id": inventory_id,
                "product_id": product_id,
                "warehouse": warehouse,
                "stock_quantity": random.randint(0, 500),
                "last_updated": random_date(START_DATE, END_DATE),
            })

            inventory_id += 1

    return pd.DataFrame(records)



def generate_returns(
    order_items: pd.DataFrame,
    orders: pd.DataFrame,
) -> pd.DataFrame:
    records = []

    eligible_items = order_items.merge(
        orders[["order_id", "order_date", "status"]],
        on="order_id",
    )

    eligible_items = eligible_items[
        eligible_items["status"].isin(["Shipped", "Delivered"])
    ]

    returned_items = eligible_items.sample(
        frac=0.10,
        random_state=SEED,
    )

    for return_id, (_, item) in enumerate(
        returned_items.iterrows(),
        start=1,
    ):
        order_date = item["order_date"]

        latest_return_date = min(
            order_date + timedelta(days=30),
            END_DATE,
        )

        if latest_return_date <= order_date:
            continue

        return_date = random_date(
            order_date,
            latest_return_date,
        )

        records.append({
            "return_id": return_id,
            "order_item_id": int(item["order_item_id"]),
            "return_date": return_date,
            "reason": random.choice(RETURN_REASONS),
            "refund_amount": (
                item["sale_price"] * int(item["quantity"])
            ).quantize(Decimal("0.01")),
            "status": random.choice([
                "Requested",
                "Approved",
                "Rejected",
                "Refunded",
            ]),
        })

    return pd.DataFrame(records)



def generate_all_data() -> dict[str, pd.DataFrame]:
    """Generate all six related datasets."""

    customers = generate_customers()
    products = generate_products()
    orders = generate_orders(customers)
    order_items = generate_order_items(orders, products)
    inventory = generate_inventory(products)
    returns = generate_returns(order_items, orders)

    return {
        "customers": customers,
        "products": products,
        "orders": orders,
        "order_items": order_items,
        "inventory": inventory,
        "returns": returns,
    }


if __name__ == "__main__":
    datasets = generate_all_data()

    output_dir = "data/generated"
    import os
    os.makedirs(output_dir, exist_ok=True)

    for table_name, dataframe in datasets.items():
        dataframe.to_csv(
            f"{output_dir}/{table_name}.csv",
            index=False,
        )

        print(f"{table_name}: {len(dataframe)} records")

    print("\nSynthetic data generation complete!")
