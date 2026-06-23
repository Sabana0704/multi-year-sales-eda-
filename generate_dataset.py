"""
generate_dataset.py
-------------------
Generates a realistic multi-year sales dataset (2021–2024) with 10,000+ records,
intentional data quality issues (missing values, duplicates, schema inconsistencies)
so the cleaning step in the EDA script has real work to do.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)
N = 10_500  # slightly over 10 000 to account for drops after cleaning

# ── Dimensions ──────────────────────────────────────────────────────────────
CATEGORIES  = ["Electronics", "Clothing", "Home & Garden", "Sports", "Books",
                "Toys & Games", "Health & Beauty", "Food & Beverages"]

REGIONS     = ["North", "South", "East", "West", "Central"]

CHANNELS    = ["Online", "In-Store", "Wholesale", "Mobile App"]

SALESPERSONS = [f"SP-{i:03d}" for i in range(1, 41)]

# ── Date range: Jan 2021 – Dec 2024 ─────────────────────────────────────────
start = pd.Timestamp("2021-01-01")
end   = pd.Timestamp("2024-12-31")
days  = (end - start).days

# Seasonal weight – Q4 gets ~40 % more orders
dates = []
while len(dates) < N:
    d = start + pd.Timedelta(days=int(np.random.randint(0, days)))
    weight = 1.4 if d.month in [10, 11, 12] else (0.85 if d.month in [1, 2] else 1.0)
    if np.random.random() < weight / 1.4:
        dates.append(d)
dates = dates[:N]

# ── Base prices per category ─────────────────────────────────────────────────
BASE_PRICE = {
    "Electronics": 350, "Clothing": 65, "Home & Garden": 120,
    "Sports": 95, "Books": 22, "Toys & Games": 45,
    "Health & Beauty": 38, "Food & Beverages": 28,
}

categories   = np.random.choice(CATEGORIES, N)
unit_prices  = np.array([BASE_PRICE[c] * np.random.uniform(0.6, 1.8) for c in categories])
quantities   = np.random.choice(range(1, 15), N,
                                p=[0.25,0.20,0.15,0.10,0.08,0.06,0.05,0.03,
                                   0.02,0.02,0.01,0.01,0.01,0.01])
discount_pct = np.random.choice([0, 5, 10, 15, 20, 25, 30], N,
                                 p=[0.40,0.15,0.15,0.12,0.10,0.05,0.03])
revenue      = unit_prices * quantities * (1 - discount_pct / 100)

df = pd.DataFrame({
    "order_id":      [f"ORD-{i:06d}" for i in range(1, N + 1)],
    "order_date":    dates,
    "category":      categories,
    "region":        np.random.choice(REGIONS, N),
    "channel":       np.random.choice(CHANNELS, N),
    "salesperson_id":np.random.choice(SALESPERSONS, N),
    "unit_price":    unit_prices.round(2),
    "quantity":      quantities,
    "discount_pct":  discount_pct,
    "revenue":       revenue.round(2),
    "customer_rating": np.random.choice([1,2,3,4,5], N, p=[0.05,0.10,0.20,0.35,0.30]),
})

# ── Introduce data-quality issues ────────────────────────────────────────────
# 1. Missing values (~4 %)
for col, rate in [("region", 0.02), ("customer_rating", 0.05),
                  ("discount_pct", 0.03), ("salesperson_id", 0.02)]:
    mask = np.random.random(N) < rate
    df.loc[mask, col] = np.nan

# 2. Duplicate rows (~1 %)
dup_idx = np.random.choice(df.index, size=int(N * 0.01), replace=False)
df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)

# 3. Schema inconsistencies – mixed-case category names
bad_idx = np.random.choice(df.index, size=200, replace=False)
df.loc[bad_idx, "category"] = df.loc[bad_idx, "category"].str.lower()

# 4. A handful of negative / zero revenues (data-entry errors)
err_idx = np.random.choice(df.index, size=30, replace=False)
df.loc[err_idx, "revenue"] = np.random.choice([-99, 0, -1], size=30)

# ── Save ─────────────────────────────────────────────────────────────────────
out = "/home/claude/sales_analysis/data/raw_sales_data.csv"
df.to_csv(out, index=False)
print(f"✅  Dataset saved → {out}  ({len(df):,} rows)")
