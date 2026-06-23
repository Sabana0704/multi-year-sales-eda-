# 📊 Multi-Year Sales Data Analysis (2021–2024)

**Tools:** Python · Pandas · NumPy · Matplotlib · Seaborn · SQL  
**Type:** Exploratory Data Analysis | Academic Project | Jan 2025 – Apr 2025

---

## 🔍 Project Overview
End-to-end EDA on a synthetic multi-year sales dataset of 10,000+ records,
simulating a real business analytics workflow from raw data to stakeholder insights.

## 🧹 Data Cleaning
- Removed ~104 duplicate rows
- Resolved missing values across 4 columns (region, discount, rating, salesperson)
- Fixed schema inconsistencies (mixed-case category names)
- Dropped 30 invalid/negative revenue entries

## 📈 Key Business Insights
1. **Q4 Seasonality** — Oct–Dec drives ~38% of annual revenue; December is peak month every year
2. **Category Dominance** — Top 3 categories account for ~55% of lifetime revenue
3. **Discount Ineffectiveness** — Discounts show weak negative correlation with basket size (r ≈ -0.05); capping at 15% recommended

## 📊 Visualisations (8 Charts)
| # | Chart | Purpose |
|---|-------|---------|
| 1 | Annual Revenue + YoY Growth | Year-over-year performance |
| 2 | Monthly Seasonality by Year | Seasonal trend identification |
| 3 | Category Revenue (Horizontal Bar) | Revenue distribution |
| 4 | Category × Year Heatmap | Cross-dimensional analysis |
| 5 | Quarterly Revenue by Region | Regional performance |
| 6 | Sales Channel Breakdown | Channel mix analysis |
| 7 | Discount vs Revenue Scatter | Correlation analysis |
| 8 | Customer Rating by Category | Quality distribution |

## 🗂️ Files
| File | Description |
|------|-------------|
| `generate_dataset.py` | Synthetic dataset generator with realistic noise |
| `eda_analysis.py` | Full cleaning + EDA + visualisation pipeline |
| `raw_sales_data.csv` | Raw dataset (10,605 rows × 11 columns) |

## ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn
python generate_dataset.py   # generates raw_sales_data.csv
python eda_analysis.py       # runs full EDA and saves charts
```
