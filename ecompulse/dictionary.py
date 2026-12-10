"""Data dictionary - single source for the Docs page and docs/DATA_DICTIONARY.md."""
from __future__ import annotations

import pandas as pd

# (table, column, type, description, rule / constraint)
ROWS = [
    ("regions", "state_code", "TEXT PK", "US state abbreviation ('UNK' = unknown)", "2-3 chars"),
    ("regions", "state_name", "TEXT", "State name", ""),
    ("regions", "region_name", "TEXT", "Census-style region", "West, Midwest, South, Northeast, Unknown"),
    ("categories", "category_id", "INTEGER PK", "Category key", ""),
    ("categories", "category_name", "TEXT", "Category label", "unique"),
    ("categories", "department", "TEXT", "School Supplies, Office Supplies or Warehouse", "CHECK in list"),
    ("campaigns", "campaign_id", "INTEGER PK", "Campaign key", ""),
    ("campaigns", "campaign_name", "TEXT", "Theme + year + channel", ""),
    ("campaigns", "channel", "TEXT", "Marketing channel", "CHECK in 6 channels"),
    ("campaigns", "start_date / end_date", "TEXT (ISO date)", "Flight dates", "end >= start"),
    ("campaigns", "spend", "REAL", "Total campaign spend in USD (SYNTHETIC ledger)", ">= 0"),
    ("campaigns", "impressions / clicks", "INTEGER", "SIMULATED traffic metrics", "clicks <= impressions"),
    ("campaigns", "spend_source / traffic_source", "TEXT", "Provenance labels ('synthetic-ledger' / 'simulated')", ""),
    ("products", "product_id", "INTEGER PK", "Product key", ""),
    ("products", "sku", "TEXT", "Stock-keeping unit", "unique"),
    ("products", "product_name", "TEXT", "Product label", ""),
    ("products", "category_id", "INTEGER FK", "-> categories", "NOT NULL"),
    ("products", "unit_cost / list_price", "REAL", "Current cost and list price (USD)", "price >= cost > 0"),
    ("products", "launch_date", "TEXT (ISO date)", "First availability; used to exclude new launches from 'low performer' lists", ""),
    ("customers", "customer_id", "INTEGER PK", "Customer key", ""),
    ("customers", "customer_name", "TEXT", "Synthetic person / school / business name", ""),
    ("customers", "customer_type", "TEXT", "Consumer, School or Business", "CHECK in list"),
    ("customers", "state_code", "TEXT FK", "Home state -> regions", "missing values mapped to 'UNK'"),
    ("customers", "signup_date", "TEXT (ISO date)", "Date first seen (can pre-date the order data)", ""),
    ("customers", "acquisition_campaign_id", "INTEGER FK", "Campaign credited with acquiring the customer; NULL = organic", "nullable"),
    ("orders", "order_id", "INTEGER PK", "Order key", ""),
    ("orders", "customer_id", "INTEGER FK", "-> customers", "NOT NULL"),
    ("orders", "order_date", "TEXT (ISO date)", "Order date", "valid date, not in the future"),
    ("orders", "status", "TEXT", "Completed, Returned or Cancelled", "CHECK in list; only Completed counts as sales"),
    ("orders", "ship_state_code", "TEXT FK", "Ship-to state -> regions (used for regional analysis)", "missing imputed from customer state"),
    ("orders", "campaign_id", "INTEGER FK", "Campaign credited with the order; NULL = Organic / Direct", "nullable"),
    ("order_items", "order_item_id", "INTEGER PK", "Order line key", ""),
    ("order_items", "order_id / product_id", "INTEGER FK", "-> orders / products", "NOT NULL"),
    ("order_items", "quantity", "INTEGER", "Units on the line", "> 0"),
    ("order_items", "unit_price", "REAL", "Price per unit before discount (USD, at order date)", "> 0"),
    ("order_items", "discount_pct", "REAL", "Discount as a fraction (0.15 = 15%)", "0 to 0.70"),
    ("order_items", "unit_cost", "REAL", "Cost per unit at order date (USD)", "> 0"),
    ("order_items", "qty_outlier", "INTEGER", "1 if quantity > Q3 + 3*IQR for the product (kept, flagged)", "0/1"),
    ("inventory", "product_id", "INTEGER PK/FK", "One snapshot row per product", ""),
    ("inventory", "stock_on_hand / reorder_level", "INTEGER", "Units in stock / reorder point", ">= 0"),
    ("inventory", "lead_time_days", "INTEGER", "Supplier lead time", "> 0"),
    ("inventory", "snapshot_date", "TEXT (ISO date)", "Date of the stock snapshot", ""),
    ("vw_order_lines (view)", "revenue", "derived", "quantity x unit_price x (1 - discount_pct)", "computed in Python"),
    ("vw_order_lines (view)", "profit", "derived", "revenue - quantity x unit_cost", "gross profit, before marketing"),
]

DEFINITIONS = [
    ("Revenue", "Sum of quantity x unit price x (1 - discount) on Completed orders. Returned and Cancelled orders are excluded."),
    ("Profit / margin", "Revenue minus quantity x unit cost (gross profit). Margin = profit / revenue. Marketing is subtracted only in the P&L view (contribution profit)."),
    ("Average order value (AOV)", "Revenue / number of distinct completed orders."),
    ("Active customers", "Distinct customers with at least one completed order in the period."),
    ("Revenue growth", "% change in revenue versus the immediately preceding period of equal length."),
    ("Sales growth", "% change in units sold versus the same preceding period."),
    ("RFM", "Recency (days since last order), Frequency (orders), Monetary (revenue) over the 12 months ending at the end date; each scored 1-5 by percentile rank."),
    ("Repeat rate", "Share of customers with 2+ completed orders in the period."),
    ("Retention", "Share of customers active in the previous period who are active again in the current one."),
    ("CLV", "AOV x orders per customer per year x gross margin x expected lifetime (1 / annual churn, capped at 5 years)."),
    ("Churn (ML)", "No completed purchase in the 90 days after a snapshot date."),
    ("ROAS", "Campaign-attributed revenue / campaign spend."),
    ("CAC", "Campaign spend / new customers acquired by that campaign in the period."),
    ("Contribution profit", "Gross profit minus allocated marketing spend."),
    ("Days of cover", "Stock on hand / average daily units sold in the last 90 days."),
]


def frame() -> pd.DataFrame:
    return pd.DataFrame(ROWS, columns=["Table", "Column", "Type", "Description", "Rule / constraint"])
