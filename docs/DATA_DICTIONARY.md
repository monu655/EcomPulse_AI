# EcomPulse AI - Data Dictionary

> All data is **synthetic** demo data (a fictional US school/office/warehouse supplies retailer). It is not from Amazon or any real company.


## regions

| Column | Type | Description | Rule / constraint |
|---|---|---|---|
| `state_code` | TEXT PK | US state abbreviation ('UNK' = unknown) | 2-3 chars |
| `state_name` | TEXT | State name |  |
| `region_name` | TEXT | Census-style region | West, Midwest, South, Northeast, Unknown |

## categories

| Column | Type | Description | Rule / constraint |
|---|---|---|---|
| `category_id` | INTEGER PK | Category key |  |
| `category_name` | TEXT | Category label | unique |
| `department` | TEXT | School Supplies, Office Supplies or Warehouse | CHECK in list |

## campaigns

| Column | Type | Description | Rule / constraint |
|---|---|---|---|
| `campaign_id` | INTEGER PK | Campaign key |  |
| `campaign_name` | TEXT | Theme + year + channel |  |
| `channel` | TEXT | Marketing channel | CHECK in 6 channels |
| `start_date / end_date` | TEXT (ISO date) | Flight dates | end >= start |
| `spend` | REAL | Total campaign spend in USD (SYNTHETIC ledger) | >= 0 |
| `impressions / clicks` | INTEGER | SIMULATED traffic metrics | clicks <= impressions |
| `spend_source / traffic_source` | TEXT | Provenance labels ('synthetic-ledger' / 'simulated') |  |

## products

| Column | Type | Description | Rule / constraint |
|---|---|---|---|
| `product_id` | INTEGER PK | Product key |  |
| `sku` | TEXT | Stock-keeping unit | unique |
| `product_name` | TEXT | Product label |  |
| `category_id` | INTEGER FK | -> categories | NOT NULL |
| `unit_cost / list_price` | REAL | Current cost and list price (USD) | price >= cost > 0 |
| `launch_date` | TEXT (ISO date) | First availability; used to exclude new launches from 'low performer' lists |  |

## customers

| Column | Type | Description | Rule / constraint |
|---|---|---|---|
| `customer_id` | INTEGER PK | Customer key |  |
| `customer_name` | TEXT | Synthetic person / school / business name |  |
| `customer_type` | TEXT | Consumer, School or Business | CHECK in list |
| `state_code` | TEXT FK | Home state -> regions | missing values mapped to 'UNK' |
| `signup_date` | TEXT (ISO date) | Date first seen (can pre-date the order data) |  |
| `acquisition_campaign_id` | INTEGER FK | Campaign credited with acquiring the customer; NULL = organic | nullable |

## orders

| Column | Type | Description | Rule / constraint |
|---|---|---|---|
| `order_id` | INTEGER PK | Order key |  |
| `customer_id` | INTEGER FK | -> customers | NOT NULL |
| `order_date` | TEXT (ISO date) | Order date | valid date, not in the future |
| `status` | TEXT | Completed, Returned or Cancelled | CHECK in list; only Completed counts as sales |
| `ship_state_code` | TEXT FK | Ship-to state -> regions (used for regional analysis) | missing imputed from customer state |
| `campaign_id` | INTEGER FK | Campaign credited with the order; NULL = Organic / Direct | nullable |

## order_items

| Column | Type | Description | Rule / constraint |
|---|---|---|---|
| `order_item_id` | INTEGER PK | Order line key |  |
| `order_id / product_id` | INTEGER FK | -> orders / products | NOT NULL |
| `quantity` | INTEGER | Units on the line | > 0 |
| `unit_price` | REAL | Price per unit before discount (USD, at order date) | > 0 |
| `discount_pct` | REAL | Discount as a fraction (0.15 = 15%) | 0 to 0.70 |
| `unit_cost` | REAL | Cost per unit at order date (USD) | > 0 |
| `qty_outlier` | INTEGER | 1 if quantity > Q3 + 3*IQR for the product (kept, flagged) | 0/1 |

## inventory

| Column | Type | Description | Rule / constraint |
|---|---|---|---|
| `product_id` | INTEGER PK/FK | One snapshot row per product |  |
| `stock_on_hand / reorder_level` | INTEGER | Units in stock / reorder point | >= 0 |
| `lead_time_days` | INTEGER | Supplier lead time | > 0 |
| `snapshot_date` | TEXT (ISO date) | Date of the stock snapshot |  |

## vw_order_lines (view)

| Column | Type | Description | Rule / constraint |
|---|---|---|---|
| `revenue` | derived | quantity x unit_price x (1 - discount_pct) | computed in Python |
| `profit` | derived | revenue - quantity x unit_cost | gross profit, before marketing |

## Metric definitions

| Metric | Definition |
|---|---|
| Revenue | Sum of quantity x unit price x (1 - discount) on Completed orders. Returned and Cancelled orders are excluded. |
| Profit / margin | Revenue minus quantity x unit cost (gross profit). Margin = profit / revenue. Marketing is subtracted only in the P&L view (contribution profit). |
| Average order value (AOV) | Revenue / number of distinct completed orders. |
| Active customers | Distinct customers with at least one completed order in the period. |
| Revenue growth | % change in revenue versus the immediately preceding period of equal length. |
| Sales growth | % change in units sold versus the same preceding period. |
| RFM | Recency (days since last order), Frequency (orders), Monetary (revenue) over the 12 months ending at the end date; each scored 1-5 by percentile rank. |
| Repeat rate | Share of customers with 2+ completed orders in the period. |
| Retention | Share of customers active in the previous period who are active again in the current one. |
| CLV | AOV x orders per customer per year x gross margin x expected lifetime (1 / annual churn, capped at 5 years). |
| Churn (ML) | No completed purchase in the 90 days after a snapshot date. |
| ROAS | Campaign-attributed revenue / campaign spend. |
| CAC | Campaign spend / new customers acquired by that campaign in the period. |
| Contribution profit | Gross profit minus allocated marketing spend. |
| Days of cover | Stock on hand / average daily units sold in the last 90 days. |
