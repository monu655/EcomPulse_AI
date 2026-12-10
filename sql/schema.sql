-- EcomPulse AI - database schema (SQLite).
-- ALL DATA LOADED INTO THIS DATABASE BY THE DEMO IS SYNTHETIC.
PRAGMA foreign_keys = ON;

DROP VIEW  IF EXISTS vw_order_lines;
DROP TABLE IF EXISTS data_quality_log;
DROP TABLE IF EXISTS meta;
DROP TABLE IF EXISTS inventory;
DROP TABLE IF EXISTS order_items;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS customers;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS campaigns;
DROP TABLE IF EXISTS categories;
DROP TABLE IF EXISTS regions;

CREATE TABLE regions (
    state_code   TEXT PRIMARY KEY CHECK (length(state_code) = 3 OR length(state_code) = 2),
    state_name   TEXT NOT NULL,
    region_name  TEXT NOT NULL CHECK (region_name IN ('West','Midwest','South','Northeast','Unknown'))
);

CREATE TABLE categories (
    category_id    INTEGER PRIMARY KEY,
    category_name  TEXT NOT NULL UNIQUE,
    department     TEXT NOT NULL CHECK (department IN ('School Supplies','Office Supplies','Warehouse'))
);

CREATE TABLE campaigns (
    campaign_id    INTEGER PRIMARY KEY,
    campaign_name  TEXT NOT NULL,
    channel        TEXT NOT NULL CHECK (channel IN ('Search Ads','Social Ads','Email','Marketplace Sponsored','Display / Retargeting','Affiliate')),
    start_date     TEXT NOT NULL,
    end_date       TEXT NOT NULL,
    spend          REAL NOT NULL CHECK (spend >= 0),
    impressions    INTEGER NOT NULL CHECK (impressions >= 0),   -- SIMULATED traffic metric
    clicks         INTEGER NOT NULL CHECK (clicks >= 0),        -- SIMULATED traffic metric
    spend_source   TEXT NOT NULL DEFAULT 'synthetic-ledger',
    traffic_source TEXT NOT NULL DEFAULT 'simulated',
    CHECK (end_date >= start_date),
    CHECK (clicks <= impressions)
);

CREATE TABLE products (
    product_id    INTEGER PRIMARY KEY,
    sku           TEXT NOT NULL UNIQUE,
    product_name  TEXT NOT NULL,
    category_id   INTEGER NOT NULL REFERENCES categories(category_id),
    unit_cost     REAL NOT NULL CHECK (unit_cost > 0),
    list_price    REAL NOT NULL CHECK (list_price > 0),
    launch_date   TEXT NOT NULL,
    CHECK (list_price >= unit_cost)
);

CREATE TABLE customers (
    customer_id             INTEGER PRIMARY KEY,
    customer_name           TEXT NOT NULL,
    customer_type           TEXT NOT NULL CHECK (customer_type IN ('Consumer','School','Business')),
    state_code              TEXT NOT NULL REFERENCES regions(state_code),
    signup_date             TEXT NOT NULL,
    acquisition_campaign_id INTEGER REFERENCES campaigns(campaign_id)
);

CREATE TABLE orders (
    order_id         INTEGER PRIMARY KEY,
    customer_id      INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date       TEXT NOT NULL,
    status           TEXT NOT NULL CHECK (status IN ('Completed','Returned','Cancelled')),
    ship_state_code  TEXT NOT NULL REFERENCES regions(state_code),
    campaign_id      INTEGER REFERENCES campaigns(campaign_id)
);

CREATE TABLE order_items (
    order_item_id  INTEGER PRIMARY KEY,
    order_id       INTEGER NOT NULL REFERENCES orders(order_id),
    product_id     INTEGER NOT NULL REFERENCES products(product_id),
    quantity       INTEGER NOT NULL CHECK (quantity > 0),
    unit_price     REAL NOT NULL CHECK (unit_price > 0),
    discount_pct   REAL NOT NULL DEFAULT 0 CHECK (discount_pct >= 0 AND discount_pct <= 0.7),
    unit_cost      REAL NOT NULL CHECK (unit_cost > 0),
    qty_outlier    INTEGER NOT NULL DEFAULT 0 CHECK (qty_outlier IN (0,1))
);

CREATE TABLE inventory (
    product_id      INTEGER PRIMARY KEY REFERENCES products(product_id),
    stock_on_hand   INTEGER NOT NULL CHECK (stock_on_hand >= 0),
    reorder_level   INTEGER NOT NULL CHECK (reorder_level >= 0),
    lead_time_days  INTEGER NOT NULL CHECK (lead_time_days > 0),
    snapshot_date   TEXT NOT NULL
);

CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE data_quality_log (
    log_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    step     TEXT NOT NULL,
    table_name TEXT NOT NULL,
    issue    TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    action   TEXT NOT NULL
);

CREATE INDEX idx_orders_date      ON orders(order_date);
CREATE INDEX idx_orders_customer  ON orders(customer_id);
CREATE INDEX idx_orders_campaign  ON orders(campaign_id);
CREATE INDEX idx_items_order      ON order_items(order_id);
CREATE INDEX idx_items_product    ON order_items(product_id);
CREATE INDEX idx_products_cat     ON products(category_id);

-- Denormalised analytical view: one row per order line.
CREATE VIEW vw_order_lines AS
SELECT
    oi.order_item_id,
    o.order_id,
    o.order_date,
    o.status,
    o.customer_id,
    c.customer_name,
    c.customer_type,
    o.ship_state_code      AS state_code,
    r.state_name,
    r.region_name          AS region,
    o.campaign_id,
    cp.campaign_name,
    cp.channel,
    oi.product_id,
    p.sku,
    p.product_name,
    cat.category_name      AS category,
    cat.department,
    oi.quantity,
    oi.unit_price,
    oi.discount_pct,
    oi.unit_cost,
    oi.qty_outlier
FROM order_items oi
JOIN orders     o   ON o.order_id    = oi.order_id
JOIN customers  c   ON c.customer_id = o.customer_id
JOIN products   p   ON p.product_id  = oi.product_id
JOIN categories cat ON cat.category_id = p.category_id
JOIN regions    r   ON r.state_code  = o.ship_state_code
LEFT JOIN campaigns cp ON cp.campaign_id = o.campaign_id;
