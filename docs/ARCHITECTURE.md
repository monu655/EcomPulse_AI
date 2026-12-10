# Architecture

```
generate_data.py  ->  data/raw/*.csv (synthetic, with injected defects)
        |
pipeline.py       ->  validate -> dedupe -> standardise -> business rules
        |             -> referential integrity -> outliers -> quarantine
        v
SQLite (data/ecompulse.db, sql/schema.sql)  +  data/processed/*.csv
        |
db.py (load_fact / load_dims)  ->  core.py (Filters, apply_filters)
        |
analytics.py (KPIs, RFM, cohorts, products, marketing, EDA)
ml.py        (forecast, demand, churn)
assistant.py (rule-based answers from filtered data)  ->  llm.py (optional narration, number-checked)
reports.py   (Excel, CSV, PDF, charts, Power BI pack)
        |
ui.py + pages/*.py + app.py  (Streamlit)
```

Key design points
- One central `Filters` object drives every page, so every KPI and chart responds to sidebar filters.
- Only `Completed` orders count as sales. Growth compares with the preceding window of equal length.
- The AI assistant computes all numbers first; an LLM (if a key exists) may only reword, and any narrative containing a number not in the evidence is rejected and replaced by the rule-based answer.
- Data defects are injected on purpose; tests compare the pipeline's findings with the ground truth in `data/raw/_injected_defects.json`.

Tables: regions, categories, campaigns, products, customers, orders, order_items, inventory, meta, data_quality_log; view `vw_order_lines`. See `sql/schema.sql`.
