# EcomPulse AI - Intelligent E-commerce Analytics Platform

A complete analytics demo (Streamlit + SQLite + pandas + scikit-learn + Plotly) built for a Data Analyst portfolio/interview.

## Live demo
**https://ecompulseai-cxsvhrb524dqqc6secon7c.streamlit.app/**

The app may sleep when idle; the first load can take 20-30 seconds while the synthetic database rebuilds.

> **All data is synthetic.** It models a fictional US retailer of school, office and warehouse supplies. It is not from Amazon or any real company. Marketing data is *simulated*, and every page says so.

## Modules
Executive dashboard - Customer analytics (RFM, CLV, cohorts, churn) - Product & sales - Marketing - AI assistant - Predictive analytics - Data & EDA (cleaning pipeline, SQL runner) - Reports & exports (Excel, CSV, PDF, charts, Power BI pack) - Docs & Methods. Light/dark theme, global filters.

## Setup (Windows PowerShell)
```powershell
cd ecompulse
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
First launch builds the synthetic database automatically (about a minute). To rebuild manually:
```powershell
python -m ecompulse.generate_data
python -m ecompulse.pipeline
```
If PowerShell blocks activation: `Set-ExecutionPolicy -Scope Process Bypass`.

## Optional AI narration
Without a key the assistant uses rule-based answers computed from your filtered data (fully working). With a key it adds LLM wording, and any answer containing a number not in the evidence is discarded.
```powershell
$env:ANTHROPIC_API_KEY="sk-..."   # or $env:OPENAI_API_KEY
```

## Tests
```powershell
python -m pytest -q
```
72 tests: pipeline vs injected defects, KPIs vs independent SQL, filters, assistant grounding, ML, exports, UI smoke.

## 5-minute demo flow
1. **Executive** - set the date range to the last 12 months, point out KPIs and growth; change a category/region filter and watch everything update.
2. **Data & EDA** - show the cleaning pipeline: defects found, duplicates removed, rows quarantined; run a SQL query.
3. **Customers** - RFM segments, cohort retention, churn-risk list.
4. **Product & Sales / Marketing** - discount effectiveness, inventory cover, ROAS (simulated).
5. **AI Assistant** - ask "Why did sales decrease this month?" and "What should management improve next month?"; show evidence tables and caveats.
6. **Predictive** - 30-day forecast with back-test metrics and limits; churn model.
7. **Reports** - download Excel/PDF, Power BI pack.

Planted scenarios in the data: Search budget cut (Oct-Nov 2026) and a Packaging & Shipping stock shortage (Nov 2026) - the assistant finds them from the data.

## Docs
`docs/DATA_DICTIONARY.md`, `docs/ARCHITECTURE.md`, `docs/METHODS.md`, `docs/POWERBI.md`, `sql/schema.sql`. Sample datasets (raw with injected defects, and cleaned) are generated into `data/raw` and `data/processed` on first run.

## Limitations
Synthetic data; forecasts and churn scores are estimates; rule-based hypotheses are not proven causes.