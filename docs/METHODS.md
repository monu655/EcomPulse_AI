# Methods and limitations

- **Revenue / profit**: qty x price x (1 - discount); profit = revenue - qty x cost. Completed orders only.
- **RFM**: percentile-rank quintiles for recency, frequency, monetary; segments Champions, Loyal, New, At-Risk (plus others) by score rules.
- **CLV**: simple heuristic (AOV x purchase frequency x expected lifespan), not a probabilistic model.
- **Churn flags**: rule-based warning signs. **Churn model**: HistGradientBoosting vs logistic regression vs recency baseline; time-based split, 90-day horizon, calibration and permutation importance reported.
- **Forecast (30-day)**: seasonal naive vs ridge with Fourier terms vs HistGradientBoosting, chosen by rolling-origin back-test (WAPE, MAE, RMSE, bias). Bands come from back-test errors. Forecasts are estimates, not guarantees.
- **Product demand**: seasonal index x recent level vs naive baseline.
- **Seasonality**: ratio to centred moving average; needs at least 24 months.
- **Discount effectiveness**: observed unit uplift vs the break-even uplift needed to keep profit.
- **Marketing**: attribution is rule-based; spend is prorated daily. **Marketing data is simulated** and labelled so in the UI. CAC/ROAS are illustrative.
- **AI assistant**: hypotheses are labelled as such; associations are not causation.
- **Limitations**: synthetic data; short history (35 months); no external factors (holidays, competitors); LLM narration is optional.
