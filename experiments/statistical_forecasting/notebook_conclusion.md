# Day 3 Research Conclusion

## SalesForecast-AI

### Researcher

Darma

### Research Milestone

Statistical Forecasting and Baseline Models.

## Completed Experiments

- Naive forecasting.
- Seasonal naive forecasting.
- Moving average forecasting.
- Simple exponential smoothing.
- Holt's linear trend.
- Holt-Winters exponential smoothing.
- SARIMA forecasting.
- Fixed-origin validation forecasting.
- Forecast metric implementation.
- Validation-based model selection.
- Final test evaluation.
- Reusable forecasting source modules.

## Experimental Configuration

- Product series: 20
- Training observations: 37700
- Validation observations: 560
- Test observations: 560
- Forecast horizon: 28 days.
- Forecasting models: 7

## Selected Validation Model

moving_average

Validation WAPE:
0.389270

## Final Test Performance

MAE: 6.422066

RMSE: 10.053587

WAPE: 31.0754%

Bias: -0.969643

## Verification

Passed integrity checks:
31/31

Research figures:
6

Reusable source modules:
10

## Research Limitations

- Restricted product subset.
- One retail store and category.
- Limited SARIMA specification.
- Historical retail observations.
- Fixed-origin forecasting protocol.

## Next Research Milestone

Day 4 — Feature Engineering and Machine Learning.
