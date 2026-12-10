[object Object]
- D16: true_forecast previously reused full daily weather without checking forecast vintage. Added fail-closed weather-source and issue-day requirements; reanalysis/unknown-vintage forcing is rejected for forecast horizons. This is a causal data-contract guard, not a forecast-skill result.
