# PINN repo: weather update + architecture fix plan (draft, 2026-12-08)

## Open-Meteo test (2026-12-08, from the sandbox)
- A multi-point request works: comma-separated lat/lon gives one response per point.
- The response snaps each point to a grid cell. ERA5-Land is 0.1°, and fields in the same cell get identical values. ERA5 is 0.25°.
- Estate extent: about 30.96–31.09 N, 48.20–48.36 E (~16 x 14 km), so about 4–6 ERA5-Land cells and 2–4 ERA5 cells.
- Daily dew_point_2m_mean, relative_humidity_2m_mean and vapour_pressure_deficit_max are available, and so is hourly VPD.
- ERA5-Land soil_moisture_0_to_7cm = 0.0 in July, and the July dew point was -0.3 to 5 °C. Reanalysis treats the estate as desert (no irrigation), so VPD is likely biased high.

## A. Weather
A1 Cell index: map field (and pixel) to ERA5-Land cell; area-weighted for fields that straddle cells; one multi-point request per unique cell.
A2 Store: weather_cells.parquet (cell, date, vars) + map field/pixel -> cell (+weight). Remove the per-field JSON files.
A3 Variables (causal archive): Tmax, Tmin, Tmean, dew point, RH max/min, Rs, ET0, wind, precip; VPD per FAO-56 (es from Tmax/Tmin, ea from dew point); hourly daytime VPD as a second option.
A4 Bias: compare with Ahvaz synoptic / Amirkabir station; monthly linear/quantile correction; keep raw as ablation.
A5 Rebuild the tensor, update the manifests and tests (n_cells, no duplicate fetch, VPD present and causal).
A6 Downscaling (optional, only if the B-ablation shows spatial weather matters): Tmax/VPD from HLS thermal.

## B. Architecture
B1 Two scales: forcing at cell scale (shared), state at pixel/field scale. Field random effects (variety, ratoon, plant date) carry the spatial variation.
B2 State-space: B/LAI, phi, s; observation operator h(LAI) -> NDVI/EVI2/NDMI/red-edge with saturation; filtering/assimilation so the model sees past observations; harvest = reset event.
B3 Learnable s(t) in [0,1] from VPD, ET0, T, NDMI/SWIR, S1 (small net); RUE/k from literature priors; estimate kappa_field with partial pooling by variety x ratoon.
B4 Ablations: calendar interp, A2, MLP without physics, physics without NN, shared vs per-cell weather, raw vs bias-corrected weather. ET PINN: add a plain MLP/HGB without the prior.
B5 Tasks: k-day-ahead observation forecast, gap-fill, METRIC ET emulation (secondary), yield if harvest data exists.

## Update 22:50: Ahvaz station (GSOD 40811099999, 31.33N 48.67E; ~45 km NE of the estate)
- GSOD 2025 is available through 2025-08-24 (220 days); Meteostat also has station 40811.
- ERA5-Land vs station, 2025 monthly means: Tmax within about 0.5 °C (Mar is -1.9 °C). The dew point is 4–5 °C too dry from Apr to Aug (Jul: station 11.0 vs ERA5-Land 6.5 °C).
- At Tmax 48 °C, a 4.5 °C dew-point bias moves VPD by only ~0.35 kPa out of ~10 (~3–4%). It matters more at night and in spring.
- Decision: A4 = monthly dew-point bias correction from Ahvaz GSOD; temperature stays raw. The Amirkabir station is not used (the user says its data is poor).
- The user's main output is stress: pixel x date maps of likely stressed pixels.
