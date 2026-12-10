# HLS scene observation adapter

**Status:** implemented and covered by synthetic unit tests; not yet validated against the actual KSC archive.

## Purpose

`scratch/synthetic_piml_lab/hls_observation.py` adapts a single L30 or S30 scene into a semantic common-NBAR reflectance tensor, explicit radiometric/QA masks, and a separate thermal branch. It composes the product-specific band contract and HLS v2.0 Fmask decoder.

## Strict input contract

- The caller must explicitly choose `input_encoding="raw_int16"` or `input_encoding="scaled"`.
- `raw_int16` requires int16 arrays and applies documented source scales (0.0001 for reflectance; 0.01 °C for L30 thermal brightness temperature).
- `scaled` requires floating arrays and never applies scale again.
- All supplied bands and optional Fmask must have identical shapes.
- The adapter requires all seven common semantic channels, including coastal aerosol.
- Common NIR/SWIR channels are resolved by semantic role; S30 B05/B06/B07 red-edge bands are never substituted for L30-like NIR/SWIR channels.
- Fill and non-finite values are masked. Reflectance is not clipped to [0, 1]; out-of-range values are reported for diagnosis.
- L30 B10/B11 are kept in a separate apparent brightness-temperature branch in °C and explicitly not labelled LST.
- When Fmask is absent, QA is marked unavailable. The adapter does not pretend that acquisition availability is cloud QA.

## Output

- `reflectance[..., channel]`: float32 semantic NBAR stack in reflectance fractions.
- `radiometric_valid_mask`: all required reflectance channels finite and non-fill.
- `clear_observation_mask`: radiometric validity intersected with Fmask clear mask when QA is supplied.
- `qa_available`, `qa_valid_mask`, `qa`: explicit QA state and decoded flags.
- `thermal`: optional separate thermal channels.
- `diagnostics`: valid/clear fractions and out-of-unit-interval fraction.

## Deliberate non-goals

No archive discovery, Zarr reading, CRS handling, spatial resampling, reprojection, temporal compositing, atmospheric correction, BRDF correction, bandpass correction, PSF matching, thermal emissivity correction, LST retrieval, or sensor fusion. The adapter cannot verify that a caller's arrays truly match the declared product or encoding; that requires per-scene metadata and actual archive inspection.

## Required next validation

Under the separately authorized Stage-0 read-only scope, inspect real L30/S30 Zarr array names, metadata, dtype, scale/offset and fill values. Map aliases only after checking product identifiers and scene metadata. Then run the adapter on a small sample of scenes, compare outputs against source metadata and independent QA counts, and only then promote archive integration.

## Integration regression

The adapter-to-FVC path is now covered end-to-end with [field, pixel, time] arrays: semantic blue/red/narrow-NIR channels are selected by role, Fmask cloud and QA-nodata observations are excluded through `clear_observation_mask`, and NaN fill values do not leak into valid FVC estimates. This is a synthetic contract test, not a real archive validation.
