# HLS L30/S30 band-role contract — evidence dossier

**Status:** metadata-only contract and unit tests; no actual Zarr arrays were loaded.  
**Module:** `scratch/synthetic_piml_lab/hls_contract.py`

## 1. Official source inspected

Ju et al. (2026), *Harmonized Landsat and Sentinel-2 Product User Guide, Version 2.0*, April 2026, §§3.3–3.4, Table 2 and Table 3; NASA/USGS: https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf. The official table identifies sensor-specific HLS band codes, nominal wavelength ranges, native resolutions, and the L30/S30 processing differences. The guide states that S30 MSI bands are adjusted toward OLI-like bandpasses except red-edge, water-vapor and cirrus bands; BRDF adjustment also has product-specific exceptions.

NASA/GSFC HLS Data Products: https://hls.gsfc.nasa.gov/data-products/ (product documentation and HLS product descriptions inspected).

## 2. Important product-specific collisions

A band code is not a universal spectral role across HLS products:

| HLS code | L30 role | S30 role |
|---|---|---|
| B05 | NIR narrow | Red-edge 1 |
| B06 | SWIR 1 | Red-edge 2 |
| B07 | SWIR 2 | Red-edge 3 |
| B09 | Cirrus | Water vapor |
| B10 | Thermal IR 1 (apparent BT) | Cirrus |
| B11 | Thermal IR 2 (apparent BT) | SWIR 1 |

For a comparable common optical stack, the contract maps:
- Blue: L30 B02 / S30 B02
- Green: L30 B03 / S30 B03
- Red: L30 B04 / S30 B04
- NIR narrow: L30 B05 / S30 B8A
- SWIR 1: L30 B06 / S30 B11
- SWIR 2: L30 B07 / S30 B12

HLS S30 also contains broad NIR B08 and red-edge B05–B07; L30 has no red-edge bands. Do not silently substitute S30 B08 for the NIR-narrow common channel.

## 3. Thermal boundary

L30 B10 and B11 are thermal infrared channels with apparent brightness-temperature values, not optical surface reflectance. They must not be concatenated into a reflectance tensor or treated as land-surface temperature without additional atmospheric/emissivity treatment. S30 B10 is cirrus and S30 B11 is SWIR 1, so code-only band matching is unsafe.

## 4. Implementation and limitations

The metadata contract resolves common semantic channels and rejects L30 thermal brightness-temperature bands from reflectance selections. It does not apply scaling/offsets, BRDF normalization, bandpass correction, atmospheric correction, or Zarr schema validation. It is a guard against band-role collisions, not a complete observation operator.

Before real data use, inspect per-scene metadata and actual array names/order/scales, then verify that the current archive's semantic aliases map to these official product roles. Keep L30 and S30 thermal/optical branches separate.


## 5. NBAR, TOA and scale/fill distinctions

The same official user guide's product-layer tables (Tables 6 and 7) distinguish the measurements:

- L30 B01–B07 are NBAR surface reflectance; B09 is TOA reflectance; B10/B11 are TOA brightness temperature in °C.
- S30 B01–B08, B8A, B11 and B12 are NBAR surface reflectance; B09/B10 are TOA reflectance.
- Reflectance layers are int16 with scale 0.0001 and fill −9999 in the official COG product tables. L30 thermal B10/B11 are int16 with scale 0.01 °C and fill −9999. Fmask is uint8 with fill 255.
- S30 B05–B07 are NBAR red-edge channels, but are not bandpass-adjusted to OLI. S30 B09 (water vapor) and B10 (cirrus) are TOA reflectance and are not BRDF-normalized/bandpass-adjusted in the same way as the common NBAR bands.

The code now distinguishes `nbar_surface_reflectance`, `toa_reflectance`, and `apparent_brightness_temperature`. The default reflectance-stack validator requires NBAR; TOA reflectance can only be admitted by explicitly setting `require_nbar=False`. Thermal BT is always rejected from a reflectance stack.
