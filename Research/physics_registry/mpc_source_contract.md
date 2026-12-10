# Microsoft Planetary Computer source contract — HLS and Sentinel-1

**Status:** public MPC collection metadata cross-checked; the local 996-scene archive has since been audited at pixel level in `../42_Stage0_Pixel_Level_Audit_HLS_S1_FA.md` (2026-12-10, `[data-contract]`). That audit answers §3 "Not verified" items 2–5 and records deviations `D1`–`D10`; it grants no model execution and does not admit Sentinel-1 into Stage-0.
**Scope:** identify the upstream products and their documented semantics before wiring local arrays into the observation pipeline.

## 1. HLS source collections

The current Microsoft Planetary Computer STAC catalog exposes two distinct HLS v2.0 collections:

- `hls2-l30`: Landsat 8/9 HLS L30, 30 m COG assets.
- `hls2-s30`: Sentinel-2A/B/C HLS S30, 30 m COG assets.

Both collection descriptions identify NASA/USGS HLS v2.0 hosted by Microsoft. HLS is already a processed harmonized product: surface reflectance, atmospheric correction, co-registration/common MGRS gridding, view-angle normalization and spectral bandpass adjustment are part of the upstream HLS processing. Do not apply a second atmospheric correction or blindly reapply BRDF/bandpass corrections.

The STAC collection `item_assets` exposes band keys and semantic roles, but the collection-level listing does not expose all per-asset raster scale/offset/nodata fields. Actual item assets and local raster metadata remain authoritative for the downloaded archive.

### Common narrow-NIR observation mapping

| Semantic role | HLS L30 | HLS S30 |
|---|---|---|
| Coastal | B01 | B01 |
| Blue | B02 | B02 |
| Green | B03 | B03 |
| Red | B04 | B04 |
| Narrow NIR | B05 | B8A |
| SWIR1 | B06 | B11 |
| SWIR2 | B07 | B12 |

Important: S30 B05/B06/B07 are red-edge bands; S30 B08 is broad NIR; B8A is narrow NIR. The current adapter's L30 B05 / S30 B8A mapping is consistent with the official HLS product guide and MPC STAC asset roles.

### HLS storage values (official HLS v2.0 product guide)

- Reflectance NBAR layers: int16, scale 0.0001, fill -9999.
- L30 B10/B11: TOA apparent brightness temperature in degrees Celsius, int16, scale 0.01, fill -9999. These are not land-surface temperature.
- S30 B10 is cirrus reflectance, not thermal.
- Fmask: uint8, fill 255.
- HLS QA bits: bit 0 reserved; bit 1 cloud; bit 2 cloud/shadow adjacency; bit 3 shadow; bit 4 snow/ice; bit 5 water; bits 6-7 AOT code. AOT codes are 00 climatology, 10 low, 01 medium, 11 high.

The Fmask decoder previously treated raw AOT codes as ordinal severity. This was incorrect because binary 10 means low while binary 01 means medium. It now exposes both the raw code and an ordinal severity rank. This matters for threshold policies even though the default policy excludes only high AOT.

## 2. Sentinel-1 source must be distinguished by collection

The MPC `sentinel-1-rtc` collection is derived from Sentinel-1 GRD Level-1 and then calibrated, radiometrically terrain corrected and orthorectified. Its STAC metadata describes separate polarization assets (`vv`, `vh`, `hh`, `hv`) as terrain-corrected gamma-nought values, float32, 10 m spatial resolution, with nodata -32768. It is not equivalent to raw GRD DN or an uncorrected GRD intensity image. RTC processing also flags radar-shadow areas.

Do not assume that an archive folder named `S1` contains this RTC product. The local metadata must identify whether the scenes came from `sentinel-1-rtc`, `sentinel-1-grd`, or another processing chain. Record polarization, orbit direction/relative orbit, acquisition time, pixel units (linear gamma0 versus dB), nodata and any applied log transform. If the source is RTC, keep gamma0 in linear power for physically consistent transformations and create dB only as an explicit derived representation: 10 log10(gamma0), with nonpositive/nodata pixels excluded.

The MPC RTC collection metadata also indicates that a Planetary Computer account is required for asset retrieval. Its collection license is listed as CC-BY-4.0.

## 3. What has and has not been verified

**Verified from public upstream metadata/documentation**
- HLS L30/S30 collection IDs, HLS v2.0 identity, 30 m COG delivery, band asset keys and roles.
- L30 versus S30 narrow-NIR mapping.
- HLS reflectance/thermal/Fmask scale and fill contract from the NASA/USGS HLS v2.0 product guide.
- HLS AOT two-bit categorical ordering.
- MPC Sentinel-1 RTC product lineage, gamma0 semantic description, polarization asset names, float32, 10 m and nodata -32768.

**Not verified**
- Whether the user's local subset was downloaded from these exact collection IDs or whether it has been reprocessed.
- Local Zarr array names, dtype, scale/offset, fill handling, units, CRS/transform, grid alignment, scene-to-array provenance and Fmask encoding. → **answered in `../42_Stage0_Pixel_Level_Audit_HLS_S1_FA.md` §3–§7**
- Whether the user's S1 data is RTC gamma0, GRD, linear power or dB. → **answered: RTC gamma-0, linear power, 10 m, nodata 0.0 (`42_` §9)**
- Whether the local archive retained original STAC item JSON and per-asset raster metadata. → **answered: no STAC item JSON; per-scene `MTL.json` only, and it does not record the thermal scale (`42_` §6, `D2`)**
- Radar shadow/layover flags and Sentinel-1 incident-angle metadata: absent from the local archive (`42_` §9).

## 4. Required Stage-0 archive audit

Before any real-data model run, read a small number of local scenes without modifying them and emit a manifest containing:
1. Original STAC collection ID, item ID, datetime, platform, tile, asset href/key and processing version.
2. Per-array dtype, shape, CRS, transform/resolution, nodata, scale, offset, min/max and finite fraction.
3. HLS product-specific band role mapping and QA value histogram; compare the Fmask histogram and clear fraction with the decoded QA.
4. Sentinel-1 polarization, orbit metadata, units/transform and nodata/shadow statistics.
5. A cross-sensor spatial-grid check; matching nominal 30 m HLS resolution does not by itself guarantee pixel-level alignment, and 10 m RTC SAR must be deliberately aggregated/resampled rather than naively stacked.

The audit must be read-only, produce machine-readable JSON/CSV plus a concise report, and fail closed on unknown product identity or encoding. Do not infer a source contract from folder names such as `L30`, `S30`, or `S1`.

## 5. Upstream references

- MPC HLS L30 STAC: https://planetarycomputer.microsoft.com/api/stac/v1/collections/hls2-l30
- MPC HLS S30 STAC: https://planetarycomputer.microsoft.com/api/stac/v1/collections/hls2-s30
- MPC Sentinel-1 RTC STAC: https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc
- NASA/USGS, *HLS Product User Guide v2.0* (April 2026): https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf
- Microsoft HLS collection ingestion notes: https://github.com/microsoft/planetary-computer-tasks/tree/main/datasets/hls2
