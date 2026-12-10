# HLS v2.0 Fmask QA decoder — evidence dossier

**Status:** decoder implementation and unit tests added; no real Zarr pixels have been read or evaluated in this task.  
**Module:** `scratch/synthetic_piml_lab/hls_qa.py`  
**Scope:** bit-packed QA interpretation for HLS L30 and S30 v2.0 only.

## 1. Authoritative sources inspected

1. **NASA/GSFC HLS Data Products.** https://hls.gsfc.nasa.gov/data-products/ — official product documentation inspected. It describes L30/S30 QA as an 8-bit bit-packed Fmask layer, notes that flags are not mutually exclusive after resampling, and explains that the final 30 m QA bits can be activated by any overlapping inner source pixel.
2. **Ju, J., Neigh, C., Sridhar, M., Claverie, M., Skakun, S., Roger, J.-C., Vermote, E., Dungan, J., & Ashokkumar, L. (2026).** *Harmonized Landsat and Sentinel-2 Product User Guide, Version 2.0*, April 2026, §§4.2 and 6.4, Table 9 and Appendix A. Official NASA/USGS user guide: https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf. Inspected the bit table and QA processing notes. HLS v2.0 uses Fmask 4.7 for cloud/shadow, dilates cloud and shadow by 150 m and records adjacency, and stores AOT classes in bits 6–7.
3. **NASA HLS Algorithms — Cloud Masking and Quality Assessment.** https://hls.gsfc.nasa.gov/algorithms/ — official algorithm page inspected for Fmask v4.7 provenance, cloud/shadow dilation, and L30/S30 QA semantics.

## 2. Verified HLS v2.0 bit contract

| Bits | Meaning | Decoder interpretation |
|---|---|---|
| 0 | Cirrus | Reserved/unused as a separate class in HLS v2.0 |
| 1 | Cloud | Flag |
| 2 | Adjacent to cloud/shadow | Flag |
| 3 | Cloud shadow | Flag |
| 4 | Snow/ice | Flag |
| 5 | Water | Flag |
| 6–7 | AOT level | 00 climatology, 10 low, 01 medium, 11 high when expressed in bit-6/bit-7 order |

The raw integer expression `(qa >> 6) & 0b11` yields codes 0=climatology, 1=medium, 2=low, 3=high. The decoder separately maps these to ordinal severity ranks 0=climatology, 1=low, 2=medium, 3=high so `max_aerosol_level` comparisons are meaningful. QA flags can co-occur; do not treat them as mutually exclusive categories.

## 3. Decoder policy

- Cloud and cloud shadow are always excluded from the clear mask.
- Adjacent cloud/shadow is excluded by default because HLS dilates cloud and shadow and marks the buffer separately; callers can explicitly disable this mask.
- Snow/ice is excluded by default.
- Water is returned as a separate flag and is **not** excluded by default. This preserves information that may be relevant to agricultural water conditions; a downstream land-cover-specific policy can mask it explicitly.
- High aerosol is excluded by default. `max_aerosol_level` uses the ordinal severity rank (0 climatology, 1 low, 2 medium, 3 high), not the raw two-bit code.
- `255` is treated as the repository's current Zarr QA nodata sentinel. It is not decoded as a stack of active flags.
- The parser accepts integer or exactly integral float arrays to support float32-stored QA, validates before casting to uint8, and rejects NaN, fractional, negative and out-of-range values.

## 4. Limits and required follow-up

This module decodes the QA contract only. It does not detect clouds, correct atmospheric effects, validate Fmask accuracy, read the HLS Zarr, or harmonize L30/S30 reflectance. The implementation must still be exercised against actual QA arrays and metadata under the separately authorized Stage-0 read-only diagnostic scope before any real-data pipeline is declared ready.

## 5. Unit-test result (2026-12-10)

Synthetic Lab CPU workflow [48625666423](https://github.com/Mahdikalantari555/PINN/actions/runs/48625666423) passed: 90 tests passed, 2 skipped; compilation and all existing CLI smokes passed. Static audit completed with 0 HIGH, 1 MEDIUM (the pre-existing fAPAR evaluator warning), and 0 waived. This verifies decoder software behavior on constructed byte values only; it does not validate any actual HLS Zarr values.

The policy choice for water and aerosol thresholds must be recorded in every experiment manifest. The HLS QA byte itself is not a calibrated probability of clear sky.


## 6. Microsoft Planetary Computer source cross-check (2026-12-10)

The public MPC STAC collection metadata was inspected directly for `hls2-l30` and `hls2-s30`. Both identify HLS Version 2.0, 30 m COG assets, and expose the product-specific band keys and semantic titles. The L30 collection lists B01-B07 as Coastal, Blue, Green, Red, NIR Narrow, SWIR1 and SWIR2, plus B09/B10/B11, angles and Fmask. The S30 collection lists B01-B12 and B8A with the expected Sentinel-2 roles; in particular B05-B07 are red-edge bands, B08 is broad NIR, and B8A is narrow NIR. This supports the current adapter's L30 B05 versus S30 B8A narrow-NIR mapping. MPC's STAC collection metadata does not itself expose scale/offset/nodata for each HLS asset in the item_assets listing, so actual item/raster metadata and downloaded array dtype still must be checked rather than inferred from the collection name.

The authoritative HLS v2.0 user guide (April 2026), Tables 6-7 and 9, confirms reflectance scale 0.0001 and fill -9999, L30 thermal B10/B11 as TOA brightness temperature in degrees Celsius with scale 0.01 and fill -9999, Fmask as uint8 with fill 255, and the AOT code ordering 00=climatology, 10=low, 01=medium, 11=high. The previous decoder mapped the raw AOT code 01/10 to ordinal levels in the wrong order. The decoder now exposes both raw `aerosol_code` and correctly ordered `aerosol_level` severity rank; tests assert the distinction. Sources: MPC STAC collections https://planetarycomputer.microsoft.com/api/stac/v1/collections/hls2-l30 and https://planetarycomputer.microsoft.com/api/stac/v1/collections/hls2-s30; NASA/USGS HLS User Guide https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf.
