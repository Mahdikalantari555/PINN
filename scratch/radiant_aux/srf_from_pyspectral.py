"""Convert sensor RSR files into the RADIANT ``SpectralResponse`` NPZ contract.

Source of the raw files is the pyspectral RSR data deposit on Zenodo
(``pyspectral_rsr_data.tgz``), which redistributes the published Landsat OLI and
Sentinel-2 MSI relative spectral responses. Downloading the primary ESA/USGS
files was not possible from this workstation (see
``Research/physics_registry/radiant_observation_inputs.md``), so this converter
records the mirror URL and the SHA-256 of the exact archive it read; that keeps
the input reproducible but it is a **secondary mirror**, not the primary source.

HDF5 layout (observed, pyspectral RSR data):
    <band>/wavelength  [N]  micrometres
    <band>/response    [N]  unitless relative response
    <band>.attrs["central_wavelength"]  micrometres

Output NPZ matches ``radiant.observations.SpectralResponse.from_npz``:
    wavelengths_nm [N] float64, band_names [K] <U, response [K,N] float64,
    source [] <U.

The converter needs ``h5py``; the runtime RADIANT package does not.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np

#: Sensor file name inside the archive -> (HLS family, published central wavelengths in nm)
#: Published centres are used only as a validation check, never to build the response.
SENSOR_FILES = {
    "L8_OLI": ("L30", "rsr_oli_Landsat-8.h5"),
    "L9_OLI": ("L30", "rsr_oli_tirs_Landsat-9.h5"),
    "S2A_MSI": ("S30", "rsr_msi_Sentinel-2A.h5"),
    "S2B_MSI": ("S30", "rsr_msi_Sentinel-2B.h5"),
    "S2C_MSI": ("S30", "rsr_msi_Sentinel-2C.h5"),
}

#: HLS internal band -> sensor band key, PER SENSOR FILE.
#: Explicit on purpose: the Landsat-9 file in the pyspectral deposit is numbered in
#: wavelength order (B6=1.374 um cirrus, B7=1.609 um SWIR1, B8=2.2 um SWIR2), so the
#: Landsat-8 numbering cannot be reused, and the MSI files use zero-padded keys.
BAND_KEYS = {
    "L8_OLI": {"blue": "B2", "green": "B3", "red": "B4",
               "nir08": "B5", "swir16": "B6", "swir22": "B7"},
    "L9_OLI": {"blue": "B2", "green": "B3", "red": "B4",
               "nir08": "B5", "swir16": "B7", "swir22": "B8"},
    "S2A_MSI": {"blue": "B02", "green": "B03", "red": "B04", "nir08": "B08",
                "nir08a": "B8A", "rededge05": "B05", "rededge06": "B06",
                "rededge07": "B07", "swir16": "B11", "swir22": "B12"},
    "S2B_MSI": {"blue": "B02", "green": "B03", "red": "B04", "nir08": "B08",
                "nir08a": "B8A", "rededge05": "B05", "rededge06": "B06",
                "rededge07": "B07", "swir16": "B11", "swir22": "B12"},
    "S2C_MSI": {"blue": "B02", "green": "B03", "red": "B04", "nir08": "B08",
                "nir08a": "B8A", "rededge05": "B05", "rededge06": "B06",
                "rededge07": "B07", "swir16": "B11", "swir22": "B12"},
}

#: Rough published HLS band centres (nm) used to reject a wrong band mapping.
#: Generous per-sensor tolerance because L30 and S30 differ (e.g. NIR 865 vs 833).
HLS_BAND_NOMINAL_NM = {
    "blue": 480.0, "green": 560.0, "red": 660.0, "nir08": 850.0, "nir08a": 864.0,
    "rededge05": 704.0, "rededge06": 740.0, "rededge07": 780.0,
    "swir16": 1610.0, "swir22": 2190.0,
}
NOMINAL_TOLERANCE_NM = 45.0

#: Tolerance for the central-wavelength sanity check (nm). OLI/MSI band centres
#: differ by a few nm between documents, so this is deliberately generous.
CENTRE_TOLERANCE_NM = 25.0

EXPECTED_CENTRES_NM = {
    "L8_OLI": {"B2": 482, "B3": 561, "B4": 655, "B5": 865, "B6": 1609, "B7": 2201},
    # Landsat-9 file is numbered in wavelength order: B7=SWIR1, B8=SWIR2.
    "L9_OLI": {"B2": 482, "B3": 561, "B4": 655, "B5": 865, "B7": 1609, "B8": 2201},
    "S2A_MSI": {"B02": 496, "B03": 560, "B04": 665, "B05": 704, "B06": 740, "B07": 781,
                "B08": 833, "B8A": 864, "B11": 1611, "B12": 2185},
    "S2B_MSI": {"B02": 496, "B03": 559, "B04": 665, "B05": 703, "B06": 739, "B07": 780,
                "B08": 833, "B8A": 864, "B11": 1611, "B12": 2184},
    # Sentinel-2C repeats the 2A optical design (published centres match 2A).
    "S2C_MSI": {"B02": 492, "B03": 560, "B04": 665, "B05": 704, "B06": 740, "B07": 783,
                "B08": 833, "B8A": 865, "B11": 1611, "B12": 2186},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rsr_bands(h5_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {band: (wavelength_nm, response)} from one pyspectral RSR file."""
    import h5py  # optional dependency, converter only

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with h5py.File(h5_path, "r") as handle:
        for band in handle.keys():
            group = handle[band]
            if "wavelength" not in group or "response" not in group:
                continue
            wl_um = np.asarray(group["wavelength"][:], dtype=float).ravel()
            resp = np.asarray(group["response"][:], dtype=float).ravel()
            if wl_um.size != resp.size or wl_um.size < 2:
                raise ValueError(f"{h5_path.name}:{band} malformed response")
            order = np.argsort(wl_um)
            out[band] = (wl_um[order] * 1000.0, resp[order])
    if not out:
        raise ValueError(f"{h5_path.name}: no band groups with wavelength/response found")
    return out


def interpolate_to_grid(bands, wavelengths_nm):
    """Interpolate every band response onto a common grid; zero outside its support."""
    rows = []
    for band in bands:
        wl, resp = bands[band]
        row = np.interp(wavelengths_nm, wl, resp, left=0.0, right=0.0)
        row = np.clip(row, 0.0, None)
        if row.sum() <= 0:
            raise ValueError(f"band {band} has no response on the requested grid")
        rows.append(row)
    return np.asarray(rows, dtype=float)


def build_srf_for_hls(sensor_key, bands, *, source):
    """Assemble (wavelengths_nm, hls_band_names, response) for one sensor."""
    family, _ = SENSOR_FILES[sensor_key]
    mapping = BAND_KEYS[sensor_key]
    wanted = {hls: key for hls, key in mapping.items() if key in bands}
    if not wanted:
        raise ValueError(f"no usable {family} bands in {sensor_key}")
    missing = [hls for hls, key in mapping.items() if key not in bands]
    if missing:
        raise ValueError(f"{sensor_key}: mapped sensor bands absent from file: {missing}")
    # Reject a wrong band map: computed centroid must be near the nominal HLS centre.
    for hls, key in wanted.items():
        wl, resp = bands[key]
        centroid = float(np.sum(wl * resp) / np.sum(resp))
        nominal = HLS_BAND_NOMINAL_NM[hls]
        if abs(centroid - nominal) > NOMINAL_TOLERANCE_NM:
            raise ValueError(
                f"{sensor_key}:{key} centroid {centroid:.1f} nm is not the "
                f"nominal {hls} centre {nominal:.0f} nm")
    hls_names = tuple(wanted)
    min_wl = min(bands[key][0][0] for key in wanted.values())
    max_wl = max(bands[key][0][-1] for key in wanted.values())
    # 1 nm grid, trimmed to the union support of the used bands.
    wavelengths_nm = np.arange(np.floor(min_wl), np.ceil(max_wl) + 1.0, 1.0)
    ordered = {hls: bands[key] for hls, key in wanted.items()}
    response = interpolate_to_grid(ordered, wavelengths_nm)
    return wavelengths_nm, hls_names, response


def validate_centres(sensor_key, bands):
    """Compare computed band centres with published values; return the report."""
    expected = EXPECTED_CENTRES_NM.get(sensor_key, {})
    report = {}
    for band, centre in expected.items():
        if band not in bands:
            continue
        wl, resp = bands[band]
        computed = float(np.sum(wl * resp) / np.sum(resp))
        delta = computed - centre
        report[band] = {"computed_nm": round(computed, 1), "published_nm": centre,
                        "delta_nm": round(delta, 1),
                        "within_tolerance": bool(abs(delta) <= CENTRE_TOLERANCE_NM)}
    failed = [b for b, r in report.items() if not r["within_tolerance"]]
    if failed:
        raise SystemExit(f"[FATAL] {sensor_key} central wavelength mismatch: {failed}")
    return report


def convert(archive: Path, out_dir: Path) -> dict:
    import shutil
    import tempfile

    archive = Path(archive)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_sha = sha256_file(archive)
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(archive, "r:gz") as tar:
            members = [m for m in tar.getmembers()
                       if m.isfile() and Path(m.name).name in
                       {name for _, name in SENSOR_FILES.values()}]
            tar.extractall(tmp, members=members)
        for sensor_key, (family, file_name) in SENSOR_FILES.items():
            path = Path(tmp) / file_name
            if not path.exists():
                # tar members may nest; locate by basename
                found = list(Path(tmp).rglob(file_name))
                if not found:
                    results[sensor_key] = {"status": "absent_in_archive"}
                    continue
                path = found[0]
            bands = read_rsr_bands(path)
            centre_report = validate_centres(sensor_key, bands)
            source = (f"pyspectral RSR deposit (secondary mirror of published {family} SRF); "
                      f"archive=pyspectral_rsr_data.tgz sha256={archive_sha}; "
                      f"member={file_name} sha256={sha256_file(path)}")
            wavelengths_nm, names, response = build_srf_for_hls(
                sensor_key, bands, source=source)
            out_path = out_dir / f"srf_{sensor_key.lower()}.npz"
            np.savez_compressed(
                out_path,
                wavelengths_nm=wavelengths_nm,
                band_names=np.asarray(names, dtype="<U"),
                response=response,
                source=np.asarray(source),
            )
            results[sensor_key] = {
                "status": "written",
                "path": str(out_path),
                "sha256": sha256_file(out_path),
                "hls_bands": list(names),
                "wavelength_range_nm": [float(wavelengths_nm[0]), float(wavelengths_nm[-1])],
                "centre_validation": centre_report,
                "member_sha256": sha256_file(path),
            }
        shutil.rmtree(tmp, ignore_errors=True)
    manifest = {"archive": str(archive), "archive_sha256": archive_sha,
                "claim": "secondary mirror of published sensor SRF; primary ESA/USGS file not retrieved",
                "sensors": results}
    (out_dir / "srf_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True,
                        help="pyspectral_rsr_data.tgz from the pyspectral Zenodo deposit")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = convert(args.archive, args.out_dir)
    print(json.dumps(manifest, indent=2))
    written = [k for k, v in manifest["sensors"].items() if v.get("status") == "written"]
    print(f"[srf] written={len(written)} {written} -> {args.out_dir}")
    return 0 if written else 2


if __name__ == "__main__":
    raise SystemExit(main())
