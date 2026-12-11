"""Render a compact, non-gating review report from pixel A1/A2 manifests."""
from __future__ import annotations


def _fmt(value, digits=3):
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _fit_label(fit):
    if not fit:
        return "—"
    return f"{fit.get('status','—')}:{fit.get('n_pairs','—')}/{_fmt(fit.get('rmse'))}"


def render(pixel_manifest, a2_manifest):
    pixels={int(x["field"]):x for x in pixel_manifest.get("fields",[])}
    models={int(x["field"]):x for x in a2_manifest.get("fields",[])}
    field_ids=sorted(set(pixels)|set(models))
    coverage=a2_manifest.get("coverage",{})
    lines=[
        "# Pixel A1/A2 archive review",
        "",
        "**This report is diagnostic only. It does not certify archive validity, crop-domain transfer, or stress-detection performance.**",
        "",
        f"- A2 status: `{a2_manifest.get('status','not_reported')}`",
        f"- Archive acceptance: `{a2_manifest.get('archive_acceptance','NOT_REPORTED')}`",
        f"- Test year: {a2_manifest.get('test_year','—')}",
        f"- Anchor mode: `{a2_manifest.get('temporal_mode','not_reported')}`",
        f"- Anchor config: `{a2_manifest.get('anchor_config',{}).get('detector','not_reported')}`; smoother: `{a2_manifest.get('anchor_config',{}).get('smoother','not_reported')}`; event selection: `{a2_manifest.get('anchor_config',{}).get('event_selection','not_reported')}`; score start: `{a2_manifest.get('anchor_config',{}).get('a2_score_start','not_reported')}`",
        f"- Fields with finite AGDD scores: {coverage.get('fields_with_agdd_scores','—')} / {coverage.get('total_fields','—')}",
        f"- Scored AGDD pixels: {coverage.get('agdd_scored_pixels','—')} / {coverage.get('total_pixels','—')} ({_fmt(coverage.get('pixel_fraction'))})",
        "",
        "## Per-field diagnostics",
        "",
        "| Field | Pixels | Median revisit (d) | S30 | Red fit (status:n/RMSE) | NIR fit (status:n/RMSE) | AGDD scored | AGDD fraction | Anchors (test year) | Multi-event pixels |",
        "|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    test_year=str(a2_manifest.get("test_year",""))
    warnings=[]
    for fid in field_ids:
        px=pixels.get(fid,{})
        model=models.get(fid,{})
        cadence=px.get("cadence",{})
        harmon=px.get("sensor_harmonization",{})
        fits=harmon.get("fits",{})
        red,nir=fits.get("red",{}),fits.get("nir",{})
        score=model.get("score_coverage",{}).get("agdd",{})
        anchors=model.get("anchor_counts",{}).get(test_year,"—")
        multi=model.get("multi_event_pixels",{}).get(test_year,"—")
        s30="yes" if harmon.get("s30_enabled") is True else ("no" if harmon.get("s30_enabled") is False else "—")
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            fid,px.get("n_pixels_retained","—"),_fmt(cadence.get("median_revisit_days"),1),
            s30,_fit_label(red),_fit_label(nir),
            score.get("pixels","—"),_fmt(score.get("pixel_fraction")),anchors,multi))
        if harmon.get("s30_enabled") is False:
            warnings.append(f"Field {fid}: S30 excluded; inspect per-band calibration status and pair counts.")
        for band,fit in (("red",red),("nir",nir)):
            if fit and fit.get("status") not in (None,"accepted"):
                warnings.append(f"Field {fid}: {band} calibration status is {fit.get('status')}.")
        seasonal=harmon.get("seasonal_residuals_by_year",{})
        for band,years in seasonal.items():
            for year,diag in years.items():
                if diag.get("rmse") is not None and float(diag["rmse"])>0.05:
                    warnings.append(f"Field {fid}: {band} seasonal residual RMSE exceeds 0.05 in {year}.")
        if isinstance(multi,(int,float)) and multi>0:
            warnings.append(f"Field {fid}: {multi} pixel(s) have multiple green-up events in {test_year}.")
        if isinstance(anchors,(int,float)) and isinstance(px.get("n_pixels_retained"),(int,float)):
            if anchors < px["n_pixels_retained"]:
                warnings.append(f"Field {fid}: anchor coverage is {anchors}/{px['n_pixels_retained']} retained pixels.")
        if score and score.get("pixels",0)==0:
            warnings.append(f"Field {fid}: no finite held-out AGDD scores.")
    lines.extend(["","## Review flags",""])
    if warnings:
        lines.extend(f"- {item}" for item in warnings)
    else:
        lines.append("- No automatic flags were generated from the available manifest fields.")
    lines.extend([
        "",
        "## Interpretation boundary",
        "",
        "- Review calibration support, per-year training residuals in the pixel-series manifest, valid-observation coverage, anchor dates, event multiplicity and score coverage before interpreting any map.",
        "- A finite score or successful pipeline execution is not a scientific pass.",
        "- The default retrospective WISE mode is not an online early-warning detector. The optional past-only mode remains subject to real-archive validation.",
        "- No G2 verdict, G3 permission, or superiority claim is changed by this report.",
        "",
    ])
    return "\n".join(lines)
