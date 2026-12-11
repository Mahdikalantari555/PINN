from local_tools.pixel_a2_review import render


def test_review_report_summarizes_calibration_coverage_and_flags():
    pixels={"fields":[{"field":184,"n_pixels_retained":200,
        "cadence":{"median_revisit_days":7.0},
        "sensor_harmonization":{"s30_enabled":False,"fits":{
            "red":{"status":"insufficient_dates","n_pairs":100},
            "nir":{"status":"insufficient_dates","n_pairs":100}},
            "seasonal_residuals_by_year":{"red":{"2024":{"n_pairs":80,"rmse":.07}}}}}]}
    a2={"status":"finite_scores_present_review_required","archive_acceptance":"NOT_EVALUATED",
        "test_year":2025,"temporal_mode":"past_only_trailing_polynomial_anchor",
        "anchor_config":{"detector":"project_online_trailing_macd","smoother":"past_only_trailing_local_polynomial","a2_score_start":"confirmation_date","event_selection":"first_confirmed_event_per_calendar_year"},
        "coverage":{"fields_with_agdd_scores":1,"total_fields":1,
                    "agdd_scored_pixels":120,"total_pixels":200,"pixel_fraction":.6},
        "fields":[{"field":184,"score_coverage":{"agdd":{"pixels":120,"pixel_fraction":.6}},
            "anchor_counts":{"2025":150},"multi_event_pixels":{"2025":3}}]}
    report=render(pixels,a2)
    assert "diagnostic only" in report
    assert "S30" in report and "insufficient_dates" in report
    assert "120 / 200" in report
    assert "multiple green-up events" in report
    assert "confirmation_date" in report
    assert "first_confirmed_event_per_calendar_year" in report
    assert "seasonal residual RMSE exceeds 0.05" in report
    assert "No G2 verdict" in report


def test_review_report_handles_empty_or_minimal_manifests():
    report=render({"fields":[]},{"fields":[],"status":"blocked_no_finite_agdd_scores"})
    assert "blocked_no_finite_agdd_scores" in report
    assert "No automatic flags" in report
