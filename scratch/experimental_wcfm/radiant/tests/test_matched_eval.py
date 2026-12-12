"""Matched evaluation: same hidden tokens for every method, no future or same-day information."""
from dataclasses import replace
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from radiant.baselines import persistence_last_valid  # noqa: E402
from radiant.matched_eval import (hidden_token_table, hidden_token_view, matched_metrics,  # noqa: E402
                                  persistence_on_hidden, token_dates, training_calendar)
from radiant.simulator import generate_twin  # noqa: E402


def chunk(days, values, *, visible=None, farm="farm_1", start="2020-01-01"):
    """One pixel, `values` per token [n_tokens, n_bands]; tokens that are not visible hold NaN."""
    values = np.asarray(values, float)
    visible = np.ones(len(days), bool) if visible is None else np.asarray(visible, bool)
    reflectance = np.where(visible[:, None], values, np.nan)[None]
    band = np.broadcast_to(visible[:, None], reflectance.shape).copy()
    base = generate_twin(2, 120, 1).batch          # twin needs two pixels; keep the first only
    return replace(base, reflectance=reflectance, reflectance_mask=band, token_mask=visible[None],
                   day_index=np.asarray(days, int)[None], group_id=np.array([farm]),
                   **{name: _first_pixel(base, name) for name in ("sensor_id", "platform_id", "pixel_id", "scene_id")},
                   metadata={"start_date": start})


def _first_pixel(batch, name):
    value = getattr(batch, name)
    return None if value is None else np.asarray(value)[:1]


def test_token_dates_follow_the_chunk_start_date():
    assert token_dates(chunk([0, 31, 59], [[.1], [.2], [.3]]))[0].tolist() == \
        [np.datetime64("2020-01-01"), np.datetime64("2020-02-01"), np.datetime64("2020-02-29")]


def test_hidden_view_hides_only_valid_tokens_and_is_fixed_by_the_seed():
    c = chunk([5, 15, 25, 35, 45], np.full((5, 2), .2), visible=[1, 1, 0, 1, 1])
    first, hidden = hidden_token_view(c, seed=4, fraction=0.6)
    again, hidden_again = hidden_token_view(c, seed=4, fraction=0.6)
    assert (hidden == hidden_again).all() and (first.token_mask == again.token_mask).all()
    assert not hidden[0, 2] and not (hidden & ~np.asarray(c.token_mask, bool)).any()
    assert not (np.asarray(first.token_mask, bool) & hidden).any()      # hidden means invisible in the context
    assert (np.asarray(c.token_mask, bool) & ~np.asarray(first.token_mask, bool) == hidden).all()
    # Hiding is by visibility: the observed values stay in the arrays, which is
    # why the model tests must show that hidden values cannot reach a prediction.
    assert np.allclose(np.asarray(first.reflectance)[0, hidden[0]], np.asarray(c.reflectance)[0, hidden[0]])


def test_persistence_uses_the_last_earlier_visible_token_only():
    c = chunk([5, 15, 25, 35], [[.10, .11], [.20, .21], [.30, .31], [.40, .41]])
    hidden = np.array([[False, False, True, False]])
    out = persistence_on_hidden(c, replace(c, token_mask=~hidden), hidden)
    assert np.allclose(out[0, 2], [.20, .21])          # day 15, not the hidden day 25 and not the future day 35
    assert np.isnan(out[0, [0, 1, 3]]).all()            # nothing is predicted where nothing is hidden


def test_same_day_observations_are_collapsed_and_never_used_for_the_same_day():
    c = chunk([5, 5, 20], [[.1, .1], [.9, .9], [.3, .3]])
    hidden = np.array([[False, True, False]])          # the second of two same-day tokens is hidden
    out = persistence_on_hidden(c, replace(c, token_mask=~hidden), hidden)
    assert np.isnan(out[0, 1]).all()                   # the same-day sibling is not used (no earlier day)
    hidden = np.array([[False, False, True]])
    out = persistence_on_hidden(c, replace(c, token_mask=~hidden), hidden)
    assert np.allclose(out[0, 2], [.5, .5])            # median of the same-day pair
    with pytest.raises(ValueError, match="strictly increasing"):
        persistence_last_valid(np.array([[.1, .2]]), np.array(["2020-01-05", "2020-01-05"]), np.array(["2020-01-20"]))


def test_training_calendar_is_the_day_of_year_median_of_training_chunks_only():
    def at(year, value, farm):
        return chunk([100], [[value, value, value]], farm=farm, start=f"{year}-01-01")

    train = [at(2020, .1, "farm_3"), at(2021, .2, "farm_4"), at(2022, .3, "farm_5")]
    targets = np.array(["2024-04-10", "2024-08-01"], dtype="datetime64[D]")
    calendar = training_calendar(train, targets)
    assert calendar.shape == (2, 3)
    assert np.allclose(calendar[0], .2) and np.isnan(calendar[1]).all()    # outside the window: no value, no fill
    # The calendar is built from exactly the chunks handed to it, whatever their order;
    # the runner passes training-partition chunks only.
    assert np.allclose(training_calendar(train, targets), training_calendar(train[::-1], targets), equal_nan=True)
    assert not np.allclose(training_calendar(train, targets)[0], training_calendar(train + [at(2024, .9, "farm_9")], targets)[0])


def test_hidden_token_table_marks_same_day_visible_siblings():
    c = chunk([5, 5, 20], [[.1, .1], [.9, .9], [.3, .3]], farm="farm_7")
    hidden = np.array([[False, True, False]])
    context = replace(c, token_mask=~hidden)
    calendar_dates = np.array(["2020-01-06", "2020-01-21"], dtype="datetime64[D]")
    table = hidden_token_table(c, context, hidden, None, calendar_dates, np.full((2, 2), .25))
    assert table["observed"].shape == (1, 2) and np.allclose(table["observed"], .9)
    assert table["model"] is None and (table["groups"] == "farm_7").all()
    assert table["same_day_visible_sibling"].tolist() == [True] and np.allclose(table["calendar"], .25)
    hidden = np.array([[False, False, True]])
    table = hidden_token_table(c, replace(c, token_mask=~hidden), hidden, np.zeros((1, 3, 2)), calendar_dates,
                               np.full((2, 2), .25))
    assert table["same_day_visible_sibling"].tolist() == [False] and np.allclose(table["calendar"], .25)


def _table(observed, model, calendar, persistence, groups):
    n = len(observed)
    return {"observed": np.asarray(observed, float), "model": None if model is None else np.asarray(model, float),
            "calendar": np.asarray(calendar, float), "persistence": np.asarray(persistence, float),
            "groups": np.asarray(groups), "same_day_visible_sibling": np.zeros(n, bool)}


def test_metrics_are_computed_on_the_tokens_every_method_predicts():
    y = np.array([[.2, .2], [.4, .4], [.6, .6]])
    table = _table(y, y + .01, np.array([[.3, .3], [.5, .5], [np.nan, np.nan]]),
                   np.array([[.1, .1], [np.nan, np.nan], [.7, .7]]), ["farm_a", "farm_b", "farm_a"])
    out = matched_metrics([table], band_names=["b1", "b2"], n_boot=100)
    assert out["n_hidden_tokens"] == 3 and out["n_common_tokens"] == 1
    common = out["all_common_tokens"]
    assert common["n_farms"] == 1 and "paired_farm_bootstrap_MAE" not in common
    for method, mae in (("model", .01), ("calendar", .1), ("persistence", .1)):
        assert common["methods"][method]["pooled"]["MAE"] == pytest.approx(mae)
        assert common["methods"][method]["per_band"]["b1"]["n"] == 1
    assert out["n_tokens_without_prediction_by_method"] == {"model": 0, "calendar": 1, "persistence": 1}


def test_paired_bootstrap_resamples_farms_and_baselines_alone_need_no_model():
    y = np.tile(np.array([[.2], [.4]]), (3, 1))
    groups = np.repeat(["farm_a", "farm_b", "farm_c"], 2)
    out = matched_metrics([_table(y, y + .02, y + .11, y + .05, groups)], band_names=["b"], n_boot=200)
    common = out["all_common_tokens"]
    assert common["n_farms"] == 3 and common["n_tokens"] == 6
    paired = common["paired_farm_bootstrap_MAE"]
    assert paired["calendar"]["delta_MAE_baseline_minus_model"] == pytest.approx(.09)
    assert paired["persistence"]["delta_MAE_baseline_minus_model"] == pytest.approx(.03)
    assert all(row["n_groups"] == 3 for row in paired.values())
    alone = matched_metrics([_table(y, None, y + .11, y + .05, groups)], band_names=["b"], n_boot=100)
    assert sorted(alone["all_common_tokens"]["methods"]) == ["calendar", "persistence"]
    assert "paired_farm_bootstrap_MAE" not in alone["all_common_tokens"]
    assert alone["claim"].startswith("reconstruction of hidden observations")
