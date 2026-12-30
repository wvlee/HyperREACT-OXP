"""Unit tests for input validation and feature engineering."""

from __future__ import annotations

from datetime import date

import pytest

from preprocess import (
    ABSOLUTE,
    CHANGE,
    InputError,
    absolute_basophil_count,
    build_input,
    is_high_risk,
    risk_factors,
    risk_score,
)

ADMIN = date(2024, 8, 9)
PRIOR = date(2024, 7, 26)


def make(n_chemo=7, admin=ADMIN, prior=PRIOR, wbc=3.2, basophil=0.1, **extra):
    return build_input(n_chemo, admin, prior, wbc, basophil, **extra)


def make_change(prior_wbc=3.0, prior_basophil=0.05, **kwargs):
    return make(
        prior_wbc=prior_wbc, prior_basophil_pct=prior_basophil, model=CHANGE, **kwargs
    )


def test_absolute_basophil_count_matches_reference_formula():
    # WBC 3.2 x10^3/uL with 0.1% basophils is 3.2 cells/uL.
    assert absolute_basophil_count(3.2, 0.1) == pytest.approx(3.2)
    assert absolute_basophil_count(5.0, 2.0) == pytest.approx(100.0)


def test_interval_is_counted_in_days():
    assert make().delta == 14
    assert make(admin=date(2024, 8, 16)).delta == 21


def test_leap_day_interval():
    assert make(admin=date(2024, 3, 1), prior=date(2024, 2, 15)).delta == 15


@pytest.mark.parametrize("n_chemo", [0, 1, 2])
def test_early_cycles_are_refused(n_chemo):
    with pytest.raises(InputError, match="third cycle"):
        make(n_chemo=n_chemo)


def test_reversed_dates_are_refused():
    with pytest.raises(InputError, match="after the previous"):
        make(admin=PRIOR, prior=ADMIN)


def test_same_day_is_refused():
    with pytest.raises(InputError, match="after the previous"):
        make(admin=ADMIN, prior=ADMIN)


@pytest.mark.parametrize(
    "field,value",
    [("wbc", 0.0), ("wbc", -1.0), ("basophil", -0.1), ("basophil", 101.0)],
)
def test_out_of_range_laboratory_values_are_refused(field, value):
    with pytest.raises(InputError):
        make(**{field: value})


def test_missing_value_is_refused():
    with pytest.raises(InputError, match="Enter the white blood cell count"):
        build_input(7, ADMIN, PRIOR, None, 0.1)


def test_a_long_interval_is_still_scored():
    result = make(admin=date(2024, 12, 9))
    assert result.delta == 136
    assert result.notes == ()


@pytest.mark.parametrize(
    "n_chemo,expected", [(5, False), (6, True), (8, True), (9, False)]
)
def test_cycle_risk_range_follows_the_manuscript(n_chemo, expected):
    assert risk_factors(make(n_chemo=n_chemo))["cycle"] is expected


@pytest.mark.parametrize("days,expected", [(17, False), (18, True), (30, True)])
def test_interval_threshold(days, expected):
    admin = date(2024, 8, 9)
    prior = date.fromordinal(admin.toordinal() - days)
    assert risk_factors(make(admin=admin, prior=prior))["interval"] is expected


@pytest.mark.parametrize("basophil,expected", [(0.3, False), (0.31, False), (0.4, True)])
def test_basophil_threshold_at_ten_per_microlitre(basophil, expected):
    # WBC 2.5 x10^3/uL: 0.4% gives exactly 10/uL.
    assert risk_factors(make(wbc=2.5, basophil=basophil))["basophil"] is expected


@pytest.mark.parametrize(
    "probability,score", [(0.0, 0), (0.494, 49), (0.5, 50), (0.505, 50), (0.62, 62)]
)
def test_risk_score_rounds_to_whole_points(probability, score):
    assert risk_score(probability) == score


@pytest.mark.parametrize("score,high", [(49, False), (50, False), (51, True)])
def test_high_risk_group_starts_above_fifty(score, high):
    assert is_high_risk(score) is high


# The exploratory model, which uses the change in basophil count.


def test_change_is_this_cycle_minus_the_previous_one():
    result = make_change(wbc=4.0, basophil=0.2, prior_wbc=3.0, prior_basophil=0.1)
    assert result.model == CHANGE
    assert result.basocount == pytest.approx(8.0)
    assert result.prior_basocount == pytest.approx(3.0)
    assert result.basocount_change == pytest.approx(5.0)
    assert result.as_row() == [7.0, 14.0, pytest.approx(5.0)]


def test_absolute_model_ignores_the_previous_blood_count():
    result = make(prior_wbc=3.0, prior_basophil_pct=0.1)
    assert result.model == ABSOLUTE
    assert result.prior_basocount is None
    assert result.basocount_change is None
    assert result.as_row()[2] == pytest.approx(result.basocount)


def test_change_model_needs_the_previous_blood_count():
    with pytest.raises(InputError, match="previous cycle"):
        make(model=CHANGE)


@pytest.mark.parametrize("days,model", [(56, CHANGE), (57, ABSOLUTE), (90, ABSOLUTE)])
def test_cycles_too_far_apart_fall_back_to_the_absolute_model(days, model):
    prior = date.fromordinal(ADMIN.toordinal() - days)
    result = make_change(prior=prior)
    assert result.model == model
    assert bool(result.notes) is (model == ABSOLUTE)


def test_the_fallback_says_why():
    prior = date.fromordinal(ADMIN.toordinal() - 70)
    note = make_change(prior=prior).notes[0]
    assert "70 days apart" in note and "56 days" in note


def test_the_fallback_does_not_need_the_previous_blood_count():
    prior = date.fromordinal(ADMIN.toordinal() - 70)
    result = make(prior=prior, model=CHANGE)
    assert result.model == ABSOLUTE


@pytest.mark.parametrize(
    "prior_basophil,expected", [(0.11, False), (0.1, True), (0.05, True)]
)
def test_any_increase_counts_as_a_risk_factor(prior_basophil, expected):
    result = make_change(wbc=3.2, basophil=0.1, prior_wbc=3.2, prior_basophil=prior_basophil)
    assert result.model == CHANGE
    assert risk_factors(result)["basophil_change"] is expected


def test_the_previous_blood_count_is_checked_too():
    with pytest.raises(InputError, match="previous cycle"):
        make_change(prior_wbc=0.0)
    with pytest.raises(InputError, match="previous cycle"):
        make_change(prior_basophil=140.0)


def test_unknown_model_is_refused():
    with pytest.raises(InputError, match="Unknown model"):
        make(model="guess")
