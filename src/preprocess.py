"""Input handling for the oxaliplatin hypersensitivity risk models.

Two models share the first two predictors, cumulative cycle count and
dosing interval in days. They differ in the third:

- "absolute": the absolute basophil count at this cycle, in cells/uL.
  This is the final model of the manuscript.
- "change": the change in absolute basophil count from the previous
  cycle to this one, in cells/uL. This is the exploratory post hoc
  model, and it applies to consecutive cycles only.

Everything here is pure Python so that the same rules can be reused by
the Streamlit app, by the tests, and by the JavaScript port.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

ABSOLUTE = "absolute"
CHANGE = "change"

# Risk-associated ranges reported in the manuscript (Figures 3 and 4B).
CYCLE_RISK_RANGE = (6, 8)          # cycles, inclusive
INTERVAL_RISK_THRESHOLD = 18       # days, at or above
BASOPHIL_RISK_THRESHOLD = 10.0     # cells/uL, at or above
CHANGE_RISK_THRESHOLD = 0.0        # cells/uL, at or above: no decrease

# Classification cutoff prespecified in the manuscript.
HIGH_RISK_CUTOFF = 50              # risk score points, above this value

# Two administrations further apart than this are not treated as
# consecutive cycles, so the change in basophil count is not meaningful
# and the absolute model is used instead.
MAX_CONSECUTIVE_INTERVAL = 56      # days (8 weeks)

# Plausible entry ranges. Values outside these are refused; values inside
# but unusual raise a warning the user can override.
MIN_CYCLE = 3
MAX_CYCLE = 40
MIN_INTERVAL = 1
MAX_WBC = 500.0                    # x10^3/uL
MAX_BASOPHIL_PCT = 100.0           # %


class InputError(ValueError):
    """Raised when an entry cannot be used for prediction."""


@dataclass(frozen=True)
class ModelInput:
    """The values a model consumes, and any note to show with the result."""

    n_chemo: int
    delta: int
    basocount: float
    prior_basocount: float | None
    model: str
    notes: tuple[str, ...] = ()

    @property
    def basocount_change(self) -> float | None:
        """Change in absolute basophil count since the previous cycle."""
        if self.prior_basocount is None:
            return None
        return self.basocount - self.prior_basocount

    def as_row(self) -> list[float]:
        """Feature values in the order the chosen model expects."""
        third = self.basocount if self.model == ABSOLUTE else self.basocount_change
        return [float(self.n_chemo), float(self.delta), float(third)]


def absolute_basophil_count(wbc: float, basophil_pct: float) -> float:
    """Absolute basophil count in cells/uL.

    WBC is given in x10^3/uL and the basophil share as a percentage, so
    wbc * 1000 * pct / 100 reduces to wbc * pct * 10.
    """
    return wbc * basophil_pct * 10.0


def dosing_interval(admin: date, prior_admin: date) -> int:
    """Days between the previous administration and the planned one."""
    return (admin - prior_admin).days


def _check_blood_count(wbc, basophil_pct, where: str) -> None:
    """Refuse values that cannot be used."""
    if wbc is None or basophil_pct is None:
        raise InputError(
            f"Enter the white blood cell count and basophil proportion {where}."
        )
    if wbc <= 0 or wbc > MAX_WBC:
        raise InputError(
            f"White blood cell count {where} must be between 0 and {MAX_WBC:g}."
        )
    if basophil_pct < 0 or basophil_pct > MAX_BASOPHIL_PCT:
        raise InputError(
            f"Basophil proportion {where} must be between 0 and {MAX_BASOPHIL_PCT:g}%."
        )


def build_input(
    n_chemo: int | None,
    admin_date: date | None,
    prior_admin_date: date | None,
    wbc: float | None,
    basophil_pct: float | None,
    prior_wbc: float | None = None,
    prior_basophil_pct: float | None = None,
    model: str = ABSOLUTE,
) -> ModelInput:
    """Validate the entries and derive the features of the chosen model.

    Raises InputError when a value is missing or cannot be used. A model
    switch comes back as a note.
    """
    if model not in (ABSOLUTE, CHANGE):
        raise InputError(f"Unknown model {model!r}.")
    if None in (n_chemo, admin_date, prior_admin_date):
        raise InputError("All fields are required.")

    if n_chemo != int(n_chemo):
        raise InputError("Cumulative cycle count must be a whole number.")
    n_chemo = int(n_chemo)

    if n_chemo < MIN_CYCLE:
        raise InputError(
            "The model was developed for the third cycle onwards; "
            f"enter {MIN_CYCLE} or more."
        )
    if n_chemo > MAX_CYCLE:
        raise InputError(f"Cumulative cycle count above {MAX_CYCLE} is not supported.")

    delta = dosing_interval(admin_date, prior_admin_date)
    if delta < MIN_INTERVAL:
        raise InputError(
            "The planned administration date must come after the previous one."
        )

    notes: list[str] = []
    if model == CHANGE and delta > MAX_CONSECUTIVE_INTERVAL:
        notes.append(
            f"The two administrations are {delta} days apart, which is more than "
            f"the {MAX_CONSECUTIVE_INTERVAL} days within which cycles are treated "
            "as consecutive. The change in basophil count is not meaningful here, "
            "so the absolute basophil count model was used instead."
        )
        model = ABSOLUTE

    _check_blood_count(wbc, basophil_pct, "for this cycle")

    prior_basocount = None
    if model == CHANGE:
        _check_blood_count(prior_wbc, prior_basophil_pct, "for the previous cycle")
        prior_basocount = absolute_basophil_count(prior_wbc, prior_basophil_pct)

    return ModelInput(
        n_chemo=n_chemo,
        delta=delta,
        basocount=absolute_basophil_count(wbc, basophil_pct),
        prior_basocount=prior_basocount,
        model=model,
        notes=tuple(notes),
    )


def risk_score(probability: float) -> int:
    """Predicted probability as the 0-100 risk score shown to the user."""
    return int(round(probability * 100))


def is_high_risk(score: int) -> bool:
    """True when the score falls in the high-risk group."""
    return score > HIGH_RISK_CUTOFF


def risk_factors(model_input: ModelInput) -> dict[str, bool]:
    """Whether each predictor of the chosen model is in its risk range."""
    low, high = CYCLE_RISK_RANGE
    factors = {
        "cycle": low <= model_input.n_chemo <= high,
        "interval": model_input.delta >= INTERVAL_RISK_THRESHOLD,
    }
    if model_input.model == ABSOLUTE:
        factors["basophil"] = model_input.basocount >= BASOPHIL_RISK_THRESHOLD
    else:
        factors["basophil_change"] = (
            model_input.basocount_change >= CHANGE_RISK_THRESHOLD
        )
    return factors
