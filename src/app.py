"""HyperREACT-OXP: pre-infusion risk stratification for oxaliplatin hypersensitivity.

Streamlit front end. The predictions live in model.py and all input rules
live in preprocess.py.
"""

from __future__ import annotations

import datetime as dt

import streamlit as st

from model import predict_probability
from preprocess import (
    ABSOLUTE,
    BASOPHIL_RISK_THRESHOLD,
    CHANGE,
    CHANGE_RISK_THRESHOLD,
    CYCLE_RISK_RANGE,
    HIGH_RISK_CUTOFF,
    INTERVAL_RISK_THRESHOLD,
    InputError,
    build_input,
    is_high_risk,
    risk_factors,
    risk_score,
)

APP_TITLE = "HyperREACT-OXP"
APP_SUBTITLE = (
    "Hypersensitivity Risk Evaluation Associated with ChemoTherapy: Oxaliplatin"
)

MODEL_LABELS = {
    ABSOLUTE: "Absolute basophil count",
    CHANGE: "Change in basophil count",
}

MODEL_NOTE = {
    ABSOLUTE: (
        "Scored with the absolute basophil count model, the final model of the "
        "manuscript."
    ),
    CHANGE: (
        "Scored with the change in basophil count model, an exploratory post hoc "
        "model (AUROC 0.793, 95% CI 0.729-0.858). Treat its output as "
        "hypothesis-generating."
    ),
}

HELP = {
    "cycle": (
        "Number of oxaliplatin administrations the patient has already received, "
        "counting the one being planned. Enter 3 or more."
    ),
    "admin": "Scheduled date of the oxaliplatin administration being assessed.",
    "prior": "Date of the most recent previous oxaliplatin administration.",
    "wbc": (
        "Most recent white blood cell count before each administration, "
        "in ×10³/µL (reference 4.0–10.0)."
    ),
    "basophil": (
        "Basophil percentage from the same complete blood count as the white "
        "blood cell count, in % (reference 0–2)."
    ),
}

DISCLAIMER = (
    "This software estimates the risk of an immediate hypersensitivity reaction "
    "for reference only. It does not replace clinical judgement, diagnosis or "
    "treatment, and it is not a diagnostic device. Discuss management of "
    "hypersensitivity risk with a drug allergy specialist."
)

SCOPE = (
    "Intended for adults aged 18 years or older with colorectal cancer who have "
    "received at least 3 cycles of oxaliplatin."
)

PERFORMANCE = (
    "Internal validation results: AUROC 0.792 (95% CI 0.725-0.855), sensitivity "
    "0.824 and specificity 0.598 at the 0.50 cutoff. The model was developed in a "
    "balanced 1:1 case-control sample, so the score ranks risk and is not an "
    "expected event rate in routine practice."
)

RECOMMENDATION = [
    "Watch the patient closely during the infusion. Premedication does not rule "
    "out a reaction.",
    "Keep watching after the infusion ends.",
    "Consider further assessment before the next dose. Skin testing is one option.",
]


def _intro() -> None:
    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)
    st.info(DISCLAIMER)
    st.caption(SCOPE)


def _model_choice() -> str:
    st.subheader("Model")
    name = st.radio(
        "Third predictor",
        [ABSOLUTE, CHANGE],
        format_func=MODEL_LABELS.get,
        horizontal=True,
        label_visibility="collapsed",
    )
    st.caption(MODEL_NOTE[name])
    return name


def _input_form(name: str):
    st.subheader("Patient information")
    needs_previous = name == CHANGE
    today = dt.date.today()
    earliest = today - dt.timedelta(days=365 * 5)
    latest = today + dt.timedelta(days=365)

    with st.form("predictors"):
        this_cycle, previous_cycle = st.columns(2)
        this_cycle.markdown("**This cycle**")
        previous_cycle.markdown("**Previous cycle**")

        n_chemo = this_cycle.number_input(
            "Cumulative cycle of oxaliplatin administration (cycles)",
            min_value=0, max_value=40, value=0, step=1, help=HELP["cycle"],
        )
        previous_cycle.text_input(
            "Previous cumulative cycle",
            value=str(n_chemo - 1) if n_chemo > 1 else "—",
            disabled=True,
            label_visibility="visible",
        )

        admin_date = this_cycle.date_input(
            "Oxaliplatin administration date", value=today,
            min_value=earliest, max_value=latest,
            help=HELP["admin"], format="YYYY-MM-DD",
        )
        prior_date = previous_cycle.date_input(
            "Prior oxaliplatin administration date",
            value=today - dt.timedelta(days=14),
            min_value=earliest, max_value=latest,
            help=HELP["prior"], format="YYYY-MM-DD",
        )

        wbc = this_cycle.number_input(
            "White blood cell count (×10³/µL)",
            min_value=0.0, max_value=500.0, value=0.0, step=0.1,
            format="%.1f", help=HELP["wbc"],
        )
        prior_wbc = previous_cycle.number_input(
            "White blood cell count before the previous cycle (×10³/µL)",
            min_value=0.0, max_value=500.0, value=0.0, step=0.1,
            format="%.1f", disabled=not needs_previous,
        )

        basophil = this_cycle.number_input(
            "Basophil proportion (%)",
            min_value=0.0, max_value=100.0, value=0.0, step=0.1,
            format="%.1f", help=HELP["basophil"],
        )
        prior_basophil = previous_cycle.number_input(
            "Basophil proportion before the previous cycle (%)",
            min_value=0.0, max_value=100.0, value=0.0, step=0.1,
            format="%.1f", disabled=not needs_previous,
        )

        submitted = st.form_submit_button("Predict risk", type="primary")

    return (
        submitted, n_chemo, admin_date, prior_date, wbc, basophil,
        prior_wbc if needs_previous else None,
        prior_basophil if needs_previous else None,
    )


def _risk_gauge(score: int, high: bool) -> None:
    st.metric("Hypersensitivity risk score", f"{score} / 100")
    st.progress(score / 100)
    label = "High risk" if high else "Low risk"
    colour = "red" if high else "blue"
    st.markdown(f"### :{colour}[{label}]")
    st.caption(f"A score above {HIGH_RISK_CUTOFF} points is classified as high risk.")


def _factor_panel(model_input, factors: dict[str, bool]) -> None:
    low, high = CYCLE_RISK_RANGE
    rows = [
        ("Cumulative cycle", f"{model_input.n_chemo} cycles",
         factors["cycle"], f"risk range {low}-{high}"),
        ("Dosing interval", f"{model_input.delta} days",
         factors["interval"], f"risk range ≥{INTERVAL_RISK_THRESHOLD} days"),
    ]
    if model_input.model == ABSOLUTE:
        rows.append((
            "Absolute basophil count", f"{model_input.basocount:.1f}/µL",
            factors["basophil"], f"risk range ≥{BASOPHIL_RISK_THRESHOLD:g}/µL",
        ))
    else:
        change = model_input.basocount_change
        rows.append((
            "Change in basophil count",
            f"{'+' if change > 0 else ''}{change:.1f}/µL",
            factors["basophil_change"],
            f"risk range ≥{CHANGE_RISK_THRESHOLD:g}/µL, from "
            f"{model_input.prior_basocount:.1f} to {model_input.basocount:.1f}/µL",
        ))

    for name, value, flagged, rule in rows:
        colour = "red" if flagged else "blue"
        st.markdown(f"**{name}**  \n:{colour}[{value}]")
        st.caption(rule)


def _result(model_input) -> None:
    probability = predict_probability(model_input)
    score = risk_score(probability)
    high = is_high_risk(score)
    factors = risk_factors(model_input)

    st.subheader("Predicted hypersensitivity risk")
    left, middle, right = st.columns(3)
    with left:
        _risk_gauge(score, high)
    with middle:
        st.markdown("#### Risk factors")
        _factor_panel(model_input, factors)
    with right:
        st.markdown("#### Recommendation")
        if high:
            for line in RECOMMENDATION:
                st.markdown(f"- {line}")
        else:
            st.markdown(
                "- The model does not flag this administration. Use your usual "
                "premedication and monitoring."
            )

    for note in model_input.notes:
        st.info(note)
    st.caption(PERFORMANCE)
    st.caption(MODEL_NOTE[model_input.model])


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="HR", layout="wide")
    _intro()
    name = _model_choice()
    (
        submitted, n_chemo, admin_date, prior_date, wbc, basophil,
        prior_wbc, prior_basophil,
    ) = _input_form(name)
    if not submitted:
        return
    try:
        model_input = build_input(
            n_chemo or None, admin_date, prior_date, wbc or None, basophil,
            prior_wbc=prior_wbc or None,
            prior_basophil_pct=prior_basophil,
            model=name,
        )
    except InputError as error:
        st.error(str(error))
        return
    _result(model_input)


if __name__ == "__main__":
    main()
