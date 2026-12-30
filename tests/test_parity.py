"""The HTML build must return the same probabilities as the pickled models.

Runs the JavaScript tree walker over a grid of inputs with Node.js and
compares each probability with scikit-learn's predict_proba. Skipped when
Node.js is not installed.
"""

from __future__ import annotations

import csv
import io
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pytest

from export_model import export
from model import FEATURE_NAMES, load_model

ROOT = Path(__file__).resolve().parent.parent
PARITY_JS = ROOT / "tests" / "parity.js"
MODEL_JSON = ROOT / "web" / "model.json"

# The exported leaf values are float32 written as decimal text, so summing
# them in double precision drifts by a few parts in 10^7. That is far below
# the resolution of the 0-100 score, which the second test checks.
TOLERANCE = 1e-6

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js is not available"
)


@pytest.fixture(scope="module")
def by_model() -> dict[str, list[dict[str, str]]]:
    export(MODEL_JSON)
    result = subprocess.run(
        ["node", str(PARITY_JS)], capture_output=True, text=True, check=True
    )
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in csv.DictReader(io.StringIO(result.stdout)):
        grouped[row["model"]].append(row)
    return grouped


def _expected(name: str, rows: list[dict[str, str]]):
    frame = pd.DataFrame(
        [[float(row["n_chemo"]), float(row["delta"]), float(row["third"])] for row in rows],
        columns=FEATURE_NAMES[name],
    )
    return load_model(name).predict_proba(frame)[:, 1]


def test_both_models_are_covered(by_model):
    assert set(by_model) == set(FEATURE_NAMES)
    for rows in by_model.values():
        assert len(rows) > 2000


@pytest.mark.parametrize("name", list(FEATURE_NAMES))
def test_javascript_matches_scikit_learn(by_model, name):
    rows = by_model[name]
    worst = max(
        abs(float(row["probability"]) - reference)
        for row, reference in zip(rows, _expected(name, rows))
    )
    assert worst < TOLERANCE, f"{name}: largest difference {worst:.3g}"


@pytest.mark.parametrize("name", list(FEATURE_NAMES))
def test_scores_agree_as_whole_points(by_model, name):
    rows = by_model[name]
    for row, reference in zip(rows, _expected(name, rows)):
        assert round(float(row["probability"]) * 100) == round(reference * 100)
