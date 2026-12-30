"""Export the calibrated models to JSON for the offline HTML build.

The exported file holds, for each model, the boosted trees as flat
arrays, the booster base margin and the two sigmoid calibration
coefficients. That is everything needed to reproduce predict_proba
outside Python.

Usage:
    python export_model.py ../web/model.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from model import FEATURE_NAMES, MODEL_FILES, load_model

OUT_DEFAULT = Path(__file__).resolve().parent.parent / "web" / "model.json"


def _flatten(tree: dict, features: list[str]) -> dict:
    """Turn one dumped tree into parallel arrays indexed by node number."""
    nodes: dict[int, dict] = {}

    def collect(node: dict) -> None:
        nodes[node["nodeid"]] = node
        for child in node.get("children", []):
            collect(child)

    collect(tree)
    order = sorted(nodes)
    index = {node_id: position for position, node_id in enumerate(order)}

    feature, threshold, left, right, missing, leaf = [], [], [], [], [], []
    for node_id in order:
        node = nodes[node_id]
        if "leaf" in node:
            feature.append(-1)
            threshold.append(0.0)
            left.append(-1)
            right.append(-1)
            missing.append(-1)
            leaf.append(float(node["leaf"]))
        else:
            split = node["split"]
            position = (
                int(split[1:]) if split.startswith("f") and split[1:].isdigit()
                else features.index(split)
            )
            feature.append(position)
            threshold.append(float(node["split_condition"]))
            left.append(index[node["yes"]])
            right.append(index[node["no"]])
            missing.append(index[node["missing"]])
            leaf.append(0.0)

    return {
        "feature": feature,
        "threshold": threshold,
        "left": left,
        "right": right,
        "missing": missing,
        "leaf": leaf,
    }


def _one_model(name: str) -> dict:
    model = load_model(name)
    calibrated = model.calibrated_classifiers_
    if len(calibrated) != 1:
        raise RuntimeError(
            f"The {name} model has {len(calibrated)} calibrated classifiers, expected one."
        )
    estimator = calibrated[0].estimator
    booster = estimator.get_booster()
    calibrator = calibrated[0].calibrators[0]

    # Early stopping leaves trees in the booster that the model does not
    # use: predict_proba stops at best_iteration, so the export must too.
    best = getattr(estimator, "best_iteration", None)
    dumps = booster.get_dump(dump_format="json")
    if best is not None:
        dumps = dumps[: best + 1]

    config = json.loads(booster.save_config())
    base_score = float(config["learner"]["learner_model_param"]["base_score"])
    features = FEATURE_NAMES[name]

    return {
        "features": features,
        "base_margin": math.log(base_score / (1.0 - base_score)),
        "calibration": {"a": float(calibrator.a_), "b": float(calibrator.b_)},
        "trees": [_flatten(json.loads(t), features) for t in dumps],
    }


def export(path: Path = OUT_DEFAULT) -> Path:
    payload = {name: _one_model(name) for name in MODEL_FILES}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")))
    return path


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_DEFAULT
    written = export(target)
    print(f"wrote {written} ({written.stat().st_size / 1024:.0f} KB)")
