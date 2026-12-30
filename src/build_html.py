"""Build the standalone HTML calculator.

Inlines the exported model into web/template.html and writes index.html at
the repository root, so that the result is one file that runs offline with no
server and no network access. The root is also what GitHub Pages serves.

Usage:
    python build_html.py
"""

from __future__ import annotations

import base64
import json
from datetime import date
from pathlib import Path

from export_model import export

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
TEMPLATE = WEB / "template.html"
MODEL_JSON = WEB / "model.json"
OUTPUT = ROOT / "index.html"

FONT = WEB / "fonts" / "DMSans-latin.woff2"

MODEL_LABEL = "model 2026-05-27 (calibrated XGBoost, 3 predictors)"


def _font_data_url(path: Path) -> str:
    """The web font as a data URL, so the built page needs no font server."""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:font/woff2;base64,{encoded}"


def build() -> Path:
    export(MODEL_JSON)
    payload = json.loads(MODEL_JSON.read_text())
    build_info = f"HyperREACT-OXP, {MODEL_LABEL}, built {date.today():%Y-%m-%d}"

    html = TEMPLATE.read_text()
    html = html.replace("__MODEL_JSON__", json.dumps(payload, separators=(",", ":")))
    html = html.replace("__FONT_DM_SANS__", _font_data_url(FONT))
    # Build details stay in a comment: the page itself shows only clinical text.
    html = html.replace("<head>", f"<head>\n<!-- {build_info} -->", 1)
    OUTPUT.write_text(html)
    return OUTPUT


if __name__ == "__main__":
    written = build()
    print(f"wrote {written} ({written.stat().st_size / 1024:.0f} KB)")
