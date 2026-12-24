"""Render the fixed artificial example into a self-contained offline HTML page."""
import json
from pathlib import Path


def html(report):
    template = Path(__file__).with_name("well_view.html").read_text("utf8")
    if template.count("@REPORT@") != 1 or report["schema"] != "whole-well-v1":
        raise ValueError("Unexpected whole-well report format")
    data = json.dumps(report, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    # HTML and script literals use ASCII escapes for cross-platform redirection.
    return template.replace("@REPORT@", data.replace("<", r"\u003c"))
