"""Checks for the public report distribution, separate from the original research receipts."""

import hashlib
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"


class ChartRegions(HTMLParser):
    def __init__(self):
        super().__init__()
        self.regions = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "div" and "plot-scroll" in attributes.get("class", "").split():
            self.regions.append(attributes)


def test_static_charts_have_unique_accessible_names_and_keyboard_focus():
    parser = ChartRegions()
    parser.feed((REPORT / "index.html").read_text(encoding="utf-8"))
    assert len(parser.regions) == 6
    names = set()
    for region in parser.regions:
        assert region["tabindex"] == "0" and region["role"] == "region"
        label = region["aria-label"].strip()
        assert label and label not in names
        names.add(label)


def test_downloaded_report_can_open_offline_and_rebuild_separately():
    page = (REPORT / "index.html").read_text(encoding="utf-8")
    assert 'as="font"' not in page  # File URLs reject cross-origin font preloads.
    assert 'href="assets/report.css"' in page
    assert "--out report-local" in page


def test_public_snapshot_matches_distributed_checksums():
    manifest = REPORT / "SHA256SUMS"
    indexed = {}
    for row in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = row.split("  ", 1)
        assert name not in indexed
        indexed[name] = digest
    assert "scripts/build_results_page.py" in indexed
    assert "report/index.html" in indexed and "report/assets/evidence-index.json" in indexed
    for name, digest in indexed.items():
        path = (ROOT / name).resolve()
        assert path.is_relative_to(ROOT)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
