"""Operating-point presentation validates observations without manufacturing measurements."""

import copy
import itertools

import pytest

from esci_search import figures


def grid():
    return {
        "format": "esci-operating-point-selection-v1",
        "split": "dev",
        "status": "partial",
        "selected_cell_id": None,
        "cells": [
            {
                "cell_id": f"{k}-{length}-{precision}-{upstream}",
                "k": k,
                "length": length,
                "precision": precision,
                "upstream": upstream,
                "status": "pending",
                "failure_reason": None,
                "bundle_id": None,
                "p95_ms": None,
                "protocol_a_ndcg": None,
                "clustered_dcg_lower": None,
                "clustered_dcg_upper": None,
                "goals": {"quantization": None, "quality": None, "timing": None},
                "timing_scope": "in_process",
                "acceptance_rate": None,
                "source_hashes": {},
            }
            for k, length, precision, upstream in itertools.product(
                (10, 20, 50), (32, 64, 128), ("fp32", "int8"), ("ltr", "no_ltr")
            )
        ],
    }


def measured_grid():
    data = grid()
    for cell in data["cells"]:
        cell.update(
            status="refused",
            failure_reason="Recorded export parity failure",
            source_hashes={"failure.log": "a" * 64},
        )
    cell = data["cells"][0]
    cell.update(
        status="measured",
        failure_reason=None,
        bundle_id="a" * 24,
        p95_ms=210.0,
        protocol_a_ndcg=0.71,
        clustered_dcg_lower=1.2,
        clustered_dcg_upper=3.4,
        goals={"quantization": None, "quality": False, "timing": True},
        source_hashes={"measured.json": "b" * 64},
    )
    data.update(status="complete", selected_cell_id=cell["cell_id"])
    return data


def test_resolved_failed_grid_preserves_selected_experimental_reference():
    report = measured_grid()
    observed = figures.operating_cells(report)
    assert len(observed) == 36 and observed[0]["goals"]["quality"] is False
    assert sum(row["status"] == "measured" for row in observed) == 1
    assert report["cells"][1]["p95_ms"] is None


@pytest.mark.parametrize(
    "change",
    [
        "duplicate",
        "missing",
        "nonfinite",
        "inverted",
        "selected",
        "unresolved",
        "hash",
        "fp32quant",
        "hidden_metric",
    ],
)
def test_malformed_or_fabricated_grid_is_refused(change):
    report = measured_grid()
    if change == "duplicate":
        report["cells"][1] = copy.deepcopy(report["cells"][0])
    elif change == "missing":
        report["cells"].pop()
    elif change == "nonfinite":
        report["cells"][0]["p95_ms"] = float("nan")
    elif change == "inverted":
        report["cells"][0]["clustered_dcg_upper"] = 0.5
    elif change == "selected":
        report["selected_cell_id"] = report["cells"][1]["cell_id"]
    elif change == "unresolved":
        report["cells"][1].update(status="pending", failure_reason=None)
    elif change == "hash":
        report["cells"][0]["source_hashes"] = {"x": "wrong"}
    elif change == "fp32quant":
        report["cells"][0]["goals"]["quantization"] = True
    else:
        report["cells"][1]["protocol_a_ndcg"] = 0.9
    with pytest.raises(ValueError):
        figures.operating_cells(report)


def test_standalone_pareto_exports_only_measured_values(tmp_path):
    paths = figures.make_final_figures([], operating_points=measured_grid(), output=tmp_path)
    assert {p.suffix for p in paths} == {".png", ".svg"}
    assert all(p.stat().st_size > 500 for p in paths)
    svg = next(p for p in paths if p.suffix == ".svg").read_text(encoding="utf-8")
    assert "In-process p95" in svg and "not a confidence interval" in svg
    assert "experimental reference" in svg


def test_family_plot_caption_clears_axis_label(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    save = Figure.savefig

    def check_spacing(figure, *args, **kwargs):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        caption = figure.texts[0].get_window_extent(renderer)
        label = figure.axes[0].xaxis.label.get_window_extent(renderer)
        assert caption.y1 < label.y0
        return save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", check_spacing)
    family = {
        "family": "family1",
        "comparisons": [{
            "id": "F1.2", "metric": "ndcg", "diff": 0.03,
            "simultaneous_ci_low": 0.02, "simultaneous_ci_high": 0.04,
            "simultaneous_ci_level": 0.99375,
        }],
    }
    figures.make_final_figures([family], output=tmp_path)


def test_observed_frontier_excludes_dominated_points_without_changing_selection():
    cells = [
        {"cell_id": "fast", "status": "measured", "p95_ms": 100, "protocol_a_ndcg": 0.7},
        {"cell_id": "quality", "status": "measured", "p95_ms": 200, "protocol_a_ndcg": 0.8},
        {"cell_id": "dominated", "status": "measured", "p95_ms": 210, "protocol_a_ndcg": 0.71},
        {"cell_id": "failed", "status": "failed", "p95_ms": None, "protocol_a_ndcg": None},
    ]
    assert [r["cell_id"] for r in figures.pareto_frontier(cells, "protocol_a_ndcg")] == [
        "fast",
        "quality",
    ]
