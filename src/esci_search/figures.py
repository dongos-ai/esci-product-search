"""Standalone, source-linked research figures; no model fitting or held-out reads."""

from __future__ import annotations

import itertools
import json
import math
import re
from pathlib import Path

from esci_search import reporting


def operating_cells(report: dict) -> list[dict]:
    """Validate the agreed observation schema; a failed cell never becomes a zero score."""
    if not report:
        return []
    if (
        report.get("format") != "esci-operating-point-selection-v1"
        or report.get("split") != "dev"
        or report.get("status") not in ("partial", "complete")
        or not isinstance(report.get("cells"), list)
    ):
        raise ValueError("unsupported operating-point report")
    cells, ids, combinations = report["cells"], set(), set()
    observed = ("p95_ms", "protocol_a_ndcg", "clustered_dcg_lower", "clustered_dcg_upper")
    for cell in cells:
        required = {
            "cell_id",
            "k",
            "length",
            "precision",
            "upstream",
            "status",
            "failure_reason",
            "bundle_id",
            "goals",
            "timing_scope",
            "acceptance_rate",
            "source_hashes",
            *observed,
        }
        if not isinstance(cell, dict) or not required <= cell.keys():
            raise ValueError("operating-point cell lacks required fields")
        combination = (cell["k"], cell["length"], cell["precision"], cell["upstream"])
        if (
            not isinstance(cell["cell_id"], str)
            or not cell["cell_id"]
            or cell["cell_id"] in ids
            or combination in combinations
            or cell["k"] not in (10, 20, 50)
            or cell["length"] not in (32, 64, 128)
            or cell["precision"] not in ("fp32", "int8")
            or cell["upstream"] not in ("ltr", "no_ltr")
            or cell["status"] not in ("pending", "measured", "refused", "failed")
            or cell["timing_scope"] != "in_process"
            or cell["acceptance_rate"] is not None
        ):
            raise ValueError("invalid or duplicate operating-point cell")
        ids.add(cell["cell_id"])
        combinations.add(combination)
        goals, hashes = cell["goals"], cell["source_hashes"]
        if (
            not isinstance(goals, dict)
            or set(goals) != {"quantization", "quality", "timing"}
            or any(value is not None and type(value) is not bool for value in goals.values())
            or (cell["precision"] == "fp32" and goals["quantization"] is not None)
            or not isinstance(hashes, dict)
            or any(
                not isinstance(k, str)
                or not k
                or not isinstance(v, str)
                or re.fullmatch("[0-9a-f]{64}", v) is None
                for k, v in hashes.items()
            )
        ):
            raise ValueError("invalid operating-point goals/source hashes")
        if cell["status"] == "measured":
            if (
                cell["failure_reason"] is not None
                or not isinstance(cell["bundle_id"], str)
                or re.fullmatch("[0-9a-f]{24}", cell["bundle_id"]) is None
                or not hashes
                or any(
                    type(cell[key]) not in (int, float)
                    or not math.isfinite(cell[key])
                    or cell[key] < 0
                    for key in observed
                )
                or cell["p95_ms"] <= 0
                or cell["protocol_a_ndcg"] > 1
                or cell["clustered_dcg_lower"] > cell["clustered_dcg_upper"]
            ):
                raise ValueError(
                    "measured cell requires real finite timing/quality/bundle evidence"
                )
        elif any(cell[key] is not None for key in (*observed, "bundle_id")):
            raise ValueError("unmeasured cell cannot carry invented timing/quality")
        if cell["status"] in ("refused", "failed"):
            if (
                not isinstance(cell["failure_reason"], str)
                or not cell["failure_reason"]
                or not hashes
            ):
                raise ValueError("failed/refused cell requires reason and source evidence")
        elif cell["failure_reason"] is not None:
            raise ValueError("pending/measured cell cannot carry a failure reason")
    universe = set(
        itertools.product((10, 20, 50), (32, 64, 128), ("fp32", "int8"), ("ltr", "no_ltr"))
    )
    if report["status"] == "complete" and (
        combinations != universe or any(c["status"] == "pending" for c in cells)
    ):
        raise ValueError("complete operating-point grid requires all36 resolved combinations")
    selected = report.get("selected_cell_id")
    if selected is not None and not any(
        c["cell_id"] == selected and c["status"] == "measured" for c in cells
    ):
        raise ValueError("selected operating point must be an actually measured cell")
    return cells


def pareto_frontier(cells, endpoint):
    """Observed nondominance for one endpoint; does not select or revise any operating point."""
    measured = [r for r in cells if r["status"] == "measured"]
    return sorted(
        [
            r
            for r in measured
            if not any(
                other["p95_ms"] <= r["p95_ms"]
                and other[endpoint] >= r[endpoint]
                and (other["p95_ms"] < r["p95_ms"] or other[endpoint] > r[endpoint])
                for other in measured
            )
        ],
        key=lambda r: (r["p95_ms"], r[endpoint], r["cell_id"]),
    )


def make_final_figures(families, *, operating_points=None, output: Path) -> list[Path]:
    """Export aggregate-only family CIs and measured dev quality/latency; no evaluation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = []

    def save(fig, name):
        for ext in ("png", "svg"):
            target = output / f"{name}.{ext}"
            fig.savefig(target, bbox_inches="tight", dpi=180)
            paths.append(target)
        plt.close(fig)

    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
        }
    ):
        for family in families:
            metrics = sorted({r["metric"] for r in family.get("comparisons", [])})
            for metric in metrics:
                rows = [r for r in family["comparisons"] if r["metric"] == metric]
                fig, ax = plt.subplots(figsize=(8, max(3.4, 0.5 * len(rows) + 1)))
                for y, row in enumerate(rows):
                    ax.hlines(
                        y, row["simultaneous_ci_low"], row["simultaneous_ci_high"], color="#215b8c"
                    )
                    ax.plot(row["diff"], y, "o", color="#215b8c")
                ax.axvline(0, color="#496477", lw=0.8)
                ax.set(
                    yticks=range(len(rows)),
                    yticklabels=[r["id"] for r in rows],
                    xlabel=f"System minus reference · {metric}",
                    title=family["family"],
                )
                levels = ", ".join(
                    f"{v:.3%}" for v in sorted({r["simultaneous_ci_level"] for r in rows})
                )
                fig.text(
                    0.01,
                    0.015,
                    f"Paired query_norm cluster bootstrap; simultaneous CI {levels}.\n"
                    "Conditional on frozen checkpoints; Holm decisions are reported separately.\n"
                    f"Catalog unit: {family.get('catalog_primary_unit', 'not recorded')}; source family digest {family.get('family_digest', 'not recorded')}.",
                    fontsize=8,
                    va="bottom",
                )
                fig.tight_layout(rect=(0, 0.24, 1, 1))
                name = re.sub(r"[^A-Za-z0-9_-]", "-", metric)
                save(fig, f"{family['family']}-{name}")
        cells = operating_cells(operating_points or {})
        measured = [c for c in cells if c["status"] == "measured"]
        if measured:
            fig, axes = plt.subplots(1, 3, figsize=(13, 4))
            endpoints = ("protocol_a_ndcg", "clustered_dcg_lower", "clustered_dcg_upper")
            labels = ("Protocol A full nDCG", "Clustered DCG@10 lower", "Clustered DCG@10 upper")
            selected = operating_points.get("selected_cell_id")
            for ax, endpoint, label in zip(axes, endpoints, labels):
                frontier = pareto_frontier(measured, endpoint)
                ax.plot(
                    [r["p95_ms"] for r in frontier],
                    [r[endpoint] for r in frontier],
                    linestyle=":",
                    linewidth=1,
                    color="#496477",
                    zorder=0,
                )
                for cell in measured:
                    chosen = cell["cell_id"] == selected
                    ax.scatter(
                        cell["p95_ms"],
                        cell[endpoint],
                        marker="*" if chosen else "o",
                        s=140 if chosen else 30,
                        color="#215b8c" if cell["precision"] == "fp32" else "#b95d30",
                    )
                    if chosen:
                        ax.annotate(
                            "selected experimental reference",
                            (cell["p95_ms"], cell[endpoint]),
                            xytext=(0, 10),
                            textcoords="offset points",
                            ha="center",
                            fontsize=8,
                        )
                ax.set(xlabel="In-process p95 (ms)", ylabel=label)
                ax.grid(alpha=0.2)
            fig.suptitle("Development quality and latency · measured cells only")
            fig.text(
                0.01,
                -0.06,
                "Blue: FP32; orange: int8. Bounds reflect unknown relevance, not a confidence interval.\n"
                "Dotted lines join observed nondominated cells only. Selection does not imply passed gates or catalog truth; HTTP acceptance is separate.",
                fontsize=8,
            )
            fig.tight_layout()
            save(fig, "operating-points-dev")
    return paths


def make_figures(
    evaluation: Path, *, output: Path, loadtest: Path | None = None, launch: Path | None = None
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    data = json.loads(Path(evaluation).read_text(encoding="utf-8"))
    if data.get("split") != "dev":
        raise ValueError("this exploratory figure command accepts dev aggregates only")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 180,
            "figure.facecolor": "white",
        }
    )
    paths = []

    def save(fig, name):
        for ext in ("png", "svg"):
            target = output / f"{name}.{ext}"
            fig.savefig(target, bbox_inches="tight")
            paths.append(target)
        plt.close(fig)

    systems = data["systems"]
    groups = data.get("seed_groups", {})
    members = reporting.seed_groups(systems)
    grouped = {name for seeds in members.values() for name in seeds.values()}
    selected = {name for name in systems if name not in grouped}
    for seeds in members.values():
        values = {seed: systems[name]["aggregates"]["ndcg"] for seed, name in seeds.items()}
        selected.add(seeds[reporting.median_seed(values)])
    rows = [
        (name, item["aggregates"]["ndcg"], item.get("ndcg_ci"))
        for name, item in systems.items()
        if name in selected
    ]
    rows.sort(key=lambda row: row[1])
    fig, ax = plt.subplots(figsize=(9, max(4, len(rows) * 0.33)))
    for y, (name, value, ci) in enumerate(rows):
        ax.plot(value, y, "o", color="#215b8c")
        if ci:
            ax.hlines(y, ci["ci_low"], ci["ci_high"], color="#215b8c", lw=1.5)
    ax.set(
        yticks=range(len(rows)),
        yticklabels=[r[0] for r in rows],
        xlabel="Full-list nDCG · corrected linear gains",
        title=f"Protocol A · {data['n_queries']:,} development queries",
    )
    ax.grid(axis="x", alpha=0.2)
    fig.text(
        0.01,
        -0.025,
        "Exploratory dev intervals; selection affected. Median-dev checkpoint per seed group.",
        fontsize=9,
    )
    save(fig, "candidate-ladder-dev")

    if groups:
        fig, ax = plt.subplots(figsize=(9, max(3, len(groups) * 0.6)))
        for y, (name, item) in enumerate(sorted(groups.items())):
            values = item["values"]
            ax.hlines(y, min(values.values()), max(values.values()), color="#a3b7c6")
            for seed, value in values.items():
                ax.scatter(value, y, s=32, color="#215b8c")
                ax.annotate(
                    str(seed),
                    (value, y),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
        ax.set(
            yticks=range(len(groups)),
            yticklabels=sorted(groups),
            xlabel="Development full-list nDCG",
            title="Training-seed variation · each dot is a complete fit",
        )
        ax.grid(axis="x", alpha=0.2)
        save(fig, "training-seeds-dev")

    retrieval = data.get("retrieval", {})
    if retrieval:
        fig, axes = plt.subplots(1, 2, figsize=(11, max(3, len(retrieval) * 0.55)))
        for y, (name, item) in enumerate(sorted(retrieval.items())):
            agg = item["aggregates"]
            axes[0].hlines(y, agg["dcg@10_lower"], agg["dcg@10_upper"], color="#215b8c", lw=3)
            axes[0].scatter(
                [agg["dcg@10_lower"], agg["dcg@10_upper"]], [y, y], s=22, color="#215b8c"
            )
            depth = min(500, item.get("maximum_returned_depth", 500))
            key = f"pool_recall_e@{depth}"
            axes[1].scatter(agg[key], y, color="#b95d30", s=35)
            axes[1].annotate(
                f"@{depth}",
                (agg[key], y),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )
        for ax in axes:
            ax.set(yticks=range(len(retrieval)), yticklabels=sorted(retrieval))
            ax.grid(axis="x", alpha=0.2)
        axes[0].set(xlabel="DCG@10 identification bounds", title="Unknown gains range from 0 to 1")
        axes[1].set(
            xlabel="Judged-Exact pool recall",
            xlim=(0, 1),
            title="Recall in the existing judgment pool",
        )
        fig.suptitle("Protocol B · full catalog · development queries", y=1.04)
        fig.tight_layout()
        save(fig, "catalog-bounds-dev")

    if loadtest:
        report = json.loads(Path(loadtest).read_text(encoding="utf-8"))
        scenarios = [
            (name, item) for name, item in report["scenarios"].items() if name.startswith("poisson")
        ]
        if scenarios:
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
            names = [name.replace("poisson-", "") for name, _ in scenarios]
            x = np.arange(len(names))
            accepted = [item["successes"] / item["offered"] for _, item in scenarios]
            axes[0].bar(x, accepted, color="#215b8c")
            for i, v in enumerate(accepted):
                axes[0].text(i, v + 0.02, f"{v:.1%}", ha="center")
            axes[0].set(
                ylim=(0, 1.14),
                ylabel="Accepted / offered requests",
                title="Availability under offered load",
            )
            for key, label, color, offset in (
                ("p95_ms", "p95", "#215b8c", -0.08),
                ("p99_ms", "p99", "#b95d30", 0.08),
            ):
                values = [item["http_success"][key] for _, item in scenarios]
                axes[1].plot(x + offset, values, "o-", label=label, color=color)
            axes[1].set(ylabel="Successful-response latency (ms)", title="Conditional on HTTP 200")
            axes[1].legend(frameon=False)
            for ax in axes:
                ax.set(xticks=x, xticklabels=names, xlabel="Poisson offered QPS")
            fig.suptitle("Local CPU baseline · two SMT threads of one Zen 5 core", y=1.03)
            fig.tight_layout()
            save(fig, "http-load-local-baseline")

    if launch:
        aa = json.loads(Path(launch).read_text(encoding="utf-8"))
        if aa.get("synthetic") is not True:
            raise ValueError("A/A figure requires explicit synthetic provenance")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for x, key, color in ((0, "naive", "#b95d30"), (1, "user_delta", "#215b8c")):
            item = aa[key]
            value = item["false_positive_rate"]
            lo, hi = item["binomial_95_ci"]
            ax.errorbar(
                x, value, yerr=[[value - lo], [hi - value]], fmt="o", color=color, capsize=5
            )
        ax.axhline(0.05, color="black", ls="--", lw=1, label="Nominal 5%")
        ax.set(
            xticks=[0, 1],
            xticklabels=["Independent-session SE", "User-clustered delta method"],
            ylabel="False-positive rate",
            ylim=(0, 0.3),
            xlim=(-0.5, 1.5),
            title=f"Synthetic A/A · {aa['replicates']:,} randomized experiments",
        )
        ax.legend(frameon=False)
        fig.text(
            0.01,
            -0.035,
            "Simulation under stated assumptions; no shopper outcomes were observed.",
            fontsize=9,
        )
        save(fig, "synthetic-aa-clustering")

    manifest = {
        "scope": "exploratory dev and explicitly synthetic/local measurement figures",
        "evaluation": str(evaluation),
        "loadtest": str(loadtest) if loadtest else None,
        "launch": str(launch) if launch else None,
        "files": [str(p) for p in paths],
    }
    from esci_search.serving import sha256

    manifest["input_sha256"] = {
        str(p): sha256(Path(p)) for p in (evaluation, loadtest, launch) if p
    }
    manifest["output_sha256"] = {str(p): sha256(p) for p in paths}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return paths
