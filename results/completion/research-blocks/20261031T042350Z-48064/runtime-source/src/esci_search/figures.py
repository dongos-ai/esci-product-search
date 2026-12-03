"""Standalone, source-linked research figures; no model fitting or held-out reads."""

from __future__ import annotations

import json
from pathlib import Path

from esci_search import reporting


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
