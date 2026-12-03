"""Build a self-contained, read-only research report from aggregate JSON only.

No models, query rows, relevance labels or request logs are loaded. Agent-written.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import statistics
from datetime import UTC, datetime
from pathlib import Path

CSS = """
@font-face{font-family:Report;src:url('DejaVuSans.woff') format('woff');font-weight:400;font-display:swap}
@font-face{font-family:Report;src:url('DejaVuSans-Bold.woff') format('woff');font-weight:700;font-display:swap}
:root{--paper:#f7fafc;--ink:#173041;--blue:#215b8c;--clay:#b95d30;--muted:#496477;--line:#cedce6;--wash:#e7f0f6}
*{box-sizing:border-box}html{scroll-padding-top:2rem;color-scheme:light}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.7 Report,sans-serif}
::selection{background:#c9dfee;color:var(--ink)}a{color:var(--blue);text-underline-offset:.22em;text-decoration-thickness:1px}
a:hover{text-decoration-thickness:2px}a:focus-visible,summary:focus-visible,[tabindex]:focus-visible{outline:2px solid var(--blue);outline-offset:4px}
button,input{font:inherit}p{max-width:72ch;margin:.75rem 0 1.2rem}strong{font-weight:700}
.skip{position:absolute;top:-5rem;left:1rem;background:var(--ink);color:var(--paper);padding:.6rem 1rem;z-index:4}.skip:focus{top:1rem}
.frame{max-width:1370px;margin:auto;padding:0 52px}.masthead{display:flex;align-items:center;justify-content:space-between;gap:24px;padding:30px 0;border-bottom:1px solid var(--line)}
.wordmark{font-size:19px;font-weight:700;text-decoration:none;color:var(--ink)}.masthead small{display:block;font-size:12px;font-weight:400;color:var(--muted);margin-top:2px}.masthead>a:last-child{font-size:14px}
.layout{display:grid;grid-template-columns:178px minmax(0,1fr);gap:64px;align-items:start}.contents{position:sticky;top:30px;padding:48px 0;color:var(--muted);font-size:13px}
.contents nav{display:grid;gap:14px}.contents a{text-decoration:none}.contents a:hover{text-decoration:underline}.contents .reading-note{border-top:1px solid var(--line);margin-top:32px;padding-top:20px;line-height:1.6}
main{min-width:0;padding-bottom:70px}.opening{padding:48px 0 34px}h1{font-size:clamp(2.15rem,4.3vw,3.4rem);line-height:1.13;letter-spacing:-.035em;max-width:23ch;margin:0 0 20px;font-weight:700;text-wrap:balance}
.standfirst{font-size:20px;line-height:1.65;max-width:58ch}.status-line{margin:28px 0 0;padding:16px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line);font-size:14px;line-height:1.7}
.status-line strong{display:block;margin-bottom:3px}.status-line .fit-counts{display:block;margin-top:8px;color:var(--muted)}
.chapter{padding:35px 0 24px;border-top:1px solid var(--line)}.chapter:first-of-type{border-top:0}.section-heading{display:flex;align-items:baseline;gap:18px;justify-content:space-between;margin-bottom:16px}
h2{font-size:27px;line-height:1.3;letter-spacing:-.025em;margin:0;text-wrap:balance}h3{font-size:19px;line-height:1.4;margin:30px 0 12px;letter-spacing:-.015em}
.protocol{font-size:12px;color:var(--blue);white-space:nowrap;padding:3px 8px;background:var(--wash);border-radius:4px}.note,.source-note{font-size:13px;line-height:1.7;color:var(--muted)}
.source-note{margin-top:12px}.table-wrap{overflow-x:auto;scrollbar-width:thin;scrollbar-color:var(--blue) var(--wash);margin:22px 0 14px}
table{width:100%;border-collapse:collapse;font-size:13px;line-height:1.6;font-variant-numeric:tabular-nums;min-width:650px}caption{text-align:left;font-size:12px;color:var(--muted);padding:0 0 12px;max-width:78ch}
th{text-align:right;font-weight:700;padding:11px 10px;border-bottom:2px solid var(--ink);vertical-align:bottom}th:first-child{text-align:left;padding-left:0;min-width:210px}
td{text-align:right;padding:13px 10px;border-bottom:1px solid var(--line);vertical-align:top}td:first-child{text-align:left;padding-left:0}tbody th{font-weight:400;text-align:left;padding:13px 10px 13px 0;border-bottom:1px solid var(--line)}
.row-detail{display:block;color:var(--muted);font-size:11px;font-weight:400;margin-top:3px}.num{white-space:nowrap;font-variant-numeric:tabular-nums}.baseline-row{background:var(--wash)}.baseline-row th{padding-left:10px}
.finding{font-size:16px;padding:19px 0;margin:20px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}.finding strong{display:block;margin-bottom:7px}
.bound-figure{margin:24px 0 16px}.bound-figure img{display:block;min-width:620px;width:100%;height:auto}.bound-figure figcaption{font-size:12px;color:var(--muted);line-height:1.7;margin-top:12px;max-width:75ch}
.bound-figure .plot-scroll{overflow-x:auto;scrollbar-width:thin;scrollbar-color:var(--blue) var(--wash)}.bound-figure text{font-family:Report,sans-serif;fill:var(--ink)}
.legend{display:flex;gap:20px;flex-wrap:wrap;font-size:12px;margin:16px 0;color:var(--muted)}.legend span{display:flex;gap:7px;align-items:center}.key-known{display:inline-block;width:13px;height:13px;background:var(--blue);border-radius:50%}.key-unknown{display:inline-block;width:24px;height:3px;background:var(--clay)}
.scope{font-size:13px;background:var(--wash);padding:17px 20px;border-radius:5px;margin:22px 0;max-width:78ch}.scope p{margin:0}.scope code{font-size:11px}
.capacity-table{min-width:730px}.capacity-table th:first-child{min-width:95px}.capacity-table tbody th{font-weight:700}.capacity-table td small{display:block;color:var(--muted);font-size:11px;white-space:nowrap}
.stage-table{min-width:570px}.stage-table th:first-child{min-width:240px}.stage-table td:last-child{font-size:12px}.stage-table td:nth-child(2){white-space:nowrap}
.status-pending{color:var(--muted)}.status-recorded{color:var(--blue);font-weight:700}.missing{padding:16px 0;color:var(--muted);font-size:14px}
details{border-top:1px solid var(--line);padding:15px 0}summary{cursor:pointer;color:var(--blue);font-size:14px}details p{font-size:14px;margin:12px 0 8px}details[open]{padding-bottom:20px}
code,pre{font-family:ui-monospace,Consolas,monospace}code{font-size:.86em;overflow-wrap:anywhere}pre{background:var(--ink);color:var(--paper);padding:22px 24px;overflow:auto;font-size:12px;line-height:1.9;border-radius:5px;scrollbar-color:#8cabbf var(--ink)}
.source-list{list-style:none;padding:0;margin:20px 0}.source-list li{display:grid;grid-template-columns:minmax(0,1fr) 110px;gap:20px;padding:10px 0;border-bottom:1px solid var(--line);font-size:13px}.source-list code{color:var(--muted);font-size:11px;text-align:right}
.methods-list{padding-left:20px;max-width:74ch;font-size:14px}.methods-list li{padding:4px 0}.credit{font-size:13px;line-height:1.8;color:var(--muted)}footer{border-top:1px solid var(--line);padding:28px 0 40px;font-size:12px;display:flex;justify-content:space-between;gap:24px;flex-wrap:wrap;color:var(--muted)}
@media(max-width:1100px){.frame{padding:0 30px}.layout{grid-template-columns:150px minmax(0,1fr);gap:35px}.contents{font-size:12px}h1{font-size:2.8rem}}
@media(max-width:800px){.layout{display:block}.contents{position:static;padding:20px 0 5px}.contents nav{display:flex;flex-wrap:wrap;gap:9px 20px}.contents .reading-note{display:none}.opening{padding-top:30px}h1{font-size:2.5rem}.standfirst{font-size:18px}.chapter{padding-top:30px}.frame{padding:0 24px}}
@media(max-width:480px){.frame{padding:0 18px}.masthead{padding:22px 0}.wordmark{font-size:16px}.masthead>a:last-child{font-size:12px}h1{font-size:2.15rem}.standfirst{font-size:17px}h2{font-size:23px}.section-heading{gap:10px;align-items:start}.protocol{font-size:10px;margin-top:5px}.status-line{font-size:13px}.source-list li{display:block}.source-list code{display:block;text-align:left;margin-top:4px}pre{padding:18px;font-size:11px}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
@media print{body{background:white;font-size:10pt}.contents,.skip{display:none}.layout{display:block}.frame{padding:0;max-width:none}.masthead{padding-top:0}table{min-width:0}.table-wrap{overflow:visible}a{color:inherit}.chapter{break-inside:avoid}pre{white-space:pre-wrap;background:#edf2f5;color:#173041}}
"""


def esc(value):
    return html.escape(str(value), quote=True)


def number(value, places=4, percent=False):
    if value is None:
        return "Not recorded"
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("metrics must be finite numbers")
    return f"{value * 100:.{places}f}%" if percent else f"{value:,.{places}f}"


class Sources:
    def __init__(self, root, output):
        self.root, self.output, self.rows, self.values = root, output, [], {}

    def read(self, relative, *, external=None):
        key = relative if external is None else f"ESCI_DATA/{relative}"
        path = self.root / relative if external is None else external / relative
        if not path.is_file():
            self.values[key] = {}
            return {}
        data = path.read_bytes()

        def bad_constant(value):
            raise ValueError(f"non-finite JSON value {value} in {key}")

        value = json.loads(data, parse_constant=bad_constant)
        if not isinstance(value, dict):
            raise TypeError(f"aggregate must be a JSON object: {key}")
        digest = hashlib.sha256(data).hexdigest()
        snapshot = f"assets/evidence/{digest[:12]}-{path.name}"
        self.rows.append(
            {"source": key, "sha256": digest, "snapshot": snapshot, "bytes": len(data)}
        )
        self.values[key] = value
        destination = self.output / snapshot
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        return value

    def link(self, key, label="Aggregate source"):
        row = next((r for r in self.rows if r["source"] == key), None)
        return (
            f'<a href="{esc(row["snapshot"])}">{esc(label)}</a>'
            if row
            else "Source not yet recorded"
        )


def fonts(output):
    import matplotlib
    from fontTools.ttLib import TTFont

    folder = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    license_parts, records = [], []
    for name in ("DejaVuSans", "DejaVuSans-Bold"):
        source = folder / f"{name}.ttf"
        face = TTFont(source, recalcTimestamp=False)
        copyright_text = sorted({n.toUnicode() for n in face["name"].names if n.nameID == 0})
        license_text = sorted({n.toUnicode() for n in face["name"].names if n.nameID == 13})
        if not copyright_text or not license_text:
            raise ValueError("font lacks embedded copyright or nameID13 license")
        license_parts.append(
            f"{name}\n{'=' * len(name)}\n\n" + "\n\n".join(copyright_text + license_text)
        )
        destination = output / "assets" / f"{name}.woff"
        face.flavor = "woff"
        face.save(destination)
        records.append(
            {
                "font": name,
                "source": f"matplotlib/fonts/ttf/{name}.ttf",
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "woff_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            }
        )
        face.close()
    (output / "assets/FONT-LICENSE.txt").write_text(
        "\n\n".join(license_parts) + "\n", encoding="utf-8"
    )
    return records


def mean_metrics(rows):
    keys = {
        k
        for row in rows
        for k, v in row.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    return {
        k: statistics.mean(row[k] for row in rows if isinstance(row.get(k), (int, float)))
        for k in keys
    }


def a_rows(evaluation, extras, augmented, teacher=None):
    systems = {
        name: value.get("aggregates", {}) for name, value in evaluation.get("systems", {}).items()
    }
    for name, metrics in extras.get("systems", {}).items():
        systems.setdefault(name, metrics)
    if teacher and teacher.get("teacher"):
        systems[teacher.get("system", "L6-teacher")] = teacher["teacher"]
    specifications = [
        ("Untuned BM25F", ["L1-bm25-untuned"], "Candidate baseline"),
        ("Tuned BM25F", ["L1-bm25-tuned"], "Development-selected lexical reference"),
        ("Zero-shot BGE-small", ["L2-bge-small-zs"], "Public encoder; raw-title cosine"),
        ("Zero-shot MiniLM-L6", ["L3-msmarco-minilm-l6"], "Title, brand and color; max128"),
        ("Zero-shot MiniLM-L12", ["L3-msmarco-minilm-l12"], "Title, brand and color; max128"),
        (
            "Zero-shot BGE reranker",
            ["L3-bge-reranker-v2-m3"],
            "Pretraining exposure to ESCI is unresolved",
        ),
        (
            "README fine-tuning recipe",
            [f"L4-readme-s{s}" for s in (1, 2, 3)],
            "Mean of matched seeds",
        ),
        (
            "Lexical LambdaMART",
            [f"L5-lambdamart-s{s}" for s in (1, 2, 3)],
            "Judged training candidates",
        ),
        (
            "LambdaMART + zero-shot cosines",
            [f"L5-lambdamart-cosine-s{s}" for s in (1, 2, 3)],
            "Candidate-only features; not the serving encoder",
        ),
        (
            "LambdaMART without negation",
            [f"L5-lambdamart-noneg-s{s}" for s in (1, 2, 3)],
            "Matched feature ablation",
        ),
    ]
    result = []
    for name, metrics in systems.items():
        if name.startswith("L0-") and metrics.get("ndcg") is not None:
            result.append(
                {
                    "title": "Expected-random reference",
                    "detail": name,
                    "metrics": metrics,
                    "seeds": 1,
                    "range": [metrics["ndcg"], metrics["ndcg"]],
                }
            )
    for title, names, detail in specifications:
        values = [systems[n] for n in names if n in systems and systems[n].get("ndcg") is not None]
        if values:
            result.append(
                {
                    "title": title,
                    "detail": detail,
                    "metrics": mean_metrics(values),
                    "seeds": len(values),
                    "range": [min(v["ndcg"] for v in values), max(v["ndcg"] for v in values)],
                }
            )
    aug = [r["metrics"] for r in augmented.get("rows", []) if r.get("metrics")]
    if aug:
        result.append(
            {
                "title": "Fused-pool LambdaMART",
                "detail": "Judged union retrieved top-200; assumed-negative training",
                "metrics": mean_metrics(aug),
                "seeds": len(aug),
                "range": [min(v["ndcg"] for v in aug), max(v["ndcg"] for v in aug)],
            }
        )
    # Future student runs enter through the same aggregate writer, never through checkpoints.
    for name, metrics in systems.items():
        if name.startswith(("L6-", "L7-")) and metrics.get("ndcg") is not None:
            result.append(
                {
                    "title": "Four-class teacher" if name == "L6-teacher" else name,
                    "detail": "Full teacher; recorded dev gate"
                    if name == "L6-teacher"
                    else "Recorded model run; configuration retained in source",
                    "metrics": metrics,
                    "seeds": 1,
                    "range": [metrics["ndcg"], metrics["ndcg"]],
                }
            )
    return result


def b_rows(evaluation, hybrid, augmented):
    result = []
    if hybrid.get("done"):
        for key, title in (
            ("bm25", "BM25 catalog retrieval"),
            ("dense", "Dense catalog retrieval"),
        ):
            metrics = hybrid.get("baselines", {}).get("plain", {}).get(key)
            if metrics:
                result.append({"title": title, "depth": 500, "metrics": metrics})
        if hybrid.get("selected", {}).get("plain"):
            result.append(
                {
                    "title": "Selected hybrid RRF",
                    "depth": hybrid["selected"].get("k"),
                    "metrics": hybrid["selected"]["plain"],
                }
            )
    else:
        for name, value in evaluation.get("retrieval", {}).items():
            metrics = value.get("aggregates", {})
            if metrics:
                result.append(
                    {
                        "title": name,
                        "depth": value.get("maximum_returned_depth"),
                        "metrics": metrics,
                    }
                )
    catalog = augmented.get("catalog_dev", {})
    values = [r["metrics"] for r in catalog.get("rows", []) if r.get("metrics")]
    if values:
        result.append(
            {
                "title": "Fused-pool LambdaMART",
                "depth": catalog.get("output_k"),
                "metrics": mean_metrics(values),
            }
        )
    return result


def bounds_svg(rows, destination):
    """Standalone scientific SVG from the same aggregate rows as the table."""
    if not rows:
        return ""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "svg.fonttype": "path",
            "axes.unicode_minus": False,
        }
    ):
        fig, ax = plt.subplots(figsize=(9.2, 0.58 * len(rows) + 0.85))
        fig.patch.set_facecolor("#f7fafc")
        ax.set_facecolor("#f7fafc")
        maximum = max(r["metrics"].get("dcg@10_upper", 0) for r in rows)
        for i, row in enumerate(rows):
            low = row["metrics"].get("dcg@10_lower")
            high = row["metrics"].get("dcg@10_upper")
            if low is not None and high is not None:
                ax.plot([low, high], [i, i], color="#b95d30", linewidth=2.6, zorder=2)
                ax.scatter([low], [i], color="#215b8c", s=38, zorder=3)
                ax.scatter(
                    [high],
                    [i],
                    facecolor="#f7fafc",
                    edgecolor="#b95d30",
                    s=38,
                    linewidth=1.5,
                    zorder=3,
                )
        ax.set_yticks(range(len(rows)), [r["title"] for r in rows])
        ax.set_ylim(len(rows) - 0.55, -0.55)
        ax.set_xlim(0, max(1, math.ceil(maximum * 1.08 * 2) / 2))
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.tick_params(axis="both", colors="#173041", length=0, pad=10)
        ax.grid(axis="x", color="#cedce6", linewidth=0.7, zorder=1)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("Raw DCG@10", color="#496477", labelpad=12)
        fig.subplots_adjust(left=0.34, right=0.96, top=0.95, bottom=0.24)
        fig.savefig(
            destination,
            format="svg",
            metadata={
                "Title": "Catalog DCG@10 bounds",
                "Description": "Relevance endpoints for unknown grades, not confidence intervals",
                "Date": None,
            },
        )
        plt.close(fig)
    return '<img src="assets/catalog-bounds.svg" alt="Catalog DCG@10 intervals from unjudged gain zero to gain one; exact endpoints appear in the following table.">'


def table_a(rows):
    if not rows:
        return '<p class="missing">No candidate-reranking aggregate is recorded yet. Run the aggregate evaluator, then rebuild this page.</p>'
    body = []
    for row in rows:
        m = row["metrics"]
        spread = (
            f"{number(row['range'][0])}–{number(row['range'][1])}"
            if row["seeds"] > 1
            else "Single run"
        )
        cls = ' class="baseline-row"' if row["title"] == "Tuned BM25F" else ""
        body.append(
            f'<tr{cls}><th scope="row">{esc(row["title"])}<span class="row-detail">{esc(row["detail"])}</span></th><td class="num">{number(m.get("ndcg"))}</td><td class="num">{number(m.get("exact_p@4"))}</td><td class="num">{number(m.get("irrelevant@4"))}</td><td>{spread}<span class="row-detail">{row["seeds"]} run(s)</span></td></tr>'
        )
    return (
        '<div class="table-wrap" role="region" aria-label="Protocol A results" tabindex="0"><table><caption>Corrected linear gains: E=1, S=0.1, C=0.01, I=0. Multi-seed point values are means. Seed ranges describe training variability; they are not confidence intervals.</caption><thead><tr><th scope="col">System</th><th scope="col">Full nDCG</th><th scope="col">Exact-P@4</th><th scope="col">Irrelevant@4<br>lower is better</th><th scope="col">Seed range</th></tr></thead><tbody>'
        + "".join(body)
        + "</tbody></table></div>"
    )


def table_b(rows):
    if not rows:
        return '<p class="missing">No completed catalog aggregate is recorded yet. Candidate-only quality does not supply catalog evidence.</p>'
    body = []
    for r in rows:
        m = r["metrics"]
        body.append(
            f'<tr><th scope="row">{esc(r["title"])}<span class="row-detail">{esc(r["depth"] if r["depth"] is not None else "Unknown")} products returned</span></th><td class="num">{number(m.get("dcg@10_lower"))}</td><td class="num">{number(m.get("dcg@10_upper"))}</td><td class="num">{number(m.get("judged@10"), 1, True)}</td></tr>'
        )
    return (
        '<div class="table-wrap" role="region" aria-label="Protocol B catalog bounds" tabindex="0"><table><caption>Item-level dev DCG@10 endpoints. Multi-seed point values are means. Different return depths are explicit; the top-10 metric is the same. No unbiased catalog nDCG is claimed.</caption><thead><tr><th scope="col">Catalog system</th><th scope="col">Lower DCG</th><th scope="col">Upper DCG</th><th scope="col">Judged@10</th></tr></thead><tbody>'
        + "".join(body)
        + "</tbody></table></div>"
    )


def capacity(report):
    if not report or report.get("status") != "complete":
        return '<p class="missing">No completed HTTP aggregate is recorded. Service capacity and request rejection remain unmeasured here.</p>'
    rows = []
    for name, row in report.get("scenarios", {}).items():
        if not name.startswith("poisson-"):
            continue
        offered, success = row["offered"], row["successes"]
        rejected = row.get("statuses", {}).get("429", 0)
        failures = offered - success - rejected
        if failures < 0:
            raise ValueError("HTTP response counts exceed offered requests")
        p = row.get("http_success", {})
        interval = p.get("p95_ci95_ms")
        ci = (
            f"95% CI {number(interval[0], 1)}–{number(interval[1], 1)} ms"
            if interval
            else "CI not recorded"
        )
        rows.append(
            f'<tr><th scope="row">{number(row.get("target_qps"), 0)} QPS</th><td>{success:,} / {offered:,}<small>{number(success / offered, 1, True)} accepted</small></td><td>{rejected:,} / {offered:,}<small>{number(rejected / offered, 1, True)} rejected</small></td><td>{failures:,}</td><td>{number(p.get("p95_ms"), 1)} ms<small>{ci}</small></td><td>{number(p.get("p99_ms"), 1)} ms</td></tr>'
        )
    return (
        '<div class="table-wrap" role="region" aria-label="HTTP acceptance and conditional latency" tabindex="0"><table class="capacity-table"><caption>Poisson offered load. Latencies condition on successful responses; HTTP 429 requests are shown beside them.</caption><thead><tr><th scope="col">Offered load</th><th scope="col">Successful</th><th scope="col">HTTP 429</th><th scope="col">Other failures</th><th scope="col">Conditional p95</th><th scope="col">Conditional p99</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table></div>"
    )


STAGES = {
    "hybrid_retrieval": "Dense retrieval and fusion",
    "augmented_ltr": "Fused-pool LambdaMART",
    "error_review": "Assistant case review",
    "http_baseline": "Baseline HTTP campaign",
    "serving_pilot": "Historical serving-path pilot",
    "teacher_quality_gate": "Teacher quality gate",
    "family1": "Confirmatory family 1",
    "family2": "Confirmatory family 2",
}


def build_report(root, output, *, data_root=None):
    root, output = Path(root), Path(output)
    data_root = (
        Path(data_root)
        if data_root is not None
        else Path(os.environ.get("ESCI_DATA", Path.home() / "esci-data"))
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "assets").mkdir(exist_ok=True)
    sources = Sources(root, output)
    evaluation = sources.read("results/completion/evaluation.json")
    status = sources.read("results/completion/status.json")
    research = sources.read("results/research_campaign.json")
    hybrid = sources.read("results/hybrid_full_dev.json")
    augmented = sources.read("results/augmented_ltr_dev.json")
    extras = sources.read("results/l3_dev_full.json")
    teacher = sources.read("results/teacher-gate-dev.json")
    cost = sources.read("results/cost_attribution.json")
    catalog = sources.read("results/text_catalog.json")
    http_path = status.get("local_http_baseline", {}).get(
        "evidence", "results/loadtest/20261031T002609Z-387258.json"
    )
    candidate_path = (root / http_path).resolve()
    if not candidate_path.is_relative_to(root.resolve()):
        raise ValueError("HTTP aggregate path must stay inside the repository")
    http = sources.read(http_path)
    quant = []
    for length in (32, 64, 128):
        prefix = f"artifacts/student/baseline-quality/len{length}"
        a = sources.read(f"{prefix}/protocol-a.json", external=data_root)
        b = sources.read(f"{prefix}/serving-candidates.json", external=data_root)
        if a or b:
            quant.append((length, a, b))
    a_data, b_data = (
        a_rows(evaluation, extras, augmented, teacher),
        b_rows(evaluation, hybrid, augmented),
    )
    teacher_finding = ""
    comparisons = [r for r in teacher.get("comparisons", []) if r.get("ndcg", {}).get("ci95")]
    if teacher.get("gate_pass_all") is True and comparisons:
        comparison = max(comparisons, key=lambda row: row["ndcg"].get("baseline", 0))
        delta, interval = comparison["ndcg"]["diff"], comparison["ndcg"]["ci95"]
        teacher_finding = f'<div class="finding"><strong>The teacher passes its recorded dev gate</strong>Against {esc(comparison["baseline"])}, paired full-list nDCG changes by {"+" if delta >= 0 else ""}{number(delta)} (95% query-cluster CI {number(interval[0])} to {number(interval[1])}). This is a selection-affected development comparison; no held-out improvement is claimed.</div>'
    campaign_heading = (
        "Campaign evidence recorded"
        if research.get("status") == "complete"
        else "Research campaign in progress"
    )
    students, teachers = research.get("student_fits", {}), research.get("teacher_fits", {})
    fit_text = f"Teacher fits: {teachers.get('complete', 'Not recorded')} of {teachers.get('planned', 'Not recorded')}. Student fits: {students.get('complete', 'Not recorded')} of {students.get('planned', 'Not recorded')} complete; {students.get('partial', 'Not recorded')} partial."
    if research.get("confirmatory_families_read"):
        held = (
            "Recorded confirmatory families: "
            + ", ".join(map(str, research["confirmatory_families_read"]))
            + ". Their evidence is separate from these dev tables."
        )
    else:
        held = "Final confirmatory model-comparison families remain unopened. No held-out improvement is claimed."
    a_negative = ""
    baseline = next((r["metrics"].get("ndcg") for r in a_data if r["title"] == "Tuned BM25F"), None)
    aug_row = next((r for r in a_data if r["title"] == "Fused-pool LambdaMART"), None)
    if aug_row and baseline is not None and aug_row["metrics"]["ndcg"] < baseline:
        a_negative = '<div class="finding"><strong>A useful negative result</strong>Fused-pool LambdaMART scores below tuned BM25 on the judged-candidate dev distribution in these recorded runs. Augmentation is an experiment, not an assumed improvement. Its catalog behavior is reported separately.</div>'
    svg = bounds_svg(b_data, output / "assets/catalog-bounds.svg")
    bound_figure = (
        f'<figure class="bound-figure"><div class="plot-scroll" tabindex="0" role="region" aria-label="Catalog bounds figure">{svg}</div><figcaption>The interval is the gap between two unjudged-relevance assumptions, not a confidence interval. Wider intervals mean the judgment pool leaves more quality unidentified. <a href="assets/catalog-bounds.svg" download>Download the figure</a>.</figcaption></figure>'
        if svg
        else ""
    )
    quant_html = '<p class="missing">Full-dev compression aggregates are not recorded in this snapshot. Export parity alone does not establish ranking equivalence.</p>'
    if quant:
        cells = []
        for length, a, b in quant:
            gate = a.get("gate", {})
            robust = b.get("robust_catalog_gate", {}) or {}
            result_a = (
                "Established"
                if gate.get("passed") is True
                else "Not established"
                if gate.get("passed") is False
                else "Not recorded"
            )
            result_b = (
                "Established"
                if robust.get("passed") is True
                else "Not established"
                if robust.get("passed") is False
                else "Not recorded"
            )
            cells.append(
                f'<tr><th scope="row">{length} tokens</th><td>{number(a.get("fp32", {}).get("ndcg"))}</td><td>{number(a.get("int8", {}).get("ndcg"))}</td><td>{result_a}<span class="row-detail">margin ±{number(a.get("margin"))} nDCG</span></td><td>{result_b}<span class="row-detail">margin ±{number(robust.get("margin"))} raw DCG</span></td></tr>'
            )
        quant_html = (
            '<div class="table-wrap" role="region" aria-label="Pretrained compression evidence" tabindex="0"><table><caption>Pretrained MiniLM-L6 only. Descriptive, unadjusted dev tests; these are not trained-student results or prospective compression budgets.</caption><thead><tr><th scope="col">Inference length</th><th scope="col">A fp32 nDCG</th><th scope="col">A int8 nDCG</th><th scope="col">Fully judged TOST</th><th scope="col">Shared-unknown catalog gate</th></tr></thead><tbody>'
            + "".join(cells)
            + "</tbody></table></div>"
        )
    stage_rows = []
    for stage in research.get("stages", []):
        label = STAGES.get(stage.get("id"), stage.get("id", "Unknown stage"))
        recorded = stage.get("status") == "recorded" or (
            stage.get("id") == "teacher_quality_gate" and bool(teacher.get("teacher"))
        )
        stage_rows.append(
            f'<tr><th scope="row">{esc(label)}</th><td class="status-{"recorded" if recorded else "pending"}">{"Recorded" if recorded else "Pending"}</td><td>See campaign aggregate</td></tr>'
        )
    stages = (
        '<div class="table-wrap" role="region" aria-label="Campaign evidence status" tabindex="0"><table class="stage-table"><caption>Recorded means an aggregate artifact is present. It does not mean every quality or latency gate passed.</caption><thead><tr><th scope="col">Stage</th><th scope="col">Status</th><th scope="col">Evidence</th></tr></thead><tbody>'
        + "".join(stage_rows)
        + "</tbody></table></div>"
        if stage_rows
        else '<p class="missing">No campaign stage aggregate is recorded yet. Full teacher/student comparisons remain pending.</p>'
    )
    font_manifest = fonts(output)
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    source_list = "".join(
        f'<li><a href="{esc(r["snapshot"])}">{esc(r["source"])}</a><code>{r["sha256"][:12]}</code></li>'
        for r in sources.rows
    )
    host = http.get("worker", {}).get("host", "Not recorded")
    bundle = http.get("identity", {}).get("bundle_id", "Not recorded")
    worker = http.get("worker", {})
    siblings = worker.get("verified_smt_siblings", [])
    affinity = worker.get("affinity", [])
    if len(siblings) == 2 and siblings == affinity:
        cpu_scope = "Two SMT siblings on one physical core, CPUs " + ", ".join(map(str, affinity))
    else:
        cpu_scope = "Recorded CPU affinity: " + (
            ", ".join(map(str, affinity)) if affinity else "not recorded"
        )
    cap = worker.get("memory_limit", {}).get("bytes")
    memory_scope = (
        f"{number(cap / 1024**3, 0)}-GiB process cap" if cap else "memory cap not recorded"
    )
    capacity_scope = (
        (
            f'<div class="scope"><p>Measured baseline: <code>{esc(bundle)}</code> on {esc(host)} localhost. '
            f"{esc(cpu_scope)}; {esc(memory_scope)}. This is a shared local proxy, not a cloud SLA or the final learned bundle.</p></div>"
        )
        if http.get("status") == "complete"
        else ""
    )
    audit = status.get("error_analysis", {})
    if audit.get("complete"):
        n_cases = audit.get("losses", 0) + audit.get("wins", 0)
        audit_scope = f"The {n_cases}-case development audit is assistant-reviewed, not independent human adjudication; suspected label noise is not proven label error."
    else:
        audit_scope = "Case-audit completion is not recorded in this snapshot. Independent human adjudication is not established."
    catalog_scope = (
        f"US catalog: {catalog['products']:,} products."
        if isinstance(catalog.get("products"), int)
        else "US catalog size is not recorded in this snapshot."
    )
    source_a = sources.link("results/completion/evaluation.json", "Ladder aggregate")
    source_teacher = sources.link("results/teacher-gate-dev.json", "Teacher dev gate")
    source_b = sources.link("results/hybrid_full_dev.json", "Hybrid dev aggregate")
    source_aug = sources.link("results/augmented_ltr_dev.json", "Augmented LTR aggregate")
    source_http = sources.link(http_path, "HTTP aggregate")
    source_research = sources.link("results/research_campaign.json", "Campaign status aggregate")
    source_cost = sources.link("results/cost_attribution.json", "Compute attribution snapshot")
    ledger = cost.get("gpu_ledger", {}).get("closed_esci_reported_wall_hours")
    cost_text = "Dollar cost is not measured. Local hardware use is not financially free; prices, energy and billing remain unset."
    if ledger is not None:
        cost_text += f" The ledger snapshot records {number(ledger, 2)} closed-job GPU wall hours as of {esc(cost.get('as_of_utc', 'its recorded timestamp'))}; overlapping training summaries must not be added to that total."
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'self'; font-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'"><meta name="description" content="Source-linked research evidence for Amazon ESCI search: judged reranking, catalog bounds, CPU capacity and an unfinished teacher/student campaign."><title>Hard-query product search — evidence report</title><link rel="stylesheet" href="assets/report.css"><link rel="preload" href="assets/DejaVuSans.woff" as="font" type="font/woff" crossorigin></head>
<body><a class="skip" href="#main">Skip to evidence</a><div class="frame"><header class="masthead"><a class="wordmark" href="#overview">ESCI search<small>Local research evidence</small></a><a href="../README.md">Repository guide</a></header><div class="layout"><aside class="contents"><nav aria-label="Report contents"><a href="#overview">Evidence snapshot</a><a href="#protocol-a">Judged reranking</a><a href="#protocol-b">Catalog retrieval</a><a href="#capacity">CPU capacity</a><a href="#compression">Compression</a><a href="#campaign">Open research gates</a><a href="#reproduce">Sources &amp; reproduction</a></nav><p class="reading-note">Protocol A fixes the judged candidates.<br>Protocol B searches the catalog.</p></aside>
<main id="main"><section class="opening" id="overview"><h1>Hard-query product search</h1><p class="standfirst">Development evidence from Amazon ESCI: judged-candidate reranking, catalog retrieval and a CPU serving baseline.</p><div class="status-line"><strong>{campaign_heading}</strong>{esc(held)}<span class="fit-counts">{esc(fit_text)}</span></div><p class="note">This is a static research report. {esc(catalog_scope)} Development data selected configurations; the tables below do not establish conversion lift, production traffic performance or a cloud SLA.</p></section>
<section class="chapter" id="protocol-a"><div class="section-heading"><h2>Judged-candidate reranking</h2><span class="protocol">Protocol A</span></div><p>Every system reranks the same judged candidate lists. Full-list nDCG measures ordering inside that pool; it does not measure whether catalog retrieval finds those products.</p><p class="note">{esc(evaluation.get("n_queries", "Not recorded"))} development queries. Query-cluster uncertainty and training-seed variation are distinct; all dev comparisons are selection-affected.</p>{table_a(a_data)}<p class="source-note">{source_a} · {sources.link("results/l3_dev_full.json", "Additional zero-shot runs")} · {source_aug} · {source_teacher}</p>{teacher_finding}{a_negative}<p class="note">Public BGE weights have unresolved ESCI pretraining exposure. The cosine-feature LTR is a candidate-only experiment and cannot be substituted for a different catalog encoder without a compatibility check.</p></section>
<section class="chapter" id="protocol-b"><div class="section-heading"><h2>Catalog retrieval and survival</h2><span class="protocol">Protocol B</span></div><p>Catalog search can return unjudged products. The lower endpoint assigns them gain zero; the upper endpoint assigns Exact gain. Both endpoints are necessary context for the reported ordering.</p>{bound_figure}{table_b(b_data)}<div class="legend"><span><i class="key-known" aria-hidden="true"></i>Unjudged gain 0</span><span><i class="key-unknown" aria-hidden="true"></i>Extent to unjudged gain 1</span></div><p class="source-note">{source_b} · {source_aug}</p><p class="note">These item-level endpoints are separate from duplicate-cluster sensitivity in the source. Agreement at both endpoints is not a uniform guarantee over every shared assignment of unknown labels. Pool recall is favored by the judgment pool’s construction.</p><div class="finding"><strong>Candidate skew remains visible</strong>Fused-pool LTR can lose judged-list nDCG while changing catalog endpoints in different directions. A better score inside the candidate pool is insufficient evidence of a better retrieval funnel.</div></section>
<section class="chapter" id="capacity"><div class="section-heading"><h2>CPU request capacity</h2><span class="protocol">Local HTTP</span></div><p>Acceptance belongs beside latency. A successful-response percentile leaves rejected requests out of its sample, so it cannot describe service availability on its own.</p>{capacity_scope}{capacity(http)}<p class="source-note">{source_http} · <a href="../docs/fragments/lab-loadtest.md">Host and harness notes</a></p><p class="note">Conditional HTTP latencies include transport to the local server. Confidence intervals use a moving-block bootstrap; OS scheduling and filesystem cache remain external. Final student operating points require a separate measured campaign.</p><details><summary>Compute accounting and unmeasured prices</summary><p>{cost_text}</p><p>{source_cost} · <a href="../docs/cost-attribution.md">Accounting method</a></p></details></section>
<section class="chapter" id="compression"><div class="section-heading"><h2>Compression evidence</h2><span class="protocol">Pretrained baseline</span></div><p>Export checks and fully judged ranking tests are recorded separately from the catalog effect under unknown relevance. These baseline comparisons use an archived lexical/LTR serving-candidate trace, with its order and query batches frozen. They do not evaluate a final learned or hybrid bundle.</p>{quant_html}<p class="note">“Not established” is a lack of equivalence evidence, not proof of a relevance loss. The coupled-unknown gate uses raw DCG units and one grade per shared product across both precisions. No completed distilled-model result is implied by a pretrained export.</p></section>
<section class="chapter" id="campaign"><div class="section-heading"><h2>Open research gates</h2><span class="protocol">Evidence status</span></div><p>{esc(fit_text)} The planned student comparison includes augmented distillation, its matched label twin, a judged-only control, and target/field ablations across three seeds.</p>{stages}<p class="source-note">{source_research} · <a href="../docs/fragments/lab-student-full.md">Original student protocol and execution record</a></p><details><summary>What the labels and audit can support</summary><p>ESCI supplies human relevance grades, not clicks, purchases, prices or traffic. Exact-P@4 and Irrelevant@4 are offline proxies. {esc(audit_scope)}</p><p><a href="../results/error_analysis/L5-lambdamart-s1-vs-L1-bm25-tuned-v2.md">Read the case audit</a> · <a href="../docs/design.md">Design and failure modes</a></p></details></section>
<section class="chapter" id="reproduce"><div class="section-heading"><h2>Sources and reproduction</h2></div><p>This page is generated from aggregate JSON. It does not load models, relevance labels, per-query cases or raw request logs. Each linked snapshot below preserves the exact bytes and SHA-256 used for this build.</p><pre><code>uv run python scripts/build_results_page.py
uv run esci eval --B 10000
uv run pytest -q -m "not data and not gpu"</code></pre><p class="note">The first command rebuilds this page. The evaluator refreshes dev aggregates. CPU reproduction and a completed baseline release do not complete the teacher/student campaign. Long jobs preserve explicit PARTIAL/DONE status.</p><p><a href="assets/evidence-index.json" download>Download the evidence index</a> · <a href="../docs/study/serving_runs.md">Actual serving-path run reproduction</a> · <a href="../docs/study/results_page.md">Page generation guide</a></p><ul class="source-list">{source_list}</ul><p class="credit">Implementation and this report generator are AI-agent written at the owner’s request. Agent-run measurements were executed by assistants. Independently reproduce and understand the work before presenting its conclusions as your own engineering judgment.</p></section></main></div><footer><span>Snapshot built {now}. Source timestamps and scopes are retained in the aggregates.</span><span><a href="assets/FONT-LICENSE.txt">DejaVu font copyright and license</a></span></footer></div></body></html>"""
    (output / "assets/report.css").write_text(CSS.strip() + "\n", encoding="utf-8")
    temporary = output / "index.html.part"
    temporary.write_bytes(document.encode("utf-8"))
    asset_names = ["index.html", "assets/report.css", "assets/FONT-LICENSE.txt"]
    if b_data:
        asset_names.append("assets/catalog-bounds.svg")
    manifest = {
        "schema_version": 1,
        "generated_utc": now,
        "scope": "static aggregate research evidence; no labels, models or raw logs loaded",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sources": sources.rows,
        "fonts": font_manifest,
        "assets": {
            name: hashlib.sha256(
                (temporary if name == "index.html" else output / name).read_bytes()
            ).hexdigest()
            for name in asset_names
        },
    }
    (output / "assets/evidence-index.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    temporary.replace(output / "index.html")
    evidence_dir = (output / "assets/evidence").resolve()
    if not evidence_dir.is_relative_to(output.resolve()):
        raise ValueError("evidence snapshot directory escapes report output")
    current = {Path(r["snapshot"]).name for r in sources.rows}
    if evidence_dir.is_dir():
        for path in evidence_dir.iterdir():
            if (
                path.is_file()
                and not path.is_symlink()
                and path.name not in current
                and re.fullmatch(r"[a-f0-9]{12}-.+\.json", path.name)
                and path.resolve().parent == evidence_dir
            ):
                path.unlink()  # exact generated stale snapshot; no recursive deletion
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data-root", type=Path)
    args = parser.parse_args()
    result = build_report(args.root, args.out or args.root / "report", data_root=args.data_root)
    print(
        json.dumps(
            {
                "output": str(args.out or args.root / "report"),
                "sources": len(result["sources"]),
                "fonts": len(result["fonts"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
