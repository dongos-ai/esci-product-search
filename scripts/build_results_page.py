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
        if key in self.values:
            return self.values[key]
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
    # Backend tags identify numerical implementations, not additional training recipes.
    # Keep canonical CPU/CUDA groups separate from served FP32/int8 export runs.
    student_groups = {}
    for name, metrics in systems.items():
        match = re.fullmatch(r"(L7-.+?)-s([123])(-.*)?", name)
        if match and metrics.get("ndcg") is not None:
            variant = match[3] or ""
            backend = "CUDA FP32" if variant.endswith("-cuda-fp32") else "CPU FP32"
            recipe = variant.removesuffix("-cuda-fp32")
            if (
                recipe.endswith(("-int8", "-fp32"))
                or "-onnx-" in name
                or "-operating-grid-" in name
                or "serving" in name
                or "deploy" in name
            ):
                continue
            student_groups.setdefault((match[1], recipe, backend), []).append(metrics)
    grouped_students = set()
    for (base, recipe, backend), values in sorted(student_groups.items()):
        result.append(
            {
                "title": base + "-s*" + recipe,
                "detail": f"Original canonical recipe using {backend}. Mean of {len(values)} recorded seeds.",
                "metrics": mean_metrics(values),
                "seeds": len(values),
                "range": [min(v["ndcg"] for v in values), max(v["ndcg"] for v in values)],
            }
        )
        grouped_students.update(
            name
            for name in systems
            if re.fullmatch(
                re.escape(base)
                + r"-s[123]"
                + re.escape(recipe)
                + ("-cuda-fp32" if backend == "CUDA FP32" else ""),
                name,
            )
        )
    for name, metrics in systems.items():
        if name in grouped_students:
            continue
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


def _table(caption, headers, rows):
    return (
        '<div class="table-wrap" role="region" tabindex="0" aria-label="'
        + esc(caption)
        + '"><table><caption>'
        + esc(caption)
        + "</caption><thead><tr>"
        + "".join('<th scope="col">' + esc(h) + "</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join(
            '<tr><th scope="row">'
            + esc(row[0])
            + "</th>"
            + "".join("<td>" + esc(v) + "</td>" for v in row[1:])
            + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def served_quality_rows(report):
    """Use frozen F1 roles, not a high canonical score substituted for a served export."""
    comparisons = {row["id"]: row for row in report.get("comparisons", [])}
    roles = (
        ("Actual served export", "F1.1", "a"),
        ("Tuned BM25", "F1.1", "b"),
        ("Full teacher", "F1.3", "a"),
        ("Best L3 frozen on dev", "F1.3", "b"),
        ("README recipe", "F1.5", "b"),
        ("Int8 served export", "F1.7", "a"),
        ("FP32 served export", "F1.7", "b"),
    )
    rows = {}
    for title, cid, side in roles:
        key = comparisons.get(cid, {}).get(side)
        if key is not None and key in report.get("aggregates_primary", {}):
            if key in rows:
                rows[key]["title"] += " / " + title
            else:
                rows[key] = {
                    "title": title,
                    "system": key,
                    "metrics": report["aggregates_primary"][key],
                }
    return list(rows.values())


def _comparison_table(rows, caption):
    values = []
    for row in rows:
        decision = "Established" if row.get("reject_holm") is True else "Not established"
        interval = (
            f"{number(row.get('simultaneous_ci_low'))} to {number(row.get('simultaneous_ci_high'))}"
            f" ({number(row.get('simultaneous_ci_level'), 3, percent=True)})"
        )
        values.append(
            (
                row["id"] + ": " + row["a"] + " versus " + row["b"],
                row["metric"] + "; " + row["test"],
                number(row.get("margin")),
                number(row.get("diff")),
                interval,
                number(row.get("p_holm")),
                f"{decision}; n={row.get('n', 'Not recorded')}; clusters={row.get('n_clusters', 'Not recorded')}",
            )
        )
    return _table(
        caption,
        (
            "Comparison",
            "Endpoint / test",
            "Margin",
            "Difference",
            "Simultaneous CI",
            "Holm p",
            "Decision / population",
        ),
        values,
    )


def family_html(report):
    """Format only statistics supplied by the frozen-family producer."""
    name = report["family"]
    markup = f'<h3>{esc(STAGES.get(name, name))}</h3><p class="note">Primary n={esc(report.get("n_primary_queries"))}; all-query descriptive n={esc(report.get("n_all_queries"))}. Paired query_norm cluster bootstrap; {esc(report.get("bootstrap_replicates"))} replicates. Catalog primary unit: {esc(report.get("catalog_primary_unit"))}. All decisions condition on the frozen checkpoint/configuration and registered development trial counts.</p>'
    markup += _comparison_table(
        report.get("comparisons", []), "Primary family; separate Holm adjustment within this family"
    )
    markup += _table(
        "Frozen comparison power and realized detectability; no new selection",
        ("Comparison", "Realized SD_d", "Realized MDD", "Development SD_d", "Development Holm MDD"),
        [
            (
                r["id"],
                number(r.get("sd_d_realized")),
                number(r.get("mdd_realized")),
                number(r.get("development_power", {}).get("sd_d")),
                "; ".join(
                    f"{key}: {number(value)}"
                    for key, value in r.get("development_power", {}).get("mdd", {}).items()
                )
                or "Not recorded",
            )
            for r in report.get("comparisons", [])
        ],
    )
    if name == "family1":
        roles = served_quality_rows(report)
        markup += _table(
            "Actual served export pair and frozen references; primary-population Protocol A",
            ("Role / actual run", "Full nDCG", "Exact-P@4", "Irrelevant@4"),
            [
                (
                    r["title"] + ": " + r["system"],
                    number(r["metrics"].get("ndcg")),
                    number(r["metrics"].get("exact_p@4")),
                    number(r["metrics"].get("irrelevant@4")),
                )
                for r in roles
            ],
        )
    markup += _table(
        "Protocol B primary aggregates; stated catalog credit unit",
        ("Actual run", "DCG@10 lower", "DCG@10 upper"),
        [
            (key, number(v.get("dcg@10_lower")), number(v.get("dcg@10_upper")))
            for key, v in report.get("aggregates_primary", {}).items()
            if key.startswith("B/")
        ],
    )
    role_keys = {row["system"] for row in served_quality_rows(report)}
    other_a = [
        (key, number(v.get("ndcg")), number(v.get("exact_p@4")), number(v.get("irrelevant@4")))
        for key, v in report.get("aggregates_primary", {}).items()
        if key.startswith("A/") and key not in role_keys
    ]
    if other_a:
        markup += (
            "<details><summary>Original canonical twins and descriptive candidate runs</summary>"
            + _table(
                "Separate numerical paths; these scores do not replace actual served-export metrics",
                ("Actual run / backend tag", "Full nDCG", "Exact-P@4", "Irrelevant@4"),
                other_a,
            )
            + "</details>"
        )
    secondary = report.get("secondary_slice_comparisons", [])
    if secondary:
        markup += "<h3>Secondary slice family</h3>" + _comparison_table(
            secondary, "Separate slice-family Holm adjustment; not pooled with primary tests"
        )
    corroborating = [
        (row["id"], metric, number(item["diff"]), str(item["direction_agrees_with_primary"]))
        for row in report.get("comparisons", [])
        for metric, item in row.get("corroborating_results", {}).items()
    ]
    if corroborating:
        markup += _table(
            "Descriptive corroborating endpoints; no additional formal rejection",
            ("Comparison", "Endpoint", "Difference", "Direction agrees"),
            corroborating,
        )
    for key, label in (
        ("catalog_plain_sensitivity_primary", "Plain product-level catalog sensitivity"),
        ("candidate_clustered_sensitivity_primary", "Descriptive clustered candidate sensitivity"),
    ):
        if report.get(key):
            markup += _table(
                label,
                ("Actual run", "Endpoint", "Value"),
                [
                    (run, metric, number(value))
                    for run, metrics in report[key].items()
                    for metric, value in metrics.items()
                ],
            )
    gains = [
        (run, table, metric, number(value))
        for run, tables in report.get("gain_sensitivity_primary", {}).items()
        for table, metrics in tables.items()
        for metric, value in metrics.items()
    ]
    if gains:
        markup += (
            "<details><summary>Four-gain sensitivity on the primary population</summary>"
            + _table(
                "Descriptive gain sensitivity; no additional quality selection",
                ("Actual run", "Gain table", "Endpoint", "Value"),
                gains,
            )
            + "</details>"
        )
    retained = report.get("retained_gain")
    if retained:
        markup += (
            "<h3>Retained teacher gain</h3><p>"
            + (
                "Not identified: " + esc(retained.get("reason", "undefined denominator"))
                if retained.get("ratio") is None
                else f"{number(retained['ratio'])}; conditional 95% interval {number(retained.get('ci_low'))} to {number(retained.get('ci_high'))}."
            )
            + '</p><p class="note">'
            + esc(
                retained.get(
                    "scope", "Descriptive paired ratio; primary NI/TOST decisions remain separate"
                )
            )
            + "</p>"
        )
    shrinkage = [
        (
            row["id"],
            number(row["development_difference"]),
            number(row["diff"]),
            number(row.get("test_minus_development_difference")),
            number(row.get("effect_retention_ratio_vs_development")),
        )
        for row in report.get("comparisons", [])
        if "development_difference" in row
    ]
    if shrinkage:
        markup += _table(
            "Dev-to-test effect shrinkage; descriptive, conditional on selection",
            (
                "Comparison",
                "Dev difference",
                "Test difference",
                "Test minus dev",
                "Effect-retention ratio",
            ),
            shrinkage,
        )
    markup += f'<p class="source-note">Registration SHA256 <code>{esc(report.get("registration_sha256", "Not recorded"))}</code>; family digest <code>{esc(report.get("family_digest", "Not recorded"))}</code>. Unknown-relevance bounds are identification endpoints, not confidence intervals; agreement is not proof of true catalog superiority.</p>'
    return markup


def power_html(report):
    if not report:
        return '<p class="missing">Power and resolvable margins are pending.</p>'
    from esci_search.reporting import FAMILY_M

    family2 = report.get("families", {}).get("family2", {})
    historical = family2.get("m", FAMILY_M["family2"]) != FAMILY_M["family2"] or any(
        r.get("id") == "F2.3"
        or (r.get("family") == "family2" and r.get("m", FAMILY_M["family2"]) != FAMILY_M["family2"])
        for r in report.get("comparisons", [])
    )
    scope = "Family 2 is fixed at 2 comparisons (F2.1 and F2.2); TREC is omitted from the joint registration."
    if historical:
        scope = (
            "Historical planning snapshot (" + str(report.get("generated_utc", "date not recorded"))
            + "): recorded family sizes and numerical values are preserved. " + scope
        )
    return "<h3>Power and resolvable margins</h3>" + f'<p class="source-note">{esc(scope)}</p>' + _table(
        "Development proxy power; realized MDD/SD are reported separately by the frozen family",
        (
            "Family / comparison",
            "Recorded family m",
            "Endpoint",
            "Proxy status",
            "SD_d",
            "Holm MDD",
            "Smallest resolvable margin",
        ),
        [
            (
                str(r.get("family")) + "/" + str(r.get("id")),
                r.get("m", "Not recorded"),
                r.get("metric", "Not recorded"),
                r.get("status", "Not recorded"),
                number(r.get("sd_d")),
                number(r.get("mdd_holm")),
                number(r.get("smallest_margin_holm")),
            )
            for r in report.get("comparisons", [])
        ],
    )


def operating_html(report):
    from esci_search.figures import operating_cells

    cells = operating_cells(report)
    if not report:
        return '<p class="missing">Operating-point grid is pending; no final quality/latency point is invented.</p>'
    rows = []
    for cell in cells:
        selected = (
            "Selected experimental reference; "
            if cell["cell_id"] == report.get("selected_cell_id")
            else ""
        )
        goals = "; ".join(
            f"{key}: "
            + (
                "pass"
                if value is True
                else "not established"
                if value is False
                else "not required/recorded"
            )
            for key, value in cell["goals"].items()
        )
        rows.append(
            (
                cell["cell_id"],
                cell["status"] + (": " + cell["failure_reason"] if cell["failure_reason"] else ""),
                number(cell["p95_ms"], 1),
                number(cell["protocol_a_ndcg"]),
                number(cell["clustered_dcg_lower"]),
                number(cell["clustered_dcg_upper"]),
                selected + goals,
            )
        )
    return (
        _table(
            "All36 registered dev cells; failed/refused cells resolve without manufactured measurements",
            (
                "K / length / precision / upstream cell",
                "Observation status",
                "In-process p95 ms",
                "A nDCG",
                "Clustered lower",
                "Clustered upper",
                "Selection / goals",
            ),
            rows,
        )
        + '<p class="note">Grid timing is in-process p95, not conditional HTTP latency. HTTP acceptance and its successful-response p95/CI appear separately. A selected point may be an experimental reference with failed or unidentified gates; a green NI goal does not establish catalog truth.</p>'
    )


def registration_html(report):
    if not report:
        return '<p class="missing">Development trial counts and committed joint-registration summary are not recorded.</p>'
    roles, seeds, counts = (report.get(k) for k in ("roles", "selected_seeds", "dev_trial_counts"))
    if (
        report.get("format") != "esci-registration-summary-v1"
        or not isinstance(report.get("prereg_sha256"), str)
        or re.fullmatch("[0-9a-f]{64}", report["prereg_sha256"]) is None
        or not isinstance(report.get("joint_registration_git_commit"), str)
        or re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", report["joint_registration_git_commit"])
        is None
        or not isinstance(roles, dict)
        or not roles
        or not isinstance(seeds, dict)
        or not isinstance(counts, dict)
        or set(roles) != set(seeds)
        or set(roles) != set(counts)
        or any(not isinstance(v, str) for v in roles.values())
        or any(type(v) is not int or v < 1 for v in counts.values())
        or any(v is not None and (type(v) is not int or v not in (1, 2, 3)) for v in seeds.values())
    ):
        raise ValueError("invalid final registration summary")
    return (
        "<h3>Development trial counts</h3>"
        + _table(
            "Role-specific selection counts from the committed joint registration; separate from24/9 training attempts",
            ("Registered role", "Actual run", "Selected seed", "Development trials"),
            [
                (role, run, "Not seeded" if seeds[role] is None else seeds[role], counts[role])
                for role, run in roles.items()
            ],
        )
        + f'<p class="source-note">Preregistration SHA256 <code>{esc(report["prereg_sha256"])}</code>; committed joint registration <code>{esc(report["joint_registration_git_commit"])}</code>.</p>'
    )


REQUIRED_COMPLETION_STAGES = frozenset(
    {
        "hybrid_retrieval",
        "augmented_ltr",
        "error_review",
        "teacher_quality_gate",
        "student_evaluation",
        "retriever_evaluation",
        "final_serving_runs",
        "source_reproduction",
    }
)
RECEIPT_STAGES = frozenset(
    {"student_evaluation", "retriever_evaluation", "final_serving_runs", "source_reproduction"}
)


def _stage_ready(stage, root):
    if root is None or stage.get("status") != "recorded":
        return False
    evidence, expected = stage.get("evidence"), stage.get("sha256")
    if (
        not isinstance(evidence, str)
        or not isinstance(expected, str)
        or re.fullmatch("[0-9a-f]{64}", expected) is None
    ):
        return False
    path = (Path(root) / evidence).resolve()
    if (
        not path.is_relative_to((Path(root) / "results").resolve())
        or path.suffix != ".json"
        or not path.is_file()
    ):
        return False
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        while block := reader.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest() == expected


def _receipt_ready(stage, root, sources=None):
    """Check the small public receipt chain, never model/data hashes inside its children."""
    if not _stage_ready(stage, root):
        return False

    def small_json(relative, expected):
        path = (Path(root) / relative).resolve()
        if (
            not path.is_relative_to((Path(root) / "results").resolve())
            or path.suffix != ".json"
            or not path.is_file()
            or path.stat().st_size > 8 * 1024**2
            or not isinstance(expected, str)
            or re.fullmatch("[0-9a-f]{64}", expected) is None
        ):
            return None
        key = path.relative_to(Path(root).resolve()).as_posix()
        if sources is None:
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                return None
            value = json.loads(raw)
        else:
            value = sources.read(key)
            record = next((r for r in sources.rows if r["source"] == key), None)
            if record is None or record["sha256"] != expected:
                return None
        return value if isinstance(value, dict) else None

    summary = small_json(stage["evidence"], stage["sha256"])
    if (
        summary is None
        or summary.get("status") != "complete"
        or summary.get("prerequisites_passed") is not True
        or not isinstance(summary.get("scope"), str)
        or not summary["scope"].strip()
        or not isinstance(summary.get("source_hashes"), dict)
        or not summary["source_hashes"]
    ):
        return False
    return all(
        isinstance(path, str) and small_json(path, digest) is not None
        for path, digest in summary["source_hashes"].items()
    )


def _study_complete(
    research,
    families,
    operating,
    http,
    inputs,
    *,
    final_bundle=None,
    registration=None,
    stage_root=None,
    receipts=None,
):
    """Completion requires observed stage evidence, independently of gate direction."""
    from esci_search.figures import operating_cells

    if not all(families) or not operating or operating.get("status") != "complete":
        return False
    cells = operating_cells(operating)
    chosen = next((c for c in cells if c["cell_id"] == operating.get("selected_cell_id")), None)
    if (
        chosen is None
        or not final_bundle
        or not registration
        or http.get("status") != "complete"
        or http.get("identity", {}).get("bundle_id") != final_bundle.get("bundle_id")
    ):
        return False
    for key, count in (("teacher_fits", 3), ("student_fits", 24), ("retriever_fits", 9)):
        fits = research.get(key, {})
        if (
            fits.get("planned") != count
            or fits.get("complete") != count
            or len(fits.get("fits", [])) != count
            or any(r.get("status") != "complete" for r in fits["fits"])
        ):
            return False
        fields = (
            ("variant",)
            if key == "teacher_fits"
            else ("variant", "seed", "experiment")
            if key == "student_fits"
            else ("arm", "seed")
        )
        identities = [tuple(r.get(field) for field in fields) for r in fits["fits"]]
        if len(set(identities)) != count or any(
            any(v is None for v in identity) for identity in identities
        ):
            return False
        if key == "teacher_fits" and {r["variant"] for r in fits["fits"]} != {"full", "f0", "f1"}:
            return False
        if key != "teacher_fits":
            groups = {}
            for row in fits["fits"]:
                identity = tuple(row.get(field) for field in fields if field != "seed")
                groups.setdefault(identity, set()).add(row["seed"])
            if len(groups) != count // 3 or any(seeds != {1, 2, 3} for seeds in groups.values()):
                return False
    for family, prefix, count in zip(families, ("F1", "F2"), (8, 2)):
        ids = {r.get("id") for r in family.get("comparisons", [])}
        if not {f"{prefix}.{i}" for i in range(1, count + 1)} <= ids:
            return False
    for field in ("registration_sha256", "qrels_sha256"):
        value = families[0].get(field, "")
        if (
            not isinstance(value, str)
            or re.fullmatch("[0-9a-f]{64}", value) is None
            or families[1].get(field) != value
        ):
            return False
    if registration.get("prereg_sha256") != families[0]["registration_sha256"]:
        return False
    stages = {r.get("id"): r for r in research.get("stages", [])}
    return (
        all(_stage_ready(stages.get(k, {}), stage_root) for k in REQUIRED_COMPLETION_STAGES)
        and all(
            receipts.get(k)
            if receipts is not None
            else _receipt_ready(stages.get(k, {}), stage_root)
            for k in RECEIPT_STAGES
        )
        and all(inputs)
    )


def _figure_markup(path: Path) -> str:
    """Let keyboard users reach and scroll wide charts on narrow screens."""
    names = {
        "family1-dcg-10_lower": "Family 1 DCG at 10 lower bound",
        "family1-irrelevant-4": "Family 1 irrelevant results in the top four",
        "family1-ndcg": "Family 1 normalized discounted cumulative gain",
        "family2-dcg-10_lower": "Family 2 DCG at 10 lower bound",
        "operating-points-dev": "Development operating points",
    }
    title = esc(names.get(path.stem, path.stem.replace("-", " ").replace("_", " ")))
    return (
        '<figure class="bound-figure"><div class="plot-scroll" tabindex="0" role="region" '
        f'aria-label="{title} chart"><img src="assets/{esc(path.name)}" '
        f'alt="{title}. Exact values and units are in the adjacent tables."></div>'
        f'<figcaption><a href="assets/{esc(path.name)}" download>Download {esc(path.stem)}</a>. '
        'All plotted values come from the source-linked aggregates.</figcaption></figure>'
    )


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
    stages_by_id = {r.get("id"): r for r in research.get("stages", [])}
    receipts = {
        key: _receipt_ready(stages_by_id.get(key, {}), root, sources) for key in RECEIPT_STAGES
    }
    hybrid = sources.read("results/hybrid_full_dev.json")
    augmented = sources.read("results/augmented_ltr_dev.json")
    extras = sources.read("results/l3_dev_full.json")
    teacher = sources.read("results/teacher-gate-dev.json")
    cost = sources.read("results/cost_attribution.json")
    catalog = sources.read("results/text_catalog.json")
    families = [
        sources.read(f"results/confirmatory/{name}.json") for name in ("family1", "family2")
    ]
    for expected, family in zip(("family1", "family2"), families):
        if family and (
            family.get("family") != expected or not isinstance(family.get("comparisons"), list)
        ):
            raise ValueError("confirmatory family identity/schema mismatch")
    power = sources.read("results/power.json")
    operating = sources.read("results/operating_point_selection.json")
    registration = sources.read("results/final_registration_summary.json")
    registration_markup = registration_html(registration)
    if registration and any(
        f and f.get("registration_sha256") != registration["prereg_sha256"] for f in families
    ):
        raise ValueError("final registration summary differs from frozen family registration")
    http_path = status.get("local_http_baseline", {}).get(
        "evidence", "results/loadtest/20261031T002609Z-387258.json"
    )
    candidate_path = (root / http_path).resolve()
    if not candidate_path.is_relative_to(root.resolve()):
        raise ValueError("HTTP aggregate path must stay inside the repository")
    http = sources.read(http_path)
    final_pointer = status.get("final_http", {}).get("evidence")
    final_http = {}
    final_bundle = status.get("final_bundle", {})
    if final_pointer:
        if not isinstance(final_pointer, str) or not (
            root / final_pointer
        ).resolve().is_relative_to(root.resolve()):
            raise ValueError("final HTTP aggregate path must stay inside the repository")
        final_http = sources.read(final_pointer)
        if final_http and (
            not final_bundle.get("bundle_id")
            or final_http.get("identity", {}).get("bundle_id") != final_bundle["bundle_id"]
        ):
            raise ValueError("final HTTP aggregate differs from the actual final bundle")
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
    study_complete = _study_complete(
        research,
        families,
        operating,
        final_http,
        (hybrid.get("done"), augmented, teacher, power),
        final_bundle=final_bundle,
        registration=registration,
        stage_root=root,
        receipts=receipts,
    )
    campaign_heading = (
        "Campaign evidence recorded" if study_complete else "Research campaign in progress"
    )
    students, teachers = research.get("student_fits", {}), research.get("teacher_fits", {})
    fit_text = f"Teacher fits: {teachers.get('complete', 'Not recorded')} of {teachers.get('planned', 'Not recorded')}. Student fits: {students.get('complete', 'Not recorded')} of {students.get('planned', 'Not recorded')} complete; {students.get('partial', 'Not recorded')} partial."
    if any(families):
        held = "The held-out comparisons use fixed model checkpoints and prespecified query groups. Interpret the results in light of how many configurations were tried during development."
    elif research.get("confirmatory_families_read"):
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
        if stage.get("id") in RECEIPT_STAGES:
            recorded = receipts[stage["id"]]
        evidence = stage.get("evidence")
        canonical = (root / evidence).resolve() if isinstance(evidence, str) else None
        evidence_key = (
            canonical.relative_to(root.resolve()).as_posix()
            if canonical and canonical.is_relative_to(root.resolve())
            else ""
        )
        stage_rows.append(
            f'<tr><th scope="row">{esc(label)}</th><td class="status-{"recorded" if recorded else "pending"}">{"Recorded" if recorded else "Pending"}</td><td>{sources.link(evidence_key) if evidence_key else "See campaign aggregate"}</td></tr>'
        )
    stages = (
        '<div class="table-wrap" role="region" aria-label="Campaign evidence status" tabindex="0"><table class="stage-table"><caption>Recorded means an aggregate artifact is present. It does not mean every quality or latency gate passed.</caption><thead><tr><th scope="col">Stage</th><th scope="col">Status</th><th scope="col">Evidence</th></tr></thead><tbody>'
        + "".join(stage_rows)
        + "</tbody></table></div>"
        if stage_rows
        else '<p class="missing">No campaign stage aggregate is recorded yet. Full teacher/student comparisons remain pending.</p>'
    )
    fit_rows = research.get("student_fits", {}).get("fits", [])
    seed_context = (
        _table(
            "Full24 planned-fit context; status does not imply a passed quality gate",
            ("Original recipe", "Seed", "Experiment", "Fit status"),
            [
                (
                    r.get("variant", "Not recorded"),
                    r.get("seed", "Not recorded"),
                    r.get("experiment", "Not recorded"),
                    r.get("status", "Not recorded"),
                )
                for r in fit_rows
            ],
        )
        if fit_rows
        else '<p class="missing">Per-fit context for the24-run student matrix is not recorded.</p>'
    )
    final_sections = ""
    for i, family in enumerate(families, 1):
        if family:
            final_sections += (
                family_html(family)
                + '<p class="source-note">'
                + sources.link(f"results/confirmatory/family{i}.json")
                + "</p>"
            )
        else:
            final_sections += f'<p class="missing">Confirmatory family {i} is pending; no held-out outcome is inferred from development scores.</p>'
    final_sections += (
        power_html(power) + '<p class="source-note">' + sources.link("results/power.json") + "</p>"
    )
    final_sections += (
        registration_markup
        + '<p class="source-note">'
        + sources.link("results/final_registration_summary.json")
        + "</p>"
    )
    final_sections += (
        operating_html(operating)
        + '<p class="source-note">'
        + sources.link("results/operating_point_selection.json")
        + "</p>"
    )
    final_http_markup = (
        '<h3>Final HTTP measurement</h3><p class="note">Actual final branch '
        + esc(final_bundle.get("branch", "Not recorded"))
        + "; bundle "
        + esc(final_bundle.get("bundle_id", "Not recorded"))
        + "; serving run "
        + esc(final_bundle.get("serving_system", "Not recorded"))
        + ".</p>"
        + capacity(final_http)
        + '<p class="source-note">'
        + sources.link(final_pointer)
        + "</p>"
        if final_http
        else '<p class="missing">Final HTTP acceptance and conditional latency are pending.</p>'
    )
    from esci_search.figures import make_final_figures

    final_figures = make_final_figures(
        [f for f in families if f], operating_points=operating, output=output / "assets"
    )
    final_sections += "".join(_figure_markup(path) for path in final_figures if path.suffix == ".svg")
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
    standfirst = (
        "How often does an irrelevant product reach the top four? This Amazon ESCI study tests ranking on judged lists, retrieval across the catalog and response times on a local CPU."
        if any(families)
        else "This development study uses Amazon ESCI to test product ranking, catalog retrieval and a local CPU baseline."
    )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'self'; font-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'"><meta name="description" content="Source-linked aggregate research evidence for Amazon ESCI search: judged reranking, catalog bounds, frozen comparisons and CPU capacity."><title>Hard-query product search — evidence report</title><link rel="stylesheet" href="assets/report.css"></head>
<body><a class="skip" href="#main">Skip to evidence</a><div class="frame"><header class="masthead"><a class="wordmark" href="#overview">ESCI search<small>Local research evidence</small></a><a href="../README.md">Repository guide</a></header><div class="layout"><aside class="contents"><nav aria-label="Report contents"><a href="#overview">Evidence snapshot</a><a href="#protocol-a">Judged reranking</a><a href="#protocol-b">Catalog retrieval</a><a href="#capacity">CPU capacity</a><a href="#compression">Compression</a><a href="#final-evidence">Frozen comparisons</a><a href="#campaign">Research status</a><a href="#reproduce">Sources &amp; reproduction</a></nav><p class="reading-note">Protocol A fixes the judged candidates.<br>Protocol B searches the catalog.</p></aside>
<main id="main"><section class="opening" id="overview"><h1>Hard-query product search</h1><p class="standfirst">{esc(standfirst)}</p><div class="status-line"><strong>{campaign_heading}</strong>{esc(held)}<span class="fit-counts">{esc(fit_text)}</span></div><p class="note">This is a static research report. {esc(catalog_scope)} Development data selected configurations; the tables below do not establish conversion lift, production traffic performance or a cloud SLA.</p></section>
<section class="chapter" id="protocol-a"><div class="section-heading"><h2>Judged-candidate reranking</h2><span class="protocol">Protocol A</span></div><p>Every system reranks the same judged candidate lists. Full-list nDCG measures ordering inside that pool; it does not measure whether catalog retrieval finds those products.</p><p class="note">{esc(evaluation.get("n_queries", "Not recorded"))} development queries. Query-cluster uncertainty and training-seed variation are distinct; all dev comparisons are selection-affected.</p>{table_a(a_data)}<p class="source-note">{source_a} · {sources.link("results/l3_dev_full.json", "Additional zero-shot runs")} · {source_aug} · {source_teacher}</p>{teacher_finding}{a_negative}<p class="note">Public BGE weights have unresolved ESCI pretraining exposure. The cosine-feature LTR is a candidate-only experiment and cannot be substituted for a different catalog encoder without a compatibility check.</p></section>
<section class="chapter" id="protocol-b"><div class="section-heading"><h2>Catalog retrieval and survival</h2><span class="protocol">Protocol B</span></div><p>Catalog search can return unjudged products. The lower endpoint assigns them gain zero; the upper endpoint assigns Exact gain. Both endpoints are necessary context for the reported ordering.</p>{bound_figure}{table_b(b_data)}<div class="legend"><span><i class="key-known" aria-hidden="true"></i>Unjudged gain 0</span><span><i class="key-unknown" aria-hidden="true"></i>Extent to unjudged gain 1</span></div><p class="source-note">{source_b} · {source_aug}</p><p class="note">These item-level endpoints are separate from duplicate-cluster sensitivity in the source. Agreement at both endpoints is not a uniform guarantee over every shared assignment of unknown labels. Pool recall is favored by the judgment pool’s construction.</p><div class="finding"><strong>Candidate skew remains visible</strong>Fused-pool LTR can lose judged-list nDCG while changing catalog endpoints in different directions. A better score inside the candidate pool is insufficient evidence of a better retrieval funnel.</div></section>
<section class="chapter" id="capacity"><div class="section-heading"><h2>CPU request capacity</h2><span class="protocol">Local HTTP</span></div><p>Acceptance belongs beside latency. A successful-response percentile leaves rejected requests out of its sample, so it cannot describe service availability on its own.</p><h3>Historical baseline HTTP</h3>{capacity_scope}{capacity(http)}<p class="source-note">{source_http} · <a href="../docs/fragments/lab-loadtest.md">Host and harness notes</a></p>{final_http_markup}<p class="note">Conditional HTTP latencies include transport to the local server. Confidence intervals use a moving-block bootstrap; OS scheduling and filesystem cache remain external. Experimental learned-branch measurements do not inherit passing goals from the earlier v1 grid.</p><details><summary>Compute accounting and unmeasured prices</summary><p>{cost_text}</p><p>{source_cost} · <a href="../docs/cost-attribution.md">Accounting method</a></p></details></section>
<section class="chapter" id="compression"><div class="section-heading"><h2>Compression evidence</h2><span class="protocol">Pretrained baseline</span></div><p>Export checks and fully judged ranking tests are recorded separately from the catalog effect under unknown relevance. These baseline comparisons use an archived lexical/LTR serving-candidate trace, with its order and query batches frozen. They do not evaluate a final learned or hybrid bundle.</p>{quant_html}<p class="note">“Not established” is a lack of equivalence evidence, not proof of a relevance loss. The coupled-unknown gate uses raw DCG units and one grade per shared product across both precisions. No completed distilled-model result is implied by a pretrained export.</p></section>
<section class="chapter" id="final-evidence"><div class="section-heading"><h2>Frozen model comparisons</h2><span class="protocol">Aggregate evidence</span></div><p>Actual served FP32/int8 exports and original canonical KD twins are different numerical paths. Formal decisions below use the frozen family's declared runs. Protocol A success does not establish true catalog quality; plain and clustered units remain separate.</p>{final_sections}</section>
<section class="chapter" id="campaign"><div class="section-heading"><h2>Research status</h2><span class="protocol">Evidence status</span></div><p>{esc(fit_text)} The planned student comparison includes augmented distillation, its matched label twin, a judged-only control, and target/field ablations across three seeds. Original canonical seed groups above disclose backend and recorded seed count. Their ranges are not query-cluster confidence intervals.</p>{seed_context}{stages}<p class="source-note">{source_research} · <a href="../docs/fragments/lab-student-full.md">Original student protocol and execution record</a></p><details><summary>What the labels and audit can support</summary><p>ESCI supplies human relevance grades, not clicks, purchases, prices or traffic. Exact-P@4 and Irrelevant@4 are offline proxies. {esc(audit_scope)}</p><p><a href="../results/error_analysis/L5-lambdamart-s1-vs-L1-bm25-tuned-v2.md">Read the case audit</a> · <a href="../docs/design.md">Design and failure modes</a></p></details></section>
<section class="chapter" id="reproduce"><div class="section-heading"><h2>Sources and reproduction</h2></div><p>This page is generated from aggregate JSON. It does not load models, relevance labels, per-query cases or raw request logs. Each linked snapshot below preserves the exact bytes and SHA-256 used for this build.</p><pre tabindex="0" role="region" aria-label="Commands for a local report"><code>uv sync --all-extras --frozen
uv run --no-sync python scripts/build_results_page.py --out report-local</code></pre><p class="note">These commands write a separate report using the aggregates in this checkout. Missing inputs can change the source count or research status. Building a report does not run model training or evaluation.</p><p><a href="assets/evidence-index.json" download>Download the evidence index</a> · <a href="../docs/study/serving_runs.md">Actual serving-path run reproduction</a> · <a href="../docs/study/results_page.md">Page generation guide</a></p><ul class="source-list">{source_list}</ul><p class="credit">Implementation and this report generator are AI-agent written at the owner’s request. Agent-run measurements were executed by assistants. Independently reproduce and understand the work before presenting its conclusions as your own engineering judgment.</p></section></main></div><footer><span>Snapshot built {now}. Source timestamps and scopes are retained in the aggregates.</span><span><a href="assets/FONT-LICENSE.txt">DejaVu font copyright and license</a></span></footer></div></body></html>"""
    (output / "assets/report.css").write_text(CSS.strip() + "\n", encoding="utf-8")
    temporary = output / "index.html.part"
    temporary.write_bytes(document.encode("utf-8"))
    asset_names = ["index.html", "assets/report.css", "assets/FONT-LICENSE.txt"]
    if b_data:
        asset_names.append("assets/catalog-bounds.svg")
    asset_names.extend("assets/" + path.name for path in final_figures)
    manifest = {
        "schema_version": 1,
        "generated_utc": now,
        "scope": "static aggregate research evidence; no labels, models or raw logs loaded",
        "study_complete": study_complete,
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
    parser.add_argument(
        "--out",
        type=Path,
        help="Output directory. Defaults to report-local beside a published report, otherwise report.",
    )
    parser.add_argument("--data-root", type=Path)
    args = parser.parse_args()
    output = args.out
    if output is None:
        # The anonymized distribution cannot regenerate all original research receipts.
        published = (args.root / "report" / "SHA256SUMS").is_file()
        output = args.root / ("report-local" if published else "report")
    result = build_report(args.root, output, data_root=args.data_root)
    print(
        json.dumps(
            {
                "output": str(output),
                "sources": len(result["sources"]),
                "fonts": len(result["fonts"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
