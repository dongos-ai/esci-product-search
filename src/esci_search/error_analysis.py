"""Seeded dev loss/win audit with explicit analyst provenance. Agent-written 2026-10-30."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from esci_search import config, evaluator, runs, text
from esci_search.evaluation import read_verified_run

CAUSES = {"negation", "number_unit_quantity", "brand", "size_color", "empty_html_field",
          "label_noise_suspected", "other", "uncertain"}


def evidence_digest(cases: list[dict]) -> str:
    evidence = [{key:value for key,value in row.items() if key not in {"cause","review_note"}} for row in cases]
    return hashlib.sha256(json.dumps(evidence,sort_keys=True,allow_nan=False).encode()).hexdigest()


def _top(run, qrels):
    return (run.sort(["query_id", "score", "product_id"], descending=[False, True, False])
            .unique("query_id", keep="first", maintain_order=True)
            .join(qrels, on=["query_id", "product_id"], validate="1:1"))


def select_deltas(delta, *, losses=150, wins=50, seed=0, tolerance=1e-12):
    """Retain valid original seeded draws and deterministically replace roundoff-only ties."""
    rng=np.random.default_rng(seed)
    candidates,initial={},{}
    for stratum,count in (("loss",losses),("win",wins)):
        frame=delta.filter(pl.col("delta") < 0 if stratum=="loss" else pl.col("delta") > 0).sort("query_id")
        candidates[stratum]=frame
        ids=frame["query_id"].to_numpy()
        initial[stratum]=set(rng.choice(ids,size=min(count,len(ids)),replace=False).tolist())
    fill=np.random.default_rng(np.random.SeedSequence([seed,2]))
    selected=[]
    for stratum,count in (("loss",losses),("win",wins)):
        valid=candidates[stratum].filter(pl.col("delta").abs() > tolerance)
        ids=set(valid["query_id"].to_list())
        chosen=initial[stratum] & ids
        remaining=sorted(ids-chosen)
        size=min(count,len(ids))-len(chosen)
        if size:
            chosen.update(fill.choice(remaining,size=size,replace=False).tolist())
        selected.extend({**row,"stratum":stratum} for row in valid.iter_rows(named=True) if row["query_id"] in chosen)
    return selected


def sample_cases(new, reference, qrels, queries, products, *, losses=150, wins=50, seed=0) -> list[dict]:
    if losses < 1 or wins < 1:
        raise ValueError("request positive loss and win sample sizes")
    a = evaluator.evaluate_frame(new, qrels).select("query_id", pl.col("ndcg").alias("a"))
    b = evaluator.evaluate_frame(reference, qrels).select("query_id", pl.col("ndcg").alias("b"))
    delta = a.join(b, on="query_id", validate="1:1").with_columns((pl.col("a")-pl.col("b")).alias("delta"))
    selected = select_deltas(delta,losses=losses,wins=wins,seed=seed)
    ta, tb = _top(new, qrels), _top(reference, qrels)
    gold = qrels.filter(pl.col("esci_label") == "E").sort("product_id").unique("query_id", keep="first")
    ids = {row["query_id"] for row in selected}
    ra = (new.sort(["query_id","score","product_id"],descending=[False,True,False])
          .with_columns(pl.col("product_id").cum_count().over("query_id").alias("new_rank")))
    rb = (reference.sort(["query_id","score","product_id"],descending=[False,True,False])
          .with_columns(pl.col("product_id").cum_count().over("query_id").alias("reference_rank")))
    changes = (ra.select("query_id","product_id","new_rank")
               .join(rb.select("query_id","product_id","reference_rank"),on=["query_id","product_id"],validate="1:1")
               .join(qrels,on=["query_id","product_id"],validate="1:1")
               .filter(pl.col("query_id").is_in(list(ids)))
               .with_columns(pl.col("esci_label").replace_strict(evaluator.GAINS["linear_corrected"],return_dtype=pl.Float64).alias("gain"))
               .with_columns((pl.col("gain")*(1/(pl.col("new_rank")+1).log(2)-1/(pl.col("reference_rank")+1).log(2))).alias("display_delta_dcg")))
    harmed = changes.filter(pl.col("display_delta_dcg") < 0).sort("display_delta_dcg").group_by("query_id",maintain_order=True).head(2)
    helped = changes.filter(pl.col("display_delta_dcg") > 0).sort("display_delta_dcg",descending=True).group_by("query_id",maintain_order=True).head(2)
    product_ids = set(pl.concat([ta, tb, gold, harmed, helped], how="diagonal_relaxed")
                      .filter(pl.col("query_id").is_in(list(ids)))["product_id"].to_list())
    visible = {row["product_id"]:row for row in products.filter(pl.col("product_id").is_in(list(product_ids))).iter_rows(named=True)}
    query_map = {row["query_id"]:row for row in queries.iter_rows(named=True)}
    tops = [{row["query_id"]:row for row in frame.iter_rows(named=True)} for frame in (ta, tb, gold)]

    def candidate(row):
        if row is None:
            return None
        fields = visible[row["product_id"]]
        return {"product_id":row["product_id"], "label":row["esci_label"],
                "title":fields.get("title", ""), "brand":fields.get("brand", ""),
                "color":fields.get("color", ""), "bullets":fields.get("bullets", "")[:1500]}

    context = {"harmed":{},"helped":{}}
    for name,frame in (("harmed",harmed),("helped",helped)):
        for row in frame.iter_rows(named=True):
            context[name].setdefault(row["query_id"],[]).append({**candidate(row),
                "new_rank":row["new_rank"],"reference_rank":row["reference_rank"],
                "display_delta_dcg":row["display_delta_dcg"]})

    return [{"query_id":row["query_id"], "query":query_map[row["query_id"]]["query"],
             "stratum":row["stratum"], "new_ndcg":row["a"], "reference_ndcg":row["b"],
             "delta_ndcg":row["delta"], "query_tags":text.query_slices(query_map[row["query_id"]]["query"]),
             "new_top1":candidate(tops[0].get(row["query_id"])),
             "reference_top1":candidate(tops[1].get(row["query_id"])),
             "judged_exact_example":candidate(tops[2].get(row["query_id"])),
             "most_harmed":context["harmed"].get(row["query_id"],[]),
             "most_helped":context["helped"].get(row["query_id"],[]),
             "cause":None, "review_note":None} for row in selected]


def summarize_review(cases: list[dict], *, analyst: str, independent_human=False) -> dict:
    if not cases:
        raise ValueError("an empty review cannot complete an error analysis")
    if not analyst.strip():
        raise ValueError("identify the analyst")
    if independent_human and ("assistant" in analyst.lower() or "codex" in analyst.lower()):
        raise ValueError("an assistant review is not independent human annotation")
    seen, counts = set(), {name:0 for name in sorted(CAUSES)}
    strata = {"loss": {name:0 for name in sorted(CAUSES)}, "win": {name:0 for name in sorted(CAUSES)}}
    for row in cases:
        if row["query_id"] in seen:
            raise ValueError("duplicate reviewed query")
        seen.add(row["query_id"])
        causes, note = row.get("cause"), row.get("review_note")
        if (not isinstance(causes, list) or not causes or set(causes) - CAUSES or len(set(causes)) != len(causes)
                or not isinstance(note, str) or len(note.strip()) < 12):
            raise ValueError("every sampled case requires explicit review tags and an evidence note")
        if row.get("stratum") not in strata:
            raise ValueError("review stratum must be loss or win")
        for cause in causes:
            counts[cause] += 1
            strata[row["stratum"]][cause] += 1
    return {"analyst":analyst, "independent_human_annotation":bool(independent_human),
            "n_cases":len(cases), "n_losses":sum(row["stratum"]=="loss" for row in cases),
            "n_wins":sum(row["stratum"]=="win" for row in cases), "cause_counts":counts,
            "cause_counts_by_stratum":strata, "multi_label":True,
            "interpretation":"counts within a deliberately stratified dev audit sample; not population error rates",
            "label_noise_caveat":"suspected label noise is an analyst hypothesis, not adjudicated ground truth"}


def create_sample(system: str, reference: str, *, losses=150, wins=50, seed=0) -> Path:
    a, b = runs.run_path("A","dev",system), runs.run_path("A","dev",reference)
    cases = sample_cases(read_verified_run(a), read_verified_run(b), runs.labels("dev"),
                         runs.candidates("dev").select("query_id","query","query_norm").unique(),
                         text.product_frame(columns=("title","brand","color","bullets")),
                         losses=losses,wins=wins,seed=seed)
    payload = {"split":"dev", "system":system, "reference":reference, "seed":seed,
               "sample_version":2,"numerical_tie_tolerance":1e-12,
               "run_hashes":{system:runs._sha256(a),reference:runs._sha256(b)},
               "selection":"seeded sign-stratified draw; roundoff-only ties discarded and deterministically filled from eligible cases",
               "requested":{"losses":losses,"wins":wins}, "actual_cases":len(cases),
               "selected_counts":{kind:sum(row["stratum"]==kind for row in cases) for kind in ("loss","win")},
               "sample_evidence_sha256":evidence_digest(cases),
               "example_ties":"product-id order only for showing examples and display DCG changes; full nDCG deltas are tie-aware",
               "review_complete":False,"cases":cases}
    path = config.results_dir()/"error_analysis"/f"{system}-vs-{reference}-v2.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError("audit sample exists; preserve prior annotations rather than overwrite")
    path.write_text(json.dumps(payload,indent=2),encoding="utf-8")
    return path


def finish_review(path: Path, *, analyst="assistant", independent_human=False) -> Path:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("split") != "dev":
        raise PermissionError("error analysis is dev-only")
    cases = payload["cases"]
    counts = {kind:sum(row["stratum"]==kind for row in cases) for kind in ("loss","win")}
    if (not cases or len(cases) != payload.get("actual_cases") or counts != payload.get("selected_counts")
            or evidence_digest(cases) != payload.get("sample_evidence_sha256")):
        raise ValueError("sample evidence/selected cases changed; only review tags and notes may be edited")
    summary = summarize_review(payload["cases"],analyst=analyst,independent_human=independent_human)
    payload.update(review_complete=True,review_summary=summary)
    path.write_text(json.dumps(payload,indent=2),encoding="utf-8")
    lines = ["# Development error analysis", "", f"Analyst: {analyst}; independent human annotation: {independent_human}.",
             "", summary["interpretation"], "", "| Cause | Loss cases | Win cases |", "|---|---:|---:|"]
    for cause in sorted(CAUSES):
        lines.append(f"| {cause} | {summary['cause_counts_by_stratum']['loss'][cause]} | {summary['cause_counts_by_stratum']['win'][cause]} |")
    lines += ["", "## Examples", ""]
    for row in payload["cases"][:12]:
        lines.append(f"- Query `{row['query']}` ({row['stratum']}, delta {row['delta_ndcg']:+.4f}): {row['review_note']}")
    target = path.with_suffix(".md")
    target.write_text("\n".join(lines)+"\n",encoding="utf-8")
    return target
