"""Synthetic user-randomized launch-design checks. Agent-written 2026-10-30.

No customer outcome is inferred: Beta-Binomial assumptions are explicit and falsifiable.
"""
from __future__ import annotations

import json
import math

import numpy as np

from esci_search import config, stats


def simulate_aa(*,replicates=2000,users_per_arm=2000,sessions_per_user=8,
                conversion_probability=.05,rho=.25,seed=0) -> dict:
    if (any(isinstance(v,bool) or not isinstance(v,int) for v in (replicates,users_per_arm,sessions_per_user))
            or replicates < 1 or users_per_arm < 2 or sessions_per_user < 1):
        raise ValueError("positive whole replicates/sessions and at least two users per arm required")
    if not 0 < conversion_probability < 1 or not 0 <= rho < 1:
        raise ValueError("need probability in (0,1) and rho in [0,1)")
    rng = np.random.default_rng(seed)
    denominators = np.full(users_per_arm,sessions_per_user,dtype=float)
    naive_reject, delta_reject = 0,0
    mean_variance_ratio = []
    for _ in range(replicates):
        arms = []
        for _arm in range(2):
            if rho:
                concentration = 1/rho-1
                propensity = rng.beta(conversion_probability*concentration,
                                      (1-conversion_probability)*concentration,size=users_per_arm)
            else:
                propensity = np.full(users_per_arm,conversion_probability)
            purchases = rng.binomial(sessions_per_user,propensity)
            arms.append(stats.delta_method_ratio(purchases,denominators,None))
        a,b = arms
        pooled = (a.ratio+b.ratio)/2
        naive_var = pooled*(1-pooled)*2/(users_per_arm*sessions_per_user)
        delta_var = a.var+b.var
        diff = a.ratio-b.ratio
        p_naive = math.erfc(abs(diff)/math.sqrt(2*naive_var)) if naive_var else float(diff == 0)
        p_delta = math.erfc(abs(diff)/math.sqrt(2*delta_var)) if delta_var else float(diff == 0)
        naive_reject += p_naive < .05
        delta_reject += p_delta < .05
        if naive_var:
            mean_variance_ratio.append(delta_var/naive_var)

    def outcome(count):
        low,high = stats.binomial_ci(count,replicates)
        return {"rejections":count,"false_positive_rate":count/replicates,
                "binomial_95_ci":[low,high],"ci_contains_nominal_05":low <= .05 <= high}

    effect = stats.design_effect(sessions_per_user,rho)
    sizes = {}
    for mde,key in ((.02,"relative_mde_2pct"),(.05,"relative_mde_5pct")):
        sizes[key] = {"iid_sessions_per_arm":stats.sample_size_two_proportions(conversion_probability,mde),
                      "clustered_sessions_per_arm":stats.sample_size_two_proportions(conversion_probability,mde,deff=effect),
                      "with_assumed_50pct_cuped_variance_reduction":stats.sample_size_two_proportions(conversion_probability,mde,deff=effect*.5)}
    return {"synthetic":True,"seed":seed,"replicates":replicates,
            "assumptions":{"users_per_arm":users_per_arm,"sessions_per_user":sessions_per_user,
                           "conversion_probability":conversion_probability,"intra_user_correlation":rho,
                           "user_randomized":True,"nominal_alpha":.05,
                           "outcome_model":"Beta-Binomial per-user propensity; independent users"},
            "design_effect":effect,"mean_estimated_variance_ratio":float(np.mean(mean_variance_ratio)),
            "naive":outcome(naive_reject),"user_delta":outcome(delta_reject),"sample_sizes":sizes,
            "interpretation":"simulation validates an analysis method under stated assumptions; not observed search conversion"}


def write_aa_report(**kwargs):
    result = simulate_aa(**kwargs)
    path = config.results_dir()/"launch_aa.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2),encoding="utf-8")
    lines = ["# Synthetic launch-design check", "", result["interpretation"], "",
             f"Replicates={result['replicates']}; assumptions={result['assumptions']}; design effect={result['design_effect']:.3f}.", "",
             "| Analysis | False-positive rate | Binomial 95% CI |", "|---|---:|---:|"]
    for name in ("naive","user_delta"):
        row = result[name]
        lines.append(f"| {name} | {row['false_positive_rate']:.4f} | [{row['binomial_95_ci'][0]:.4f}, {row['binomial_95_ci'][1]:.4f}] |")
    lines += ["", "## Illustrative sample sizes", "", "All sizes are per arm, conditional on the declared baseline, MDE, ICC and hypothetical CUPED reduction.", "",
              "| Relative MDE | IID sessions | With user clustering | With assumed CUPED |", "|---|---:|---:|---:|"]
    for name,row in result["sample_sizes"].items():
        lines.append(f"| {name} | {row['iid_sessions_per_arm']:,} | {row['clustered_sessions_per_arm']:,} | {row['with_assumed_50pct_cuped_variance_reduction']:,} |")
    path.with_suffix(".md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return result
