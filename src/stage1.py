"""Stage 1: context demand per instance from public mini-SWE-agent runs on SWE-bench Verified.

Source: per_instance_details.json of every mini-SWE-agent submission in the SWE-bench/experiments
repository (evaluation/verified/*mini-v*). These files give, per instance and model, the number of
model calls (api_calls), the cost, and whether the instance was resolved. Full trajectories with
token counts live in S3 (s3://swe-bench-submissions/bash-only/...) and are not used here.

Usage:
    git clone --depth 1 --filter=blob:none --sparse https://github.com/SWE-bench/experiments
    cd experiments && git sparse-checkout set --no-cone '/evaluation/verified/*mini-v*/metadata.yaml' \
        '/evaluation/verified/*mini-v*/per_instance_details.json' && cd ..
    python -m src.stage1 path/to/experiments

Outputs in data/stage1/:
    submissions.csv     one row per submission (model, resolved %, cost, version)
    per_instance.csv    one row per submission x instance
    context_demand.csv  one row per instance: median steps across models (steps_demand),
                        median within-model cost ratio (cost_demand), solve rate across models
    stage1_results.txt  the association checks below
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "stage1"


def collect(experiments: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    meta, rows = [], []
    for d in sorted(glob.glob(f"{experiments}/evaluation/verified/*mini-v*")):
        sub = os.path.basename(d)
        m = yaml.safe_load(open(f"{d}/metadata.yaml"))
        info = m.get("info", {})
        details = f"{d}/per_instance_details.json"
        meta.append({
            "submission": sub, "name": info.get("name"), "resolved_pct": info.get("resolved"),
            "mini_version": info.get("mini-swe-agent_version"), "instance_cost": info.get("instance_cost"),
            "instance_calls": info.get("instance_calls"), "open_weights": m.get("tags", {}).get("os_model"),
            "has_details": os.path.exists(details),
        })
        if os.path.exists(details):
            for iid, v in json.load(open(details)).items():
                rows.append({"submission": sub, "instance_id": iid, "api_calls": v.get("api_calls"),
                             "cost": v.get("cost"), "resolved": int(bool(v.get("resolved")))})
    return pd.DataFrame(meta), pd.DataFrame(rows).dropna(subset=["api_calls"])


def context_demand(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    med_cost = df[df.cost > 0].groupby("submission").cost.median()
    df["cost_ratio"] = (df.cost / df.submission.map(med_cost)).where(df.cost > 0)
    return df.groupby("instance_id").agg(
        steps_demand=("api_calls", "median"),
        cost_demand=("cost_ratio", "median"),
        solve_rate=("resolved", "mean"),
        n_models=("submission", "nunique"),
    )


def association_checks(df: pd.DataFrame, inst: pd.DataFrame) -> str:
    import statsmodels.formula.api as smf

    lines = []
    rho = inst[["steps_demand", "cost_demand", "solve_rate"]].corr(method="spearman").round(2)
    lines += ["Spearman correlations across 500 instances:", rho.to_string(), ""]

    d = df.copy()
    d["q"] = d.groupby("submission").api_calls.transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]))
    lines += ["Pooled solve rate by within-model step quintile (1 = fewest steps):",
              d.groupby("q", observed=True).resolved.mean().round(3).to_string(), ""]

    d["rel_steps"] = np.log(d.api_calls / d.groupby("submission").api_calls.transform("median"))
    mixed = d[d.groupby("instance_id").resolved.transform("std") > 0]
    m = smf.logit("resolved ~ rel_steps + C(submission) + C(instance_id)", data=mixed).fit(
        disp=0, maxiter=200, method="lbfgs")
    b, se = m.params["rel_steps"], m.bse["rel_steps"]
    lines += [
        "Within-instance test (logit with model and instance fixed effects,",
        f"{mixed.instance_id.nunique()} instances with mixed outcomes, {len(mixed)} runs):",
        f"  coef of log relative steps = {b:.3f} (SE {se:.3f}); odds ratio per doubling of steps = {np.exp(b * np.log(2)):.2f}",
    ]
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    meta, df = collect(sys.argv[1])
    inst = context_demand(df)
    meta.to_csv(OUT / "submissions.csv", index=False)
    df.to_csv(OUT / "per_instance.csv", index=False)
    inst.to_csv(OUT / "context_demand.csv")
    report = association_checks(df, inst)
    (OUT / "stage1_results.txt").write_text(report)
    print(f"{meta.has_details.sum()} of {len(meta)} submissions have per-instance details; {inst.shape[0]} instances")
    print(report)


if __name__ == "__main__":
    main()
