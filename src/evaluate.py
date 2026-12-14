"""Evaluate run outputs with the SWE-bench harness and summarise screening.

A patch only counts as resolved when the instance's FAIL_TO_PASS and PASS_TO_PASS tests all pass.
Two ways to run those tests:
  --local  official harness (swebench 4.1.0) in local Docker. Reuses the instance images already
           pulled for the agent runs (docker.io/swebench/sweb.eval.x86_64.*), no account needed.
  default  sb-cli: SWE-bench's cloud harness. Needs a SWEBENCH_API_KEY (see below).

Local evaluation (recommended while sb-cli key generation fails):
    python -m src.evaluate run results/runs/screening/gemini-3.1-flash-lite --local

Setup (once):
    sb-cli gen-api-key you@example.com        # key is printed, verification code arrives by email
    set SWEBENCH_API_KEY=...                  # PowerShell: $env:SWEBENCH_API_KEY="..."
    sb-cli verify-api-key CODE
    sb-cli get-quotas                         # check swe-bench_verified / test quota first

1. Evaluate one run (submits preds.json, waits, saves the report, merges it with summary.csv):
    python -m src.evaluate run results/runs/screening/gemini-3.1-flash-lite

   Outputs in <run>/eval/:
    swe-bench_verified__test__<run_id>.json   report from sb-cli
    per_instance.csv                          summary.csv (last row per instance) + resolved

2. Screening table across all evaluated runs under a folder:
    python -m src.evaluate table results/runs/screening

   Writes <folder>/screening_table.csv: resolved rate on the screening set, eligibility
   (10-45 %), tokens per instance (median, p90 = candidate budget B), cost per resolved issue.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

SUBSET, SPLIT = "swe-bench_verified", "test"
ELIGIBLE = (0.10, 0.45)


def sb_cli(*args: str) -> None:
    # Call sb-cli through the current Python so it works the same on Windows, macOS and Linux.
    cmd = [sys.executable, "-c", "import sys, sb_cli; sys.argv[0] = 'sb-cli'; sb_cli.main()", *args]
    subprocess.run(cmd, check=True)


def harness_local(preds: Path, run_id: str, eval_dir: Path) -> None:
    # Run from eval_dir so the harness's logs/ folder stays inside the run. cache_level "instance"
    # keeps the instance images, which the other screening models reuse.
    cmd = [sys.executable, "-m", "swebench.harness.run_evaluation",
           "--dataset_name", "princeton-nlp/SWE-bench_Verified", "--split", SPLIT,
           "--predictions_path", str(preds.resolve()), "--run_id", run_id,
           "--namespace", "swebench", "--cache_level", "instance",
           "--max_workers", "1", "--report_dir", "."]
    subprocess.run(cmd, check=True, cwd=eval_dir)


def find_report(eval_dir: Path, run_id: str) -> Path | None:
    # local harness: <model with / -> __>.<run_id>.json ; sb-cli: swe-bench_verified__test__<run_id>.json
    local = sorted(eval_dir.glob(f"*.{run_id}.json"))
    if local:
        return local[-1]
    hits = sorted(eval_dir.glob(f"{SUBSET}__{SPLIT}__{run_id}*.json"))
    hits = [h for h in hits if not h.name.endswith(".response.json")]
    return hits[-1] if hits else None


def resolved_ids(report_path: Path) -> set[str]:
    report = json.loads(report_path.read_text())
    if "resolved_ids" not in report:
        sys.exit(f"{report_path} has no 'resolved_ids'. Keys: {sorted(report)}")
    return set(report["resolved_ids"])


def last_rows(summary_csv: Path) -> pd.DataFrame:
    # run.py retries setup failures by appending a new row; the last row per instance is the real run.
    return pd.read_csv(summary_csv).drop_duplicates("instance_id", keep="last").set_index("instance_id")


def evaluate_run(run_dir: Path, run_id: str | None, resubmit: bool, local: bool = False) -> pd.DataFrame:
    run_id = run_id or f"{run_dir.parent.name}-{run_dir.name}"
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(exist_ok=True)
    report = find_report(eval_dir, run_id)
    if (report is None or resubmit) and local:
        harness_local(run_dir / "preds.json", run_id, eval_dir)
        report = find_report(eval_dir, run_id)
        if report is None:
            sys.exit(f"Harness finished but no report was found in {eval_dir}")
    elif report is None or resubmit:
        sb_cli("submit", SUBSET, SPLIT, "--predictions_path", str(run_dir / "preds.json"),
               "--run_id", run_id, "--output_dir", str(eval_dir))
        report = find_report(eval_dir, run_id)
        if report is None:
            sys.exit(f"sb-cli finished but no report was found in {eval_dir}")
    ok = resolved_ids(report)
    df = last_rows(run_dir / "summary.csv")
    df["resolved"] = [iid in ok for iid in df.index]
    df.to_csv(eval_dir / "per_instance.csv")
    n, r = len(df), int(df.resolved.sum())
    print(f"{run_dir.name}: resolved {r}/{n} = {r / n:.0%}  (report: {report.name})")
    print(df.exit_status.value_counts().to_string())
    return df


def table(folder: Path) -> pd.DataFrame:
    rows = []
    for per_instance in sorted(folder.glob("*/eval/per_instance.csv")):
        df = pd.read_csv(per_instance)
        n, r = len(df), int(df.resolved.sum())
        rate = r / n
        rows.append({
            "run": per_instance.parent.parent.name,
            "model": df.model.iloc[0],
            "n": n,
            "resolved": r,
            "resolved_rate": round(rate, 3),
            "eligible_10_45": ELIGIBLE[0] <= rate <= ELIGIBLE[1],
            "submitted": int((df.exit_status == "Submitted").sum()),
            "empty_patch": int((~df.patch_nonempty.astype(bool)).sum()),
            "calls_median": df.api_calls.median(),
            "tokens_median": int(df.tokens_total.median()),
            "tokens_p90": int(df.tokens_total.quantile(0.9)),
            "peak_prompt_median": int(df.peak_prompt_tokens.median()),
            # cost = price LiteLLM would charge on the paid tier; free tier runs are billed 0
            "cost_total_paid_tier": round(df.cost.sum(), 4),
            "cost_per_resolved": round(df.cost.sum() / r, 4) if r else None,
            "wall_minutes_total": round(df.wall_seconds.sum() / 60, 1),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        sys.exit(f"No */eval/per_instance.csv under {folder}; run `python -m src.evaluate run <run_dir>` first")
    out.to_csv(folder / "screening_table.csv", index=False)
    print(out.to_string(index=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="evaluate one run folder with sb-cli")
    r.add_argument("run_dir", type=Path)
    r.add_argument("--run-id", help="sb-cli run id (default: <parent>-<folder>, e.g. screening-gemini-3.1-flash-lite)")
    r.add_argument("--resubmit", action="store_true", help="evaluate again even if a report exists")
    r.add_argument("--local", action="store_true", help="run the official harness in local Docker instead of sb-cli")
    t = sub.add_parser("table", help="screening table across evaluated runs")
    t.add_argument("folder", type=Path)
    args = ap.parse_args()
    if args.cmd == "run":
        evaluate_run(args.run_dir, args.run_id, args.resubmit, args.local)
    else:
        table(args.folder)


if __name__ == "__main__":
    main()
