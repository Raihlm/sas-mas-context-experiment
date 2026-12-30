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

2. Per-instance status of a run (what ran, how it ended, whether it was evaluated and resolved):
    python -m src.evaluate status results/runs/screening/gemini-3.1-flash-lite

   Writes <run>/progress.csv and <run>/<instance_id>/result.json for every instance, and lists the
   instances of the run's instance file that have not run yet. With --local, the score per instance
   comes from the harness's own report.json: resolved, and FAIL_TO_PASS / PASS_TO_PASS passed / total.

3. Screening table across all evaluated runs under a folder:
    python -m src.evaluate table results/runs/screening

   Writes <folder>/screening_table.csv: resolved rate on the screening set, eligibility
   (10-45 %), tokens per instance (median, p90 = candidate budget B), cost per resolved issue.
"""
from __future__ import annotations

import argparse
import json
import os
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


def default_run_id(run_dir: Path) -> str:
    return f"{run_dir.parent.name}-{run_dir.name}"


HARNESS_IMAGE = "sas-mas-harness:swebench-4.1.0"


def harness_in_container() -> bool:
    # The harness does not run correctly on Windows (see docker/harness/Dockerfile); use Linux there.
    return sys.platform == "win32" or os.environ.get("HARNESS_IN_DOCKER") == "1"


def ensure_harness_image() -> None:
    have = subprocess.run(["docker", "image", "inspect", HARNESS_IMAGE], capture_output=True).returncode == 0
    if not have:
        print(f"Building {HARNESS_IMAGE} (first time only, about a minute)")
        subprocess.run(["docker", "build", "-t", HARNESS_IMAGE, str(Path(__file__).parent.parent / "docker" / "harness")],
                       check=True)


def harness_local(preds: Path, run_id: str, eval_dir: Path, instance_ids: list[str] | None = None) -> None:
    # Run from eval_dir so the harness's logs/ folder stays inside the run. cache_level "instance"
    # keeps the instance images, which the other screening models reuse.
    args = ["--dataset_name", "princeton-nlp/SWE-bench_Verified", "--split", SPLIT,
            "--run_id", run_id, "--namespace", "swebench", "--cache_level", "instance",
            "--max_workers", "1", "--report_dir", "."]
    if instance_ids:
        args += ["--instance_ids", *instance_ids]
    # The harness skips instances that already have a report.json for this run_id.
    if not harness_in_container():
        cmd = [sys.executable, "-m", "swebench.harness.run_evaluation",
               "--predictions_path", str(preds.resolve()), *args]
        subprocess.run(cmd, check=True, cwd=eval_dir)
        return
    ensure_harness_image()
    root = Path.cwd().resolve()
    try:
        rel_eval = eval_dir.resolve().relative_to(root).as_posix()
        rel_preds = preds.resolve().relative_to(root).as_posix()
    except ValueError:
        sys.exit(f"Run the evaluation from the repository root; {eval_dir} must be inside {root}")
    cmd = ["docker", "run", "--rm",
           "-v", "/var/run/docker.sock:/var/run/docker.sock",   # harness drives the host's Docker
           "-v", f"{root}:/work",                               # logs and reports land in the run folder
           "-v", "sas-mas-hf-cache:/root/.cache/huggingface",   # keep the dataset download between calls
           "-w", f"/work/{rel_eval}",
           HARNESS_IMAGE, "python", "-m", "swebench.harness.run_evaluation",
           "--predictions_path", f"/work/{rel_preds}", *args]
    subprocess.run(cmd, check=True)


def instance_report(run_dir: Path, run_id: str, model: str, iid: str) -> Path:
    return (run_dir / "eval" / "logs" / "run_evaluation" / run_id / model.replace("/", "__") / iid / "report.json")


def instance_eval(run_dir: Path, run_id: str, row: dict) -> dict:
    """Evaluation result of one instance from the local harness's per-instance report.json."""
    from src.run import FINAL_STATUSES

    iid = row["instance_id"]
    if row.get("exit_status") not in FINAL_STATUSES:
        # Ended on an infrastructure error (rate limit, API, Docker): not an outcome of the agent.
        # run.py reruns it; it must not be counted as unresolved.
        return {"eval_state": "needs_rerun", "resolved": None}
    if str(row.get("patch_nonempty")).lower() in ("false", "0"):
        return {"eval_state": "empty_patch", "resolved": False}
    path = instance_report(run_dir, run_id, row["model"], iid)
    if not path.exists():
        return {"eval_state": "not_evaluated", "resolved": None}
    rep = json.loads(path.read_text())[iid]
    out = {"eval_state": "resolved" if rep.get("resolved") else "unresolved",
           "resolved": bool(rep.get("resolved")),
           "patch_applied": rep.get("patch_successfully_applied"),
           "report": str(path.relative_to(run_dir))}
    tests = rep.get("tests_status", {})
    for key, name in (("FAIL_TO_PASS", "f2p"), ("PASS_TO_PASS", "p2p")):
        t = tests.get(key, {})
        passed, failed = len(t.get("success", [])), len(t.get("failure", []))
        out[f"{name}_passed"], out[f"{name}_total"] = passed, passed + failed
    if not rep.get("patch_successfully_applied"):
        out["eval_state"] = "patch_failed_to_apply"
    return out


def write_result(run_dir: Path, row: dict, ev: dict) -> dict:
    res = {"instance_id": row["instance_id"], "run": {k: row[k] for k in row if k != "instance_id"},
           "evaluation": ev}
    folder = run_dir / row["instance_id"]
    folder.mkdir(exist_ok=True)
    (folder / "result.json").write_text(json.dumps(res, indent=2, default=str))
    return res


def evaluate_one(run_dir: Path, row: dict, run_id: str | None = None) -> dict:
    """Evaluate one finished instance right away (used by run.py --eval-after) and write its result.json."""
    run_id = run_id or default_run_id(run_dir)
    (run_dir / "eval").mkdir(exist_ok=True)
    if row.get("patch_nonempty"):
        harness_local(run_dir / "preds.json", run_id, run_dir / "eval", [row["instance_id"]])
    ev = instance_eval(run_dir, run_id, {**row, "patch_nonempty": row.get("patch_nonempty")})
    write_result(run_dir, row, ev)
    return ev


def score_text(ev: dict) -> str:
    if "f2p_total" not in ev:
        return ""
    return f"F2P {ev['f2p_passed']}/{ev['f2p_total']}  P2P {ev['p2p_passed']}/{ev['p2p_total']}"


def status(run_dir: Path, run_id: str | None = None) -> pd.DataFrame:
    run_id = run_id or default_run_id(run_dir)
    df = last_rows(run_dir / "summary.csv").reset_index()
    rows = []
    for row in df.to_dict("records"):
        ev = instance_eval(run_dir, run_id, row)
        write_result(run_dir, row, ev)
        rows.append({"instance_id": row["instance_id"], "exit_status": row["exit_status"],
                     "api_calls": row["api_calls"], "tokens_total": row["tokens_total"],
                     "eval_state": ev["eval_state"], "score": score_text(ev),
                     "result": f"{row['instance_id']}/result.json"})
    out = pd.DataFrame(rows)
    # instances of this run's instance file that have not run yet
    args_file = run_dir / "run_args.json"
    if args_file.exists():
        ids_file = Path(json.loads(args_file.read_text()).get("instances", ""))
        if ids_file.is_file():
            ids = json.loads(ids_file.read_text())
            ids = ids.get("instance_ids", ids) if isinstance(ids, dict) else ids
            missing = [i for i in ids if i not in set(out.instance_id)]
            out = pd.concat([out, pd.DataFrame({"instance_id": missing, "exit_status": "not_run",
                                                "eval_state": ""})], ignore_index=True)
    for col in ("api_calls", "tokens_total"):
        out[col] = out[col].astype("Int64")
    out.to_csv(run_dir / "progress.csv", index=False)
    print(out.astype(object).where(out.notna(), "").to_string(index=False))
    counts = out.eval_state.replace("", "not_run").value_counts().to_dict()
    print("\n" + ", ".join(f"{k}: {v}" for k, v in counts.items()))
    return out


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
    run_id = run_id or default_run_id(run_dir)
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(exist_ok=True)
    if local:
        # The harness itself skips instances already evaluated under this run_id.
        harness_local(run_dir / "preds.json", run_id, eval_dir)
        st = status(run_dir, run_id)
        df = last_rows(run_dir / "summary.csv")
        state = st.set_index("instance_id").eval_state
        df["resolved"] = [state.get(i) == "resolved" for i in df.index]
        df["eval_state"] = [state.get(i) for i in df.index]
        df.to_csv(eval_dir / "per_instance.csv")
        print(rate_line(run_dir.name, df))
        return df
    report = find_report(eval_dir, run_id)
    if report is None or resubmit:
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


PENDING = ("needs_rerun", "not_evaluated")


def rate_line(name: str, df: pd.DataFrame) -> str:
    done = df[~df.eval_state.isin(PENDING)]
    r = int(done.resolved.fillna(False).astype(bool).sum())
    line = f"{name}: resolved {r}/{len(done)} finished" + (f" = {r / len(done):.0%}" if len(done) else "")
    pending = df.eval_state[df.eval_state.isin(PENDING)]
    if len(pending):
        line += (f"   ({len(pending)} still to run or score: "
                 + ", ".join(f"{k} {v}" for k, v in pending.value_counts().items())
                 + "; the rate is not final)")
    return line


def table(folder: Path) -> pd.DataFrame:
    rows = []
    for per_instance in sorted(folder.glob("*/eval/per_instance.csv")):
        all_rows = pd.read_csv(per_instance)
        if "eval_state" not in all_rows:
            all_rows["eval_state"] = "scored"
        # Infrastructure failures and unscored runs are not outcomes: leave them out of every statistic.
        df = all_rows[~all_rows.eval_state.isin(PENDING)]
        n, r = len(df), int(df.resolved.fillna(False).astype(bool).sum())
        rate = r / n if n else float("nan")
        complete = n == len(all_rows)
        rows.append({
            "run": per_instance.parent.parent.name,
            "model": all_rows.model.iloc[0],
            "n_instances": len(all_rows),
            "n_finished": n,
            "needs_rerun": int((all_rows.eval_state == "needs_rerun").sum()),
            "not_evaluated": int((all_rows.eval_state == "not_evaluated").sum()),
            "resolved": r,
            "resolved_rate": round(rate, 3),
            "eligible_10_45": (ELIGIBLE[0] <= rate <= ELIGIBLE[1]) if complete else "incomplete",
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
    st = sub.add_parser("status", help="per-instance progress and scores of one run folder")
    st.add_argument("run_dir", type=Path)
    st.add_argument("--run-id")
    t = sub.add_parser("table", help="screening table across evaluated runs")
    t.add_argument("folder", type=Path)
    args = ap.parse_args()
    if args.cmd == "run":
        evaluate_run(args.run_dir, args.run_id, args.resubmit, args.local)
    elif args.cmd == "status":
        status(args.run_dir, args.run_id)
    else:
        table(args.folder)


if __name__ == "__main__":
    main()
