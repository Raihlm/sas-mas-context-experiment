"""Find where an instance has been run, how each run ended, and how it was scored.

    python -m src.where django__django-10554
    python -m src.where django__django-10554 astropy__astropy-14995
    python -m src.where 10554                    # part of an ID also works

Searches every summary.csv under results/runs (or --root). For each run folder that holds the
instance it prints the model, exit status, calls, tokens, the evaluation state and score, and the
paths of the trajectory, result.json and the harness's report and test log. It also says whether
the instance belongs to the screening set or the experiment sample.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.evaluate import default_run_id, instance_eval, instance_report, score_text
from src.run import FINAL_STATUSES

SETS = {"screening set (Stage 0)": Path("data/screening_20.json"),
        "experiment sample (Stage 2)": Path("data/sample_100.json")}


def load_ids(path: Path) -> list[str]:
    if not path.is_file():
        return []
    data = json.loads(path.read_text())
    return data.get("instance_ids", []) if isinstance(data, dict) else data


def last_rows(summary: Path) -> dict[str, dict]:
    # a later row for the same instance (a rerun after an infrastructure failure) replaces the earlier one
    with summary.open(newline="") as f:
        return {r["instance_id"]: r for r in csv.DictReader(f)}


def find(query: str, root: Path) -> list[tuple[Path, dict]]:
    hits = []
    for summary in sorted(root.rglob("summary.csv")):
        for iid, row in last_rows(summary).items():
            if query in iid:
                hits.append((summary.parent, row))
    return hits


def show(query: str, root: Path) -> None:
    print(f"\n=== {query} ===")
    sets = [name for name, path in SETS.items() if any(query in i for i in load_ids(path))]
    print("in: " + (", ".join(sets) if sets else "neither the screening set nor the experiment sample"))
    hits = find(query, root)
    if not hits:
        print(f"not run yet in any folder under {root}")
        return
    for run_dir, row in hits:
        iid = row["instance_id"]
        run_id = default_run_id(run_dir)
        ev = instance_eval(run_dir, run_id, row)
        print(f"\n  run folder : {run_dir}")
        print(f"  instance   : {iid}")
        print(f"  model      : {row['model']}   condition: {row['condition']}")
        print(f"  run        : {row['exit_status']}, {row['api_calls']} calls, {int(row['tokens_total']):,} tokens, "
              f"patch {'yes' if row['patch_nonempty'] == 'True' else 'empty'}"
              + ("" if row["exit_status"] in FINAL_STATUSES else "   <- infrastructure failure, rerun next time"))
        print(f"  evaluation : {ev['eval_state']} {score_text(ev)}")
        paths = {
            "trajectory": run_dir / iid / f"{iid}.traj.json",
            "result.json": run_dir / iid / "result.json",
            "harness report": instance_report(run_dir, run_id, row["model"], iid),
        }
        paths["test log"] = paths["harness report"].with_name("test_output.txt")
        for name, p in paths.items():
            print(f"  {name:<15}: {p}{'' if p.exists() else '   (not there)'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instances", nargs="+", help="instance IDs, or part of one")
    ap.add_argument("--root", type=Path, default=Path("results/runs"))
    args = ap.parse_args()
    for q in args.instances:
        show(q, args.root)


if __name__ == "__main__":
    main()
