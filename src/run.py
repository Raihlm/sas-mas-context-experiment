"""Run one condition on a list of SWE-bench Verified instances.

Stage 0 (model screening), one run per candidate model:
    python -m src.run --condition sas --instances data/screening_20.json \
        --model openrouter/openai/gpt-oss-120b --out results/runs/screening/gpt-oss-120b

Outputs in --out:
    <instance_id>/<instance_id>.traj.json   full trajectory (mini-SWE-agent format + token_stats)
    preds.json                              patches, input for SWE-bench evaluation
    summary.csv                             one row per instance: exit status, calls, tokens, cost, time

Free and local models (screening without spending):
    python -m src.run --condition sas --instances data/screening_20.json --free \
        --model gemini/gemini-3.1-flash-lite --out results/runs/screening/gemini-3.1-flash-lite
    python -m src.run --condition sas --instances data/screening_20.json --free \
        --model ollama_chat/qwen3.5 --model-kwargs '{"num_ctx": 32768}' --out results/runs/screening/qwen3.5-local

Uses mini-SWE-agent's SWE-bench setup unchanged (prompts, Docker images, bash-only tool) so results
are comparable with the public Bash Only leaderboard. Requires Docker and an API key for the model
(e.g. OPENROUTER_API_KEY). Only the SAS condition exists so far; MAS and masking come next.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import subprocess
import threading
import time
from pathlib import Path

from minisweagent.config import builtin_config_dir, get_config_from_spec
from minisweagent.models import get_model
from minisweagent.run.benchmarks.swebench import (get_sb_environment, get_swebench_docker_image_name,
                                                  update_preds_file)
from minisweagent.utils.serialize import recursive_merge

from src.budget import BudgetedAgent

ROOT = Path(__file__).resolve().parents[1]
SWEBENCH_CONFIG = builtin_config_dir / "benchmarks" / "swebench.yaml"
SUMMARY_FIELDS = [
    "instance_id", "condition", "model", "exit_status", "patch_nonempty", "api_calls",
    "tokens_in", "tokens_out", "tokens_total", "peak_prompt_tokens", "calls_without_usage",
    "cost", "wall_seconds",
]
_LOCK = threading.Lock()


def load_instances(ids_file: Path, local: str | None) -> list[dict]:
    ids = json.loads(ids_file.read_text())["instance_ids"]
    if local:
        import pandas as pd

        p = Path(local)
        df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_json(p, lines=True)
        rows = df.to_dict("records")
    else:
        from datasets import load_dataset

        rows = list(load_dataset("princeton-nlp/SWE-bench_Verified", split="test"))
    by_id = {r["instance_id"]: r for r in rows}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} instance IDs not found in the dataset, e.g. {missing[:3]}")
    return [by_id[i] for i in ids]


def build_config(args) -> dict:
    model_kwargs = {"temperature": args.temperature, **json.loads(args.model_kwargs)}
    overrides = {
        "model": {"model_name": args.model, "model_kwargs": model_kwargs},
        "agent": {"step_limit": args.step_limit, "cost_limit": args.cost_limit},
    }
    if args.free:
        # Free or local models have no price in LiteLLM's registry; mini-SWE-agent would stop with an error.
        # Cost is computed later from token counts and the price list instead. cost_limit 0 = no cost stop.
        overrides["model"]["cost_tracking"] = "ignore_errors"
        overrides["agent"]["cost_limit"] = 0
    # mini-SWE-agent starts each container with a 120 s timeout that also covers an implicit image pull.
    # SWE-bench images are several GB, so a first-time pull exceeds it. Images are pre-pulled in main();
    # this longer limit is only a fallback.
    overrides["environment"] = {"pull_timeout": args.pull_timeout}
    return recursive_merge(get_config_from_spec(str(SWEBENCH_CONFIG)), overrides)


def append_summary(path: Path, row: dict) -> None:
    with _LOCK:
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)


# Exit statuses that are a real outcome of the agent. Anything else (RateLimitError after all retries,
# APIConnectionError, Docker errors, Ctrl+C, ...) is an infrastructure failure: the instance is run
# again from scratch next time, and analysis keeps the last row per instance.
FINAL_STATUSES = {"Submitted", "LimitsExceeded", "TokenBudgetExceeded", "RepeatedFormatError",
                  "TimeExceeded", "ContextWindowExceededError"}


def prepull_images(instances: list[dict]) -> None:
    """Pull each instance's SWE-bench image before running, so download time is not counted as run time."""
    for n, inst in enumerate(instances, 1):
        image = get_swebench_docker_image_name(inst)
        have = subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode == 0
        if have:
            continue
        print(f"[{n}/{len(instances)}] pulling {image} (first time only, can take several minutes)")
        subprocess.run(["docker", "pull", image], check=True)


def remove_container(env) -> None:
    """Remove the instance's container now.

    mini-SWE-agent's own cleanup runs a bash one-liner (`... >/dev/null 2>&1 &`) through the system shell.
    On Windows that shell is cmd.exe, the command fails ("The system cannot find the path specified"),
    and the container keeps running until its 2 h sleep ends. Remove it directly instead.
    """
    cid = getattr(env, "container_id", None)
    if not cid:
        return
    subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
    env.container_id = None  # so mini-SWE-agent's __del__ cleanup does nothing


def run_instance(instance: dict, config: dict, args, out: Path) -> dict:
    iid = instance["instance_id"]
    model = get_model(config=config.get("model", {}))
    agent, env, exit_status, patch, extra = None, None, None, "", {}
    start = time.time()
    try:
        env = get_sb_environment(config, instance)
        agent = BudgetedAgent(model, env, token_budget=args.token_budget,
                              min_call_interval=60 / args.rpm if args.rpm else 0.0, input_tpm=args.tpm,
                              **config.get("agent", {}))
        info = agent.run(instance["problem_statement"])
        exit_status, patch = info.get("exit_status"), info.get("submission") or ""
    except Exception as e:  # keep going with the other instances, record why this one failed
        exit_status, extra = type(e).__name__, {"exception_str": str(e)}
    finally:
        wall = round(time.time() - start, 1)
        if agent is not None:
            agent.save(out / iid / f"{iid}.traj.json",
                       {"info": {"exit_status": exit_status, "submission": patch, "condition": args.condition, **extra},
                        "instance_id": iid})
        update_preds_file(out / "preds.json", iid, args.model, patch)
        remove_container(env)
    stats = agent.token_stats() if agent else {}
    row = {
        "instance_id": iid, "condition": args.condition, "model": args.model, "exit_status": exit_status,
        "patch_nonempty": bool(patch.strip()), "api_calls": agent.n_calls if agent else 0,
        "tokens_in": stats.get("tokens_in", 0), "tokens_out": stats.get("tokens_out", 0),
        "tokens_total": stats.get("tokens_total", 0), "peak_prompt_tokens": stats.get("peak_prompt_tokens", 0),
        "calls_without_usage": stats.get("calls_without_usage", 0),
        "cost": round(agent.cost, 6) if agent else 0.0, "wall_seconds": wall,
    }
    append_summary(out / "summary.csv", row)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", choices=["sas"], default="sas")
    ap.add_argument("--instances", type=Path, required=True, help="JSON file with an instance_ids list")
    ap.add_argument("--model", required=True, help="LiteLLM model name, e.g. openrouter/openai/gpt-oss-120b")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--token-budget", type=int, default=0, help="B in tokens; 0 = no budget (screening)")
    ap.add_argument("--step-limit", type=int, default=250, help="mini-SWE-agent default is 250")
    ap.add_argument("--cost-limit", type=float, default=3.0, help="USD per instance, safety stop")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=1, help="keep 1 on free tiers to respect rate limits")
    ap.add_argument("--free", action="store_true",
                    help="free/local model: skip LiteLLM price lookup and the cost stop")
    ap.add_argument("--model-kwargs", default="{}",
                    help='extra JSON passed to the API, e.g. \'{"num_ctx": 32768}\' for Ollama')
    ap.add_argument("--local", help="local .parquet/.jsonl copy of Verified")
    ap.add_argument("--redo", action="store_true", help="rerun instances already in summary.csv")
    ap.add_argument("--limit", type=int, default=0, help="only the first N instances (smoke test)")
    ap.add_argument("--max-new", type=int, default=0,
                    help="run at most N not-yet-done instances, then stop (split a run over several days)")
    ap.add_argument("--rpm", type=float, default=0,
                    help="max model calls per minute, e.g. 14 for a 15 RPM free tier (0 = no pacing)")
    ap.add_argument("--tpm", type=int, default=0,
                    help="max input tokens per minute, e.g. 240000 for a 250k TPM free tier (0 = no pacing)")
    ap.add_argument("--eval-after", action="store_true",
                    help="evaluate each instance with the local SWE-bench harness right after it runs")
    ap.add_argument("--no-pull", action="store_true", help="skip pre-pulling Docker images")
    ap.add_argument("--pull-timeout", type=int, default=1800, help="seconds allowed to start a container")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    instances = load_instances(args.instances, args.local)
    if args.limit:
        instances = instances[: args.limit]
    done = set()
    if (args.out / "summary.csv").exists() and not args.redo:
        with (args.out / "summary.csv").open() as f:
            # Only real agent outcomes count as done (see FINAL_STATUSES); infrastructure failures are retried.
            done = {r["instance_id"] for r in csv.DictReader(f) if r["exit_status"] in FINAL_STATUSES}
    todo = [i for i in instances if i["instance_id"] not in done]
    if args.max_new:
        todo = todo[: args.max_new]
    print(f"{len(todo)} to run, {len(done)} already done -> {args.out}")
    (args.out / "run_args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    if todo and not args.no_pull:
        prepull_images(todo)
    config = build_config(args)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(lambda inst: run_instance(inst, config, args, args.out), todo):
            line = (f"{row['instance_id']:45s} {str(row['exit_status']):22s} calls={row['api_calls']:3d} "
                    f"tokens={row['tokens_total']:>8,} cost=${row['cost']:.4f}")
            if args.eval_after and row["exit_status"] in FINAL_STATUSES:
                from src.evaluate import evaluate_one, score_text
                try:
                    ev = evaluate_one(args.out, row)
                    line += f"  -> {ev['eval_state']} {score_text(ev)}"
                except Exception as e:  # an evaluation failure must not stop the agent runs
                    line += f"  -> evaluation failed ({type(e).__name__}); run kept, scored later"
            print(line)
    if args.eval_after:
        # Also evaluate instances that finished in earlier sessions but were never scored
        # (the harness skips those already evaluated), then print the per-instance status table.
        from src.evaluate import evaluate_run
        print("\nEvaluating any finished instance not yet scored, then the status of the whole run:")
        try:
            evaluate_run(args.out, None, False, local=True)
        except Exception as e:
            print(f"Evaluation failed ({type(e).__name__}: {e}). Runs are saved; see "
                  f"{args.out / 'eval' / 'logs'} and rerun: python -m src.evaluate run {args.out} --local")


if __name__ == "__main__":
    main()
