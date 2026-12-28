# sas-mas-context

Code for *Context or Coordination? Disentangling Single- and Multi-Agent LLM Performance in Repository-Level Issue Resolution under Low-Cost Settings*.

The experiment compares three conditions on the same SWE-bench Verified issues, with the same model, tools, and token budget:

| Condition | What it is |
|---|---|
| SAS | One mini-SWE-agent loop; its context grows over the run |
| MAS | Explorer (read-only) writes a hand-off, then an editor starts fresh and fixes the bug |
| SAS + masking | SAS, but tool outputs older than the last 10 steps are replaced by a placeholder |

## Status

| Step | Script | Status |
|---|---|---|
| 1. EDA of SWE-bench Verified | `python -m src.dataset eda` | Ready, run it |
| 2. Draw screening (20) and experiment (100) samples | `python -m src.dataset sample` | Ready, run it |
| 3. Stage 1: context demand from public trajectories | `python -m src.stage1 path/to/experiments` | Done (preliminary, steps not tokens) |
| 4. Stage 0: model screening (SAS on 20 issues) | `python -m src.run --condition sas ...` | Code ready, run it |
| 5. Stage 2: three conditions | `src/conditions/*.py`, `src/run.py` | Later |
| 6. Evaluation | `eval/evaluate.sh` | Later |
| 7. Analysis RQ1–RQ3 | `analysis/` | Later |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Step 1 and 2: EDA and sampling

```bash
python -m src.dataset eda       # downloads Verified from HuggingFace, writes results/eda/report.md + charts
python -m src.dataset sample    # writes data/screening_20.json and data/sample_100.json
```

Options:

- `--n 50` draws a smaller experiment sample (floor of 50, see Methodology Section A).
- `--local path/to/verified.parquet` uses a local copy if HuggingFace is slow or blocked.

The seed (`20261213`) is fixed in `src/dataset.py`. Do not change it after the samples are drawn: the instance IDs in `data/` are what the paper reports.

### How the samples are drawn

1. 20 screening instances are drawn first, stratified by difficulty (8 easy, 10 medium, 2 hard). They are only used to choose the model and are excluded from the experiment.
2. 100 experiment instances are drawn from the remaining 480, stratified in proportion to the full Verified set (39 easy, 52 medium, 9 hard). The labels "1-4 hours" and ">4 hours" are merged into "hard".
3. `sample` prints a table comparing the sample with Verified, as a check that the sample is representative.

## Step 4: model screening (Stage 0)

Needs Docker running. Candidates are in `configs/model.yaml`; screening starts with free and local models.

```bash
# Gemini free tier: put GEMINI_API_KEY in your environment (key from Google AI Studio)
# 1. smoke test on one instance first
python -m src.run --condition sas --instances data/screening_20.json --free --limit 1 \
    --model gemini/gemini-3.1-flash-lite --out results/runs/screening/gemini-3.1-flash-lite
# 2. then all 20 (instances already done are skipped)
python -m src.run --condition sas --instances data/screening_20.json --free \
    --model gemini/gemini-3.1-flash-lite --out results/runs/screening/gemini-3.1-flash-lite

# Local Qwen through Ollama (Ollama must be running); raise the context window or the agent breaks
python -m src.run --condition sas --instances data/screening_20.json --free --limit 1 \
    --model ollama_chat/qwen3.5 --model-kwargs '{"num_ctx": 32768}' --out results/runs/screening/qwen3.5-local
```

`--free` turns off LiteLLM's price lookup (it does not know free or local models and would stop the run);
cost is computed afterwards from the token counts. Keep `--workers 1` on free tiers.

Each run writes a trajectory per instance, `preds.json` (patches for evaluation), and `summary.csv`
with exit status, model calls, input and output tokens, peak context, cost, and time. Rerunning the same
command skips instances already in `summary.csv`, so an interrupted run can be resumed.

Screening uses no token budget (`--token-budget 0`): its job is to measure how many tokens the model needs,
which then sets B as the 90th percentile of tokens_total.

Offline test of the budget logic (no API, no Docker): `python -m pytest tests/test_budget.py -q`

## Repository layout

```
configs/      model.yaml, budget.yaml, prompts/  (frozen after Stage 0)
data/         screening_20.json, sample_100.json, stage1/
src/          dataset.py, stage1.py, run.py, budget.py, llm.py, metrics.py, conditions/
eval/         evaluate.sh (sb-cli or local harness)
analysis/     notebooks and rq1.py, rq2.py, rq3.py
results/      eda/, runs/<condition>/<instance_id>.traj.json
tests/        make_fake_verified.py (fake data to test code offline)
```

## Testing without internet

```bash
python tests/make_fake_verified.py
python -m src.dataset eda --local tests/fake_verified.jsonl
```

The fake data has the same columns and difficulty counts as Verified but random values. Delete `results/eda` and `data/*.json` afterwards so fake outputs are never mixed with real ones.

### Step 5: evaluate and compare screening runs

A patch counts as resolved only when all FAIL_TO_PASS and PASS_TO_PASS tests pass.

Local (official harness, swebench 4.1.0, reuses the Docker images pulled for the runs, no account).
On Windows the harness runs inside a small Linux container (`docker/harness/Dockerfile`, built on first
use) that drives the host's Docker, because natively it fails on the Unix-only `resource` module and
writes `eval.sh` / `patch.diff` with Windows line endings. Run it from the repository root:

```bash
python -m src.evaluate run results/runs/screening/gemini-3.1-flash-lite --local
```

Or on SWE-bench's servers through sb-cli (free API key, per-account quota):

```bash
sb-cli gen-api-key you@example.com      # then set SWEBENCH_API_KEY and verify with the emailed code
sb-cli verify-api-key CODE
sb-cli get-quotas                       # check swe-bench_verified / test before submitting

python -m src.evaluate run results/runs/screening/gemini-3.1-flash-lite
python -m src.evaluate table results/runs/screening      # -> results/runs/screening/screening_table.csv
```

A model is eligible when its resolved rate on the 20 screening instances is between 10 % and 45 %.
`tokens_p90` of the chosen model is the candidate token budget B.

### Free tiers: pacing and splitting a run over days

```bash
# stay under 15 requests/minute and 250k input tokens/minute, run at most 10 new instances today
python -m src.run --condition sas --instances data/screening_20.json --free --rpm 14 --tpm 240000 --max-new 10 \
    --model gemini/gemini-3.1-flash-lite --out results/runs/screening/gemini-3.1-flash-lite
```

Run the same command again the next day: finished instances are skipped. Only real agent outcomes
(`Submitted`, `LimitsExceeded`, `TokenBudgetExceeded`, `RepeatedFormatError`, `TimeExceeded`,
`ContextWindowExceededError`) count as finished; an instance that ended on an API or Docker error
(for example `RateLimitError` after all retries) or was stopped with Ctrl+C is run again from scratch.

### Per-instance progress and scores

```bash
# run, and score each instance with the local harness right after it finishes
python -m src.run --condition sas --instances data/screening_20.json --free --rpm 14 --max-new 10 --eval-after \
    --model gemini/gemini-3.1-flash-lite --out results/runs/screening/gemini-3.1-flash-lite

# at any time: what ran, how it ended, whether it was scored, and the score
python -m src.evaluate status results/runs/screening/gemini-3.1-flash-lite
```

Each instance folder gets a `result.json` (run stats + evaluation), and the run folder a `progress.csv`
with one row per instance of the instance file: `not_run`, `not_evaluated`, `empty_patch`,
`patch_failed_to_apply`, `unresolved` or `resolved`, with FAIL_TO_PASS and PASS_TO_PASS passed / total
from the harness's own `report.json`. Rerunning skips finished instances, and the harness skips
instances it has already scored. `--eval-after` also scores instances finished in earlier sessions.

### Where has an instance been run?

```bash
python -m src.where django__django-10554          # full ID, or part of one: python -m src.where 10554
```

Lists every run folder under `results/runs` that holds the instance, with model, exit status, calls,
tokens, evaluation state and score, and the paths of its trajectory, `result.json`, harness report
and test log. Also says whether the instance is in the screening set or the experiment sample.
