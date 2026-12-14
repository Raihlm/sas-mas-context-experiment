# Audit log

What was done in this project, when, and where the output lives. Newest entries at the top. Each entry: date, step, what changed, output, and anything still open.

Related documents:
- Paper draft (IEEE, Claude Docs): https://claude.ai/artifact/AgY1zKonVzKNDCd4GzttJS
- Team draft (Google Doc "Paper buat TA")
- Five-paper review: https://claude.ai/artifact/VBVSD742CUJnNde5BoUqYe
- Supervisor brief: https://claude.ai/artifact/VzUgxxVMn43JbpVELrtooM

## Log

| Date | Step | What was done | Output | Open |
|---|---|---|---|---|
| 2026-12-14 | Evaluation + screening table | `src/evaluate.py`: submits a run's `preds.json` to SWE-bench's cloud harness with sb-cli, saves the report, marks each instance resolved, and builds `screening_table.csv` (resolved rate, eligibility 10–45 %, tokens median and p90, peak prompt, paid-tier cost per resolved issue). Uses the last `summary.csv` row per instance. Tested offline with a fake run and report | `src/evaluate.py`, README Step 5 | Needs a SWEBENCH_API_KEY and enough `swe-bench_verified test` quota (check `sb-cli get-quotas`) |
| 2026-12-14 | Smoke test 2 (passed) | Gemini 3.1 Flash-Lite (free tier) on astropy__astropy-14995: image pulled, exit `Submitted`, 23 model calls, 291,439 tokens, non-empty patch in `mask` handling of `ndarithmetic.py`. LiteLLM reported $0.0392, i.e. the paid-tier price of the same tokens (free tier is billed $0). Free tier hit 15 requests/minute; LiteLLM retried and the run finished. Windows: mini-SWE-agent's container cleanup is a bash one-liner that fails under cmd.exe; runner now removes the container itself | `results/runs/screening/gemini-3.1-flash-lite/` (local), `src/run.py` | Patch not yet evaluated (resolved or not needs the SWE-bench harness). Gemini 3 warns that `temperature` is planned for removal; temperature 0 still applied. Check daily request limit before running all 20 |
| 2026-12-14 | Smoke test 1 (failed, fixed) | First Gemini 3.1 Flash-Lite run on astropy__astropy-14995 ended `TimeoutExpired` with 0 model calls: mini-SWE-agent starts the container with a 120 s limit that includes pulling the multi-GB SWE-bench image. Runner now pre-pulls images before running (`--no-pull` to skip), raises the start limit to 1800 s (`--pull-timeout`), and treats rows with 0 model calls as not done so they are retried | `src/run.py` | Re-run smoke test. Analysis must keep the last row per instance in `summary.csv` |
| 2026-12-14 | Fix requirements | `mini-swe-agent==2.4.6` (the agent framework, also installs LiteLLM and the `mini-extra` CLI) and `pytest` were missing from `requirements.txt`; added and pinned to the version the code was written against | `requirements.txt` | Re-run `pip install -r requirements.txt` in the venv |
| 2026-12-14 | Screening plan: free first | Decided to screen with free and local models before spending: Gemini 3.1 Flash-Lite and 3.5 Flash-Lite (AI Studio free tier), local Qwen3.5 via Ollama (`qwen3.5:latest`, 6.6 GB). Checked: Gemini 4 is not on the free tier; Kimi has no free API beyond small signup credit; Qwen3.5 small sizes are 0.8B/2B/4B/9B (no 7B). Runner gained `--free` (skip price lookup), `--model-kwargs` (e.g. Ollama `num_ctx`), `--limit` (smoke test) | `src/run.py`, `configs/model.yaml`, README | Confirm exact Gemini model IDs in AI Studio; record Qwen parameter count with `ollama show`. Free tier data is used by Google to improve products; fine for public SWE-bench data. Free models have no leaderboard number to validate against |
| 2026-12-14 | Stage 0 code | `BudgetedAgent` extends mini-SWE-agent 2.4.6 `DefaultAgent` by overriding `query()`: counts input and output tokens from API usage, stops at token budget B, records peak prompt tokens. `src/run.py` runs the SAS condition on an instance list with mini-SWE-agent's SWE-bench setup (prompts, Docker images) unchanged; writes trajectories, `preds.json`, `summary.csv`. Offline tests pass | `src/budget.py`, `src/run.py`, `tests/test_budget.py`, `configs/model.yaml` | Not yet run against a real model or Docker. Next: run screening, then evaluation script, then MAS and masking conditions |
| 2026-12-14 | Repo hygiene | Stopped tracking `.venv` (11,340 files) and `__pycache__`; added `.gitignore` | `.gitignore` | Old history still holds `.venv` (~114 MB `.git`); clean later if needed |
| 2026-12-14 | Stage 1 (preliminary) | Collected `per_instance_details.json` from 41 mini-SWE-agent submissions on SWE-bench Verified (resolved 9%–77%), ~20k runs. Context demand per instance = median model calls across models | `src/stage1.py`, `data/stage1/*.csv`, `data/stage1/stage1_results.txt` | Uses steps, not tokens. Full trajectories with token counts are in S3 (`s3://swe-bench-submissions/bash-only/`), not yet downloaded |
| 2026-12-14 | Stage 1 finding | Raw: longest-run quintile resolves 39% vs 72% for shortest. Across instances, steps_demand vs solve rate Spearman = −0.59. Within the same instance, longer runs are not less successful (OR 1.03 per doubling of steps, n.s.). Long runs and failure share a cause: hard issues | `data/stage1/stage1_results.txt` | Recheck with token counts; report in paper as Stage 1 result |
| 2026-12-14 | Model shortlist | From leaderboard metadata (same scaffold), models with 10–45% resolved: Llama 4 Maverick 21.0%, gpt-oss-120b 26.0%, Gemini 2.5 Flash 28.7%, GPT-5 nano 34.8%, GPT-4.1 39.6%, Kimi K2 43.8%, o4-mini 45.0% | `data/stage1/submissions.csv` | Choose 2–3 candidates for screening (proposed: gpt-oss-120b, GPT-5 nano, Gemini 2.5 Flash) |
| 2026-12-13 | Sampling (locked) | 20 screening + 100 experiment instances drawn, seed 20261213, stratified by difficulty (8/10/2 and 39/52/9); no overlap; sample covers 10 of 12 repos (missing seaborn, flask) | `data/screening_20.json`, `data/sample_100.json` | Do not change seed or files |
| 2026-12-13 | EDA | 500 instances, 12 repos, django 46.2%; difficulty 194/261/42/3; median issue 143 words; median gold patch 1 file, 7 lines; hard stratum median 37 lines changed | `results/eda/report.md` | Add dataset characteristics paragraph and table to Methodology A |
| 2026-12-11 | Methodology | Bab III rewritten: Stage 1 context demand, Stage 0 screening, Stage 2 with SAS / MAS / SAS + observation masking, budget matching, metrics, statistics per RQ, threats to validity; Fig. 1 redrawn | Paper draft (Claude Docs) | Placeholders: price cap, minimum context window. Google Doc still has old Bab III |
| 2026-12-10 | Bab I–II | Rewritten after five-paper review: new gap, RQ2 on context demand and crossover, observation masking replaces SWE-Pruner; added Yin et al. and Lindenbauer et al.; 32 references | Paper draft + Google Doc | Verify Kim et al. numbers against Nature version |
| 2026-12-10 | Literature | Five-paper review: Kim et al., Tran & Kiela, SWE-Edit, Yin et al., Lindenbauer et al. | Review doc | — |

## Decisions

| Decision | Choice | Reason |
|---|---|---|
| Benchmark | SWE-bench Verified | Human-validated; public trajectories exist for Stage 1 |
| Scaffold | mini-SWE-agent (bash only) | Official Bash Only leaderboard scaffold; linear history; easy to extend |
| Conditions | SAS, MAS (explorer then editor), SAS + observation masking (M = 10) | Separates context isolation from coordination |
| Model | One model for all conditions, chosen by screening (cheap, 10–45% resolved) | Within-instance comparison; architecture is the only variable |
| Sample | 100 instances (floor 50), stratified by difficulty | Budget vs. statistical power |
| RQ3 margin | 10 percentage points | Realistic for n = 100 |
