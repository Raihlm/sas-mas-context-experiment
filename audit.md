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
