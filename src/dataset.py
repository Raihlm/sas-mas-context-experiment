"""Load SWE-bench Verified, inspect it, and draw the screening and experiment samples.

Usage:
    python -m src.dataset eda        # writes results/eda/ (report + charts)
    python -m src.dataset sample     # writes data/screening_20.json and data/sample_100.json

The sampling follows Methodology, Section A:
  1. 20 screening instances are drawn first (stratified by difficulty) and set aside.
  2. N experiment instances are drawn from the remaining ones, stratified by difficulty
     in proportion to the full Verified set, with the two hardest labels merged.
The seed is fixed so anyone re-running this gets the same instance IDs.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EDA_DIR = ROOT / "results" / "eda"

HF_NAME = "princeton-nlp/SWE-bench_Verified"
SEED = 20261213
N_SCREENING = 20
N_SAMPLE = 100

# Difficulty labels in Verified, mapped to the three strata used in the paper.
STRATUM = {
    "<15 min fix": "easy",
    "15 min - 1 hour": "medium",
    "1-4 hours": "hard",
    ">4 hours": "hard",
}
STRATA = ["easy", "medium", "hard"]


# ---------------------------------------------------------------- loading
def load_verified(path: str | None = None) -> pd.DataFrame:
    """Load Verified from HuggingFace, or from a local .parquet/.jsonl copy if `path` is given."""
    if path:
        p = Path(path)
        df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_json(p, lines=True)
    else:
        from datasets import load_dataset  # imported here so tests do not need it

        df = load_dataset(HF_NAME, split="test").to_pandas()
    return add_features(df)


def _as_list(value) -> list:
    """FAIL_TO_PASS / PASS_TO_PASS are stored as JSON strings in the dataset."""
    if isinstance(value, str):
        return json.loads(value) if value.strip() else []
    return list(value) if value is not None else []


def _patch_stats(patch: str) -> tuple[int, int, int]:
    files = len(re.findall(r"^diff --git ", patch, flags=re.M))
    added = sum(1 for l in patch.splitlines() if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in patch.splitlines() if l.startswith("-") and not l.startswith("---"))
    return files, added, removed


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    unknown = set(df["difficulty"].unique()) - set(STRATUM)
    if unknown:
        raise ValueError(f"Unexpected difficulty labels: {unknown}. Update STRATUM.")
    df["stratum"] = df["difficulty"].map(STRATUM)
    df["issue_chars"] = df["problem_statement"].str.len()
    df["issue_words"] = df["problem_statement"].str.split().str.len()
    df["n_fail_to_pass"] = df["FAIL_TO_PASS"].map(lambda v: len(_as_list(v)))
    df["n_pass_to_pass"] = df["PASS_TO_PASS"].map(lambda v: len(_as_list(v)))
    stats = df["patch"].map(_patch_stats)
    df["gold_files"] = stats.map(lambda s: s[0])
    df["gold_lines_added"] = stats.map(lambda s: s[1])
    df["gold_lines_removed"] = stats.map(lambda s: s[2])
    df["gold_lines_changed"] = df["gold_lines_added"] + df["gold_lines_removed"]
    df["has_hints"] = df["hints_text"].fillna("").str.strip().ne("")
    df["year"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce").dt.year
    return df


# ---------------------------------------------------------------- sampling
def proportional_quota(counts: pd.Series, n: int) -> dict[str, int]:
    """Largest-remainder allocation of n draws in proportion to `counts`."""
    share = counts / counts.sum() * n
    quota = share.apply(math.floor)
    for k in (share - quota).sort_values(ascending=False).index[: n - int(quota.sum())]:
        quota[k] += 1
    return {k: int(v) for k, v in quota.items()}


def stratified_draw(pool: pd.DataFrame, quota: dict[str, int], rng: np.random.Generator) -> pd.DataFrame:
    parts = []
    for stratum, k in quota.items():
        group = pool[pool["stratum"] == stratum].sort_values("instance_id")
        if k > len(group):
            raise ValueError(f"Stratum {stratum!r} has {len(group)} instances, {k} needed.")
        idx = rng.choice(len(group), size=k, replace=False)
        parts.append(group.iloc[np.sort(idx)])
    return pd.concat(parts).sort_values("instance_id")


def draw_samples(df: pd.DataFrame, n_screening=N_SCREENING, n_sample=N_SAMPLE, seed=SEED):
    """Return (screening, sample). Quotas for both follow the full Verified proportions."""
    rng = np.random.default_rng(seed)
    counts = df["stratum"].value_counts().reindex(STRATA)
    screening = stratified_draw(df, proportional_quota(counts, n_screening), rng)
    remaining = df[~df["instance_id"].isin(screening["instance_id"])]
    sample = stratified_draw(remaining, proportional_quota(counts, n_sample), rng)
    assert not set(screening["instance_id"]) & set(sample["instance_id"])
    return screening, sample


def save_ids(frame: pd.DataFrame, path: Path, seed: int, note: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": HF_NAME,
        "seed": seed,
        "note": note,
        "n": len(frame),
        "by_stratum": frame["stratum"].value_counts().reindex(STRATA).fillna(0).astype(int).to_dict(),
        "instance_ids": frame["instance_id"].tolist(),
    }
    path.write_text(json.dumps(payload, indent=2))


# ---------------------------------------------------------------- EDA
NUMERIC = ["issue_words", "n_fail_to_pass", "n_pass_to_pass", "gold_files", "gold_lines_changed"]


def describe(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    tables = {
        "columns": pd.DataFrame(
            {"dtype": df.dtypes.astype(str), "example": [" ".join(str(df[c].iloc[0]).split())[:60] for c in df.columns]}
        ),
        "by_difficulty": df["difficulty"].value_counts().rename("instances").to_frame(),
        "by_repo": df["repo"].value_counts().rename("instances").to_frame(),
        "repo_x_stratum": pd.crosstab(df["repo"], df["stratum"]).reindex(columns=STRATA, fill_value=0),
        "numeric_summary": df[NUMERIC].describe(percentiles=[0.25, 0.5, 0.75, 0.9]).T.round(1),
        "numeric_by_stratum": df.groupby("stratum")[NUMERIC].median().reindex(STRATA).round(1),
    }
    tables["by_difficulty"]["share_%"] = (tables["by_difficulty"]["instances"] / len(df) * 100).round(1)
    tables["by_repo"]["share_%"] = (tables["by_repo"]["instances"] / len(df) * 100).round(1)
    return tables


def compare_sample(pop: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    """Sample vs population on the main variables: a check that the sample is representative."""
    rows = []
    for name, getter in [
        ("easy %", lambda d: (d["stratum"] == "easy").mean() * 100),
        ("medium %", lambda d: (d["stratum"] == "medium").mean() * 100),
        ("hard %", lambda d: (d["stratum"] == "hard").mean() * 100),
        ("django %", lambda d: (d["repo"] == "django/django").mean() * 100),
        ("repos covered", lambda d: d["repo"].nunique()),
        *[(f"median {c}", (lambda c: lambda d: d[c].median())(c)) for c in NUMERIC],
    ]:
        rows.append({"variable": name, "Verified (500)": round(getter(pop), 1), f"sample ({len(sample)})": round(getter(sample), 1)})
    return pd.DataFrame(rows).set_index("variable")


def plot(df: pd.DataFrame, out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []

    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df["repo"].value_counts().sort_values()
    ax.barh([r.split("/")[1] for r in counts.index], counts.values, color="#4C72B0")
    ax.set_xlabel("Instances")
    ax.set_title("SWE-bench Verified: instances per repository")
    for y, v in enumerate(counts.values):
        ax.text(v + 2, y, str(v), va="center", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "repos.png", dpi=150); plt.close(fig); files.append("repos.png")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, col, label in zip(
        axes,
        ["issue_words", "gold_lines_changed", "n_fail_to_pass"],
        ["Issue length (words)", "Gold patch size (lines changed)", "FAIL_TO_PASS tests per instance"],
    ):
        data = [df.loc[df["stratum"] == s, col] for s in STRATA]
        ax.boxplot(data, tick_labels=STRATA, showfliers=False)
        ax.set_title(label, fontsize=10)
    fig.suptitle("Distribution by difficulty stratum (outliers hidden)", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "by_difficulty.png", dpi=150); plt.close(fig); files.append("by_difficulty.png")
    return files


def write_report(df: pd.DataFrame, screening: pd.DataFrame, sample: pd.DataFrame, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    tables = describe(df)
    figs = plot(df, out)
    lines = [
        "# EDA: SWE-bench Verified",
        "",
        f"Instances: {len(df)} · repositories: {df['repo'].nunique()} · columns: {df.shape[1]}",
        "",
    ]
    titles = {
        "columns": "Columns (including derived features)",
        "by_difficulty": "Difficulty labels",
        "by_repo": "Instances per repository",
        "repo_x_stratum": "Repository by difficulty stratum",
        "numeric_summary": "Numeric features",
        "numeric_by_stratum": "Medians by difficulty stratum",
    }
    for key, title in titles.items():
        lines += [f"## {title}", "", tables[key].to_markdown(), ""]
    lines += ["## Sample vs Verified", "", compare_sample(df, sample).to_markdown(), ""]
    lines += [f"Screening set: {len(screening)} instances, by stratum "
              f"{screening['stratum'].value_counts().reindex(STRATA).to_dict()}.", ""]
    lines += [f"![{f}]({f})" for f in figs]
    for key, table in tables.items():
        table.to_csv(out / f"{key}.csv")
    path = out / "report.md"
    path.write_text("\n".join(lines))
    return path


# ---------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["eda", "sample"])
    ap.add_argument("--local", help="local .parquet/.jsonl copy instead of downloading from HuggingFace")
    ap.add_argument("--n", type=int, default=N_SAMPLE, help="experiment sample size (100, floor 50)")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    df = load_verified(args.local)
    screening, sample = draw_samples(df, n_sample=args.n, seed=args.seed)

    if args.command == "sample":
        save_ids(screening, DATA / "screening_20.json", args.seed, "Stage 0 model screening; excluded from Stage 2")
        save_ids(sample, DATA / f"sample_{args.n}.json", args.seed, "Stage 2 experiment sample")
        print(f"screening: {len(screening)}  {screening['stratum'].value_counts().reindex(STRATA).to_dict()}")
        print(f"sample:    {len(sample)}  {sample['stratum'].value_counts().reindex(STRATA).to_dict()}")
        print(compare_sample(df, sample).to_string())
    else:
        path = write_report(df, screening, sample, EDA_DIR)
        print(f"EDA report written to {path}")


if __name__ == "__main__":
    main()
