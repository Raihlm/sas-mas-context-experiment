"""Build a fake dataset with the same columns and difficulty counts as SWE-bench Verified.

Only used to test the code when HuggingFace is not reachable. The values are random:
do not read anything into the EDA numbers it produces.
"""
import json
import random
from pathlib import Path

import pandas as pd

random.seed(0)
REPOS = ["django/django", "sympy/sympy", "sphinx-doc/sphinx", "matplotlib/matplotlib",
         "scikit-learn/scikit-learn", "astropy/astropy", "pydata/xarray", "pytest-dev/pytest",
         "pylint-dev/pylint", "psf/requests", "mwaskom/seaborn", "pallets/flask"]
DIFF = ["<15 min fix"] * 194 + ["15 min - 1 hour"] * 261 + ["1-4 hours"] * 42 + [">4 hours"] * 3
random.shuffle(DIFF)


def fake_patch(files: int) -> str:
    out = []
    for f in range(files):
        out.append(f"diff --git a/f{f}.py b/f{f}.py\n--- a/f{f}.py\n+++ b/f{f}.py\n@@ -1 +1 @@")
        out += ["-old line"] * random.randint(1, 5) + ["+new line"] * random.randint(1, 8)
    return "\n".join(out)


rows = []
for i, d in enumerate(DIFF):
    repo = random.choice(REPOS)
    rows.append({
        "repo": repo,
        "instance_id": f"{repo.split('/')[1]}__{repo.split('/')[1]}-{10000 + i}",
        "base_commit": f"{i:040x}",
        "patch": fake_patch(random.randint(1, 3)),
        "test_patch": "diff --git a/test.py b/test.py",
        "problem_statement": " ".join(["word"] * random.randint(30, 600)),
        "hints_text": random.choice(["", "maybe check foo"]),
        "created_at": f"20{random.randint(15, 23)}-0{random.randint(1, 9)}-15T00:00:00Z",
        "version": "1.0",
        "FAIL_TO_PASS": json.dumps([f"test_{k}" for k in range(random.randint(1, 4))]),
        "PASS_TO_PASS": json.dumps([f"test_ok_{k}" for k in range(random.randint(0, 60))]),
        "environment_setup_commit": f"{i:040x}",
        "difficulty": d,
    })

out = Path(__file__).parent / "fake_verified.jsonl"
pd.DataFrame(rows).to_json(out, orient="records", lines=True)
print(f"wrote {len(rows)} fake instances to {out}")
