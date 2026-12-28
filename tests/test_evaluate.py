import json

from src.evaluate import status

HEADER = ("instance_id,condition,model,exit_status,patch_nonempty,api_calls,tokens_in,tokens_out,"
          "tokens_total,peak_prompt_tokens,calls_without_usage,cost,wall_seconds\n")


def test_status_lists_unrun_instances_and_scores(tmp_path, monkeypatch):
    # Regression: printing a table with not-run rows (empty Int64 cells) used to raise TypeError.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ids.json").write_text(json.dumps({"instance_ids": ["a__a-1", "b__b-2", "c__c-3", "d__d-4"]}))
    run = tmp_path / "screening" / "m"
    run.mkdir(parents=True)
    (run / "run_args.json").write_text(json.dumps({"instances": "ids.json"}))
    (run / "summary.csv").write_text(HEADER + "a__a-1,sas,g/m,Submitted,True,20,1,1,2,1,0,0,1\n"
                                              "b__b-2,sas,g/m,LimitsExceeded,False,250,1,1,2,1,0,0,1\n"
                                              "d__d-4,sas,g/m,RateLimitError,False,1,0,0,0,0,0,0,1\n")
    rep = run / "eval/logs/run_evaluation/screening-m/g__m/a__a-1"
    rep.mkdir(parents=True)
    (rep / "report.json").write_text(json.dumps({"a__a-1": {
        "patch_successfully_applied": True, "resolved": True,
        "tests_status": {"FAIL_TO_PASS": {"success": ["t"], "failure": []},
                         "PASS_TO_PASS": {"success": ["u", "v"], "failure": []}}}}))
    out = status(run).set_index("instance_id")
    assert out.loc["a__a-1", "eval_state"] == "resolved"
    assert out.loc["a__a-1", "score"] == "F2P 1/1  P2P 2/2"
    assert out.loc["b__b-2", "eval_state"] == "empty_patch"
    assert out.loc["c__c-3", "exit_status"] == "not_run"
    assert out.loc["d__d-4", "eval_state"] == "needs_rerun"   # infrastructure failure, not unresolved
    assert (run / "progress.csv").exists() and (run / "a__a-1" / "result.json").exists()


def test_rate_excludes_infrastructure_failures():
    import pandas as pd
    from src.evaluate import rate_line
    df = pd.DataFrame({"resolved": [True, False, None], "eval_state": ["resolved", "empty_patch", "needs_rerun"]})
    line = rate_line("m", df)
    assert "resolved 1/2 finished = 50%" in line and "needs_rerun 1" in line
