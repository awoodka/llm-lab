"""lab runs thinking / lab runs markers: the numbers, the pairing, and that no message text gets out."""

import json

import pytest

from lab.evals import efficiency

CANARY = "ZQXJ-canary-benzylidene-7731"   # stands in for question text; must never be printed
WORDS = efficiency.DEFAULT_WORDS


def write_run(path, attempts, transcripts):
    raw = path / "raw"
    raw.mkdir(parents=True)
    (raw / "attempts.jsonl").write_text("".join(json.dumps(a) + "\n" for a in attempts))
    (raw / "transcripts.jsonl").write_text("".join(json.dumps(t) + "\n" for t in transcripts))
    return path


def attempt(bench, task, n, passed, **kw):
    return {"benchmark": bench, "task": task, "attempt": n, "passed": passed, "extracted": None, "seconds": 10.0,
            "prompt_tokens": 50, "completion_tokens": 1000, "allowance": 40000, "finish_reason": "stop",
            "error": None, "excluded": False, "detail": {}, **kw}


def qa_transcript(task, n, reasoning):
    return {"benchmark": "qa", "task": task, "attempt": n,
            "messages": [{"role": "user", "content": f"Question about {CANARY}. Options (A) (B) (C) (D)"}],
            "reply": {"reasoning": reasoning, "content": f"Answer: B because {CANARY}"}, "expected": "B",
            "extracted": "B", "passed": True, "finish_reason": "stop", "completion_tokens": 1000}


def code_transcript(task, n, reasoning):
    return {"benchmark": "code", "task": task, "attempt": n, "messages": [{"role": "user", "content": "code it"}],
            "reply": {"reasoning": reasoning, "content": "def f(): ..."},
            "expected": "", "extracted": None, "passed": True, "finish_reason": "stop", "completion_tokens": 900}


@pytest.fixture
def runs(tmp_path):
    base = write_run(tmp_path / "20260917T230515_base", [
        attempt("qa", "g1", 1, True), attempt("qa", "g2", 1, False, finish_reason="length"),
        attempt("code", "l1", 1, True, reasoning_tokens=800), attempt("code", "l2", 1, False, finish_reason="length", reasoning_tokens=30000),
    ], [
        qa_transcript("g1", 1, f"Wait. {CANARY} Hmm, so B."), qa_transcript("g2", 1, f"{CANARY} Wait Wait Wait"),
        code_transcript("l1", 1, "Wait. Let's code. Actually fine."), code_transcript("l2", 1, "Maybe. Wait. Maybe."),
    ])
    lever = write_run(tmp_path / "20260930T220000_lever", [
        attempt("qa", "g1", 1, True, reasoning_tokens=500), attempt("qa", "g2", 1, True, reasoning_tokens=700),
        attempt("code", "l1", 1, False, reasoning_tokens=600), attempt("code", "l2", 1, True, reasoning_tokens=9000),
    ], [
        qa_transcript("g1", 1, f"So B. {CANARY}"), qa_transcript("g2", 1, f"Hmm. {CANARY}"),
        code_transcript("l1", 1, "Let's code."), code_transcript("l2", 1, "Code. Done."),
    ])
    return base, lever


def test_rows_take_reasoning_tokens_from_the_best_source_they_have(runs):
    base, lever = runs
    b = {(r.benchmark, r.task): r for r in efficiency.load_rows(base)}
    assert (b["code", "l1"].reasoning_tokens, b["code", "l1"].reasoning_source) == (800, "server")
    assert (b["qa", "g1"].reasoning_tokens, b["qa", "g1"].reasoning_source) == (1000, "completion")
    lv = {(r.benchmark, r.task): r for r in efficiency.load_rows(lever)}
    assert (lv["code", "l2"].reasoning_tokens, lv["code", "l2"].reasoning_source) == (9000, "server")
    assert b["code", "l2"].markers == {"Wait": 1, "Hmm": 0, "Alternatively": 0, "Actually": 0, "Maybe": 2}


def test_the_report_pairs_tasks_and_counts_new_failures(runs):
    base, lever = runs
    b_rows, l_rows = efficiency.load_rows(base), efficiency.load_rows(lever)
    records = efficiency.thinking_report({"lever": l_rows}, ("base", b_rows), WORDS)
    code = next(r for r in records if r["run"] == "lever" and r["benchmark"] == "code")
    assert code["accuracy"] == 0.5 and code["vs_baseline_accuracy_delta"] == 0.0
    assert code["vs_baseline_net_new_failures"] == 0, "l1 lost, l2 won"
    assert code["vs_baseline_length_stops_delta"] == -1
    assert code["vs_baseline_reasoning_tokens_delta"] == pytest.approx(((600 - 800) + (9000 - 30000)) / 2)
    assert code["vs_baseline_reasoning_tokens_ratio"] == pytest.approx(9600 / 30800)
    qa = next(r for r in records if r["run"] == "lever" and r["benchmark"] == "qa")
    assert qa["vs_baseline_accuracy_delta"] == 0.5 and qa["vs_baseline_net_new_failures"] == -1


def test_no_message_text_reaches_the_thinking_report(runs):
    base, lever = runs
    records = efficiency.thinking_report({"lever": efficiency.load_rows(lever)}, ("base", efficiency.load_rows(base)), WORDS)
    for fmt in ("table", "markdown", "csv"):
        out = efficiency.render(records, WORDS, fmt)
        assert CANARY not in out and "benzylidene" not in out, fmt
        assert "qa" in out, "the aggregates are there"


def test_markers_split_finished_from_cut_off_attempts(runs):
    base, _ = runs
    out = efficiency.markers_report(base, ["code"])
    assert "code (cut off): 1 attempts" in out and "code (finished): 1 attempts" in out
