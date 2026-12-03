"""LiveBench v1's own graders, behind a pipe. Runs in the LiveBench venv (`python -I`), never in the lab's.

    livebench_bridge.py export --release 2024-11-25 --exclude coding --commit SHA --out FILE
        Writes the release's questions, one JSON object per line, and FILE.source.json with where they came from.
    livebench_bridge.py serve
        Reads {"question": {...}, "answer": "..."} lines on stdin and writes {"score": float, "detail": {...}}
        lines on stdout, one per request, in order.

A question is the dict v1's loader returns, so v1 grades exactly what it would grade in its own pipeline.
This file imports nothing from the lab: the lab's venv doesn't have v1's dependencies, and this venv doesn't
have the lab.
"""

import argparse
import json
import os
import re
import sys
import tempfile

MODEL = "lab"


def export(release: str, exclude: list[str], commit: str, out: str) -> None:
    from huggingface_hub import HfApi

    from livebench import common

    releases = {r for r in common.LIVE_BENCH_RELEASES if r <= release}
    questions, revisions = [], {}
    for category in common.LIVE_BENCH_CATEGORIES:
        if category in exclude:
            continue
        repo = f"{common.LIVE_BENCH_HF_ORGANIZATION}/{category}"
        revisions[category] = HfApi().dataset_info(repo).sha
        from datasets import load_dataset

        ds = load_dataset(repo, split="test", revision=revisions[category])
        qs = common.load_questions(ds, releases, release)
        for q in qs:
            if len(q["turns"]) != 1:
                raise SystemExit(f"{q['question_id']}: {len(q['turns'])} turns; the lab sends one")
        print(f"{category}: {len(qs)} questions", file=sys.stderr)
        questions += qs
    ids = [q["question_id"] for q in questions]
    if len(ids) != len(set(ids)):
        raise SystemExit("question ids repeat across categories")
    questions.sort(key=lambda q: (q["category"], q["task"], q["question_id"]))
    with open(out + ".tmp", "w") as fh:
        for q in questions:
            fh.write(json.dumps(q, default=str) + "\n")
    os.replace(out + ".tmp", out)
    with open(out + ".source.json", "w") as fh:
        json.dump({"livebench_commit": commit, "release": release, "excluded": exclude, "hf_revisions": revisions}, fh, indent=2)
        fh.write("\n")


def grade(question: dict, text: str) -> tuple[float, dict]:
    from livebench.common import MatchSingle
    from livebench.gen_ground_truth_judgment import play_a_match_gt
    from livebench.process_results.instruction_following.utils import instruction_following_process_results

    answer = {"question_id": question["question_id"], "choices": [{"turns": [text]}]}
    if question["category"] == "instruction_following" and question["livebench_release_date"] < "2025-11-25":
        # v1's gen_judgments sends the old format to this scorer, not play_a_match_gt, after stripping thinking.
        answer["choices"][0]["turns"][0] = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        os.makedirs(f"data/live_bench/instruction_following/{question['task']}/model_judgment", exist_ok=True)  # its log
        scores = instruction_following_process_results([question], {MODEL: {question["question_id"]: answer}}, question["task"], MODEL)
        return float(scores[0]["score"]), {"category": "instruction_following", "task": question["task"]}
    result = play_a_match_gt(MatchSingle(question=question, model=MODEL, answer=answer))
    detail = {"category": result["category"], "task": result.get("subtask") or result["task"]}
    if result.get("error_msg"):
        detail["eval_error"] = result["error_msg"]
    return float(result["score"]), detail


def serve() -> None:
    # v1's graders print a line per answer, and the IF scorer writes logs under the working directory: keep
    # the protocol on a private copy of stdout, discard fd 1, and work in a scratch directory.
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    with tempfile.TemporaryDirectory(prefix="livebench-bridge-") as scratch:
        os.chdir(scratch)
        for line in sys.stdin:
            if not line.strip():
                continue
            req = json.loads(line)
            score, detail = grade(req["question"], req["answer"])
            out.write(json.dumps({"score": score, "detail": detail}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("--release", required=True)
    ex.add_argument("--exclude", action="append", default=[])
    ex.add_argument("--commit", required=True)
    ex.add_argument("--out", required=True)
    sub.add_parser("serve")
    args = ap.parse_args()
    if args.cmd == "export":
        export(args.release, args.exclude, args.commit, args.out)
    else:
        serve()


if __name__ == "__main__":
    main()
