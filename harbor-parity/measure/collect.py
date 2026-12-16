"""Bind Harbor job results to raw transport receipts, generated tasks and disk artifacts."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from harbor.models.task.task import Task

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def process(trial, dst):
    r = read(trial / "result.json")
    slug = trial.name.split("__")[0]
    receipt = read(dst / (slug + ".json"))
    no_text = receipt.get("no_final_answer", False)
    if no_text:
        assert (
            r["exception_info"]["exception_type"] == "OutputTokenExceededError"
            and r["reward_valid"]
        )
        assert (
            receipt["finish_reason"] == "length"
            and receipt["completion_tokens"] == 65536
        )
        assert read(trial / "verifier/grade.json")["status"] == "missing"
        assert (
            not (trial / "agent/answer.txt").exists()
            and not (trial / "artifacts/logs/artifacts/answer.txt").exists()
        )
        assert (dst / (slug + ".txt")).read_bytes() == b"" and receipt[
            "answer_sha256"
        ] == hashlib.sha256(b"").hexdigest()
    elif r["exception_info"]:
        raise RuntimeError(f"{trial.name}: {r['exception_info']['exception_type']}")
    assert r["finished_at"] and r["task_name"] == f"cmt-benchmark/{slug}"
    task = Task(ROOT.parent / "datasets/cmt-benchmark" / slug)
    assert r["task_checksum"] == task.checksum
    if not no_text:
        meta = r["agent_result"]["metadata"]
        receipt = read(dst / (slug + ".json"))
        assert meta["profile"] == "deepinfra-fp8"
        for k in (
            "request_sha256",
            "wire_sha256",
            "served_model",
            "answer_sha256",
            "finish_reason",
        ):
            assert meta[k] == receipt[k], (slug, k)
        assert r["agent_result"]["n_input_tokens"] == receipt["prompt_tokens"]
        assert r["agent_result"]["n_output_tokens"] == receipt["completion_tokens"]
        answer = (dst / (slug + ".txt")).read_bytes()
        assert hashlib.sha256(answer).hexdigest() == meta["answer_sha256"]
        assert (
            answer
            == (trial / "agent/answer.txt").read_bytes()
            == (trial / "artifacts/logs/artifacts/answer.txt").read_bytes()
        )
    grade = read(trial / "verifier/grade.json")
    assert grade["index"] == receipt["index"] == int(slug[4:])
    assert (
        int(grade["status"] == "correct")
        == grade["reward"]
        == r["verifier_result"]["rewards"]["reward"]
        == float((trial / "verifier/reward.txt").read_text())
    )
    data = dict(
        **grade,
        answer_sha256=receipt["answer_sha256"],
        task_checksum=r["task_checksum"],
        trial_id=r["id"],
    )
    target = dst / (slug + ".grade.json")
    if target.exists():
        assert read(target) == data
    else:
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2) + "\n")
        temp.replace(target)
        print(slug, grade["status"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    job = ROOT / "jobs" / args.phase
    dst = ROOT / "runs" / args.phase / "harbor"
    done = set()
    while True:
        for file in sorted(job.glob("cmt-*__*/result.json")):
            if file.parent.name in done:
                continue
            try:
                process(file.parent, dst)
            except json.JSONDecodeError:
                if not args.watch:
                    raise
                continue
            done.add(file.parent.name)
        result = job / "result.json"
        if result.exists():
            try:
                stats = read(result)
            except json.JSONDecodeError:
                stats = {}
            if stats.get("finished_at"):
                if len(done) < len(list(job.glob("cmt-*__*/result.json"))):
                    continue
                assert stats["stats"]["n_errored_trials"] == sum(
                    bool(read(p).get("no_final_answer"))
                    for p in dst.glob("cmt-???.json")
                )
                assert (
                    len(done)
                    == stats["n_total_trials"]
                    == (5 if args.phase == "sanity" else 50)
                )
                print("Verified", len(done), "trials", stats["id"])
                return
        if not args.watch:
            raise RuntimeError(f"{len(done)} trials verified. Job incomplete.")
        time.sleep(2)


if __name__ == "__main__":
    main()
