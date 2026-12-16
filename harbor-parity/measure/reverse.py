"""Run the shipped scoring worker on each native answer, without inferences."""

import json
import os
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "datasets/cmt-benchmark"
IMAGE = "cmt-crosscheck:v210"
DOCKER = [
    "docker",
    "run",
    "--pull=never",
    "--rm",
    "--network=none",
    "--cap-drop",
    "ALL",
    "--security-opt=no-new-privileges",
    "--read-only",
    "--user",
    "65534:65534",
    "--pids-limit=64",
    "--cpus=1",
    "--memory=1g",
    "-e",
    "OPENBLAS_NUM_THREADS=1",
]


def verify_worker():
    mapping = {
        "worker.py": "worker.py",
        "grade.py": "grade.py",
        "evaluate.py": "upstream/evaluate.py",
        "cmtbench/__init__.py": "verifier_init.py",
        "cmtbench/evaluator.py": "upstream/cmtbench/evaluator.py",
    }
    test = DATA / "cmt-000/tests"
    for f in (test / "upstream/cmtbench").glob("*.py"):
        if f.name != "__init__.py":
            mapping["cmtbench/" + f.name] = "upstream/cmtbench/" + f.name
    digests = subprocess.check_output(
        DOCKER + [IMAGE, "sha256sum", *mapping], text=True, timeout=30
    ).splitlines()
    assert len(digests) == len(mapping)
    for line in digests:
        digest, path = line.split()
        for i in range(50):
            assert (
                sha256(
                    (DATA / f"cmt-{i:03d}/tests" / mapping[path]).read_bytes()
                ).hexdigest()
                == digest
            )


def verify_one(p):
    grade = json.loads(p.read_bytes())
    name = p.name.split(".")[0]
    receipt = json.loads((p.parent / (name + ".json")).read_bytes())
    answer = (p.parent / (name + ".txt")).read_bytes()
    digest = sha256(answer).hexdigest()
    assert digest == receipt["answer_sha256"] == grade["answer_sha256"]
    ref = json.loads((DATA / name / "tests/reference.json").read_bytes())
    assert (
        ref["index"] == grade["index"] == receipt["index"]
        and name == f"cmt-{grade['index']:03d}"
    )
    target = p.parent / (name + ".cross.json")
    if target.exists():
        status = json.loads(target.read_bytes())["status"]
    elif receipt.get("no_final_answer"):
        assert (
            not answer
            and receipt["finish_reason"] == "length"
            and receipt["completion_tokens"] == 65536
        )
        status = "missing"
    elif not answer.strip() or b"\0" in answer or len(answer) > 1048576:
        status = "invalid"
    else:
        data = json.dumps([ref, answer.decode()]).encode()
        status = (
            subprocess.check_output(
                DOCKER
                + [
                    "-i",
                    IMAGE,
                    "timeout",
                    "30s",
                    "python",
                    "-IB",
                    "/opt/cmt/worker.py",
                ],
                input=data,
                timeout=60,
            )
            .decode()
            .strip()
        )
    checked = {
        "answer_sha256": digest,
        "index": ref["index"],
        "status": status,
        "reward": int(status == "correct"),
    }
    assert checked == grade, (p, grade, checked)
    if target.exists():
        assert json.loads(target.read_bytes()) == checked
    else:
        temp = target.with_suffix(".writing")
        temp.write_text(json.dumps(checked) + "\n")
        os.replace(temp, target)
        print(p.parent.parent.name, name, status, flush=True)


if __name__ == "__main__":
    verify_worker()
    done = set()
    while True:
        for p in sorted((HERE / "runs").glob("*/native/cmt-???.grade.json")):
            if p not in done:
                verify_one(p)
                done.add(p)
        if len(done) == 155 or "--watch" not in sys.argv:
            print("Cross-checked", len(done), "native responses")
            break
        time.sleep(4)
