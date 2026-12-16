"""Offline-only original CMT grading and Harbor artifact crosscheck."""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent / "source"
IMAGE = "cmt-check-only:py312-c1141831"
PINS = "cef0fd7198540f7f9d50676c0a3c6163d882c8095bc1a798259f9210db665d28"
SIDES = ("native", "harbor")
STATUSES = {"correct", "incorrect", "ungraded", "missing", "invalid"}
WORKER = """
import contextlib, json, sys
sys.path.insert(0, '/probe')
with contextlib.redirect_stdout(sys.stderr):
    from evaluate import evaluate_response
    result = evaluate_response(json.load(sys.stdin))
if result["success"] is True and type(result["is_equivalent"]) is bool:
    print("correct" if result["is_equivalent"] else "incorrect")
elif result["success"] is False and str(result["error"]).startswith("Failed to parse model response"):
    print("ungraded")
else:
    raise RuntimeError("Grading or reference failure")
"""


def prepare(folder):
    """Mount only verified, unchanged Python sources and public package config."""
    data = (PROBE.parent / "cmt-sources.json").read_bytes()
    if sha256(data).hexdigest() != PINS:
        raise ValueError("Source manifest changed")
    pins = json.loads(data)
    for name, expected in pins["git_blob_sha1"].items():
        path = name.split("/", 1)[1]
        data = (PROBE / path).read_bytes()
        if sha1(b"blob %d\0" % len(data) + data).hexdigest() != expected:
            raise ValueError(f"Modified upstream source {name}")
        target = folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        target.chmod(0o444)
    for directory in (folder, folder / "cmtbench", folder / "cmtbench/config"):
        directory.chmod(0o755)
    data = (PROBE / "cmt.jsonl").read_bytes()
    if sha256(data).hexdigest() != pins["dataset_sha256"]:
        raise ValueError("Modified CMT dataset")
    rows = list(map(json.loads, data.splitlines()))
    if [row["index"] for row in rows] != list(range(50)):
        raise ValueError("Unexpected CMT indices")
    return rows


def grade(folder, row, answer):
    if len(answer) > 1048576 or not answer.strip() or b"\0" in answer:
        return "invalid"
    try:
        response = answer.decode("utf-8")
    except UnicodeDecodeError:
        return "invalid"
    payload = {
        "prompt_idx": row["index"],
        "model_name": "offline-regrade",
        "type": row["type"],
        "function": row["functions"],
        "parameters": row["parameters"],
        "solution": row["solution"],
        "response": response,
    }
    command = [
        "docker",
        "run",
        "--pull=never",
        "--rm",
        "-i",
        "--network=none",
        "--read-only",
        "--log-driver=none",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--pids-limit=64",
        "--cpus=1",
        "--memory=1g",
        "--memory-swap=1g",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-e",
        "OMP_NUM_THREADS=1",
        "--workdir=/probe",
        "--mount",
        f"type=bind,source={folder},target=/probe,readonly",
        IMAGE,
        "timeout",
        "-k",
        "2s",
        "30s",
        "python",
        "-IB",
        "-c",
        WORKER,
    ]
    run = subprocess.run(
        command,
        input=json.dumps(payload).encode(),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=60,
        check=True,
    )
    if run.stdout not in (b"correct\n", b"incorrect\n", b"ungraded\n"):
        raise ValueError("Unexpected original scorer output")
    return run.stdout.decode().strip()


def read_receipt(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Non-regular receipt {path}")
    return json.loads(path.read_bytes())


def check_grade(data, index, digest):
    status = data["status"]
    if (
        type(data["index"]) is not int
        or data["index"] != index
        or status not in STATUSES
        or type(data["reward"]) is not int
        or data["reward"] != int(status == "correct")
        or data.get("answer_sha256", digest) != digest
    ):
        raise ValueError(f"Invalid grade or stale digest for index {index}")
    return status


def process(path, folder, rows):
    side = path.parent.name
    phase = path.parent.parent.name
    receipt = read_receipt(path)
    index = receipt["index"]
    if (
        type(index) is not int
        or not 0 <= index < len(rows)
        or path.stem != f"cmt-{index:03d}"
        or receipt["side"] != side
        or receipt["phase"] != phase
    ):
        raise ValueError(f"Receipt identity mismatch {path}")
    text = path.with_suffix(".txt")
    if not text.is_file() or text.is_symlink():
        raise ValueError(f"Missing or non-regular recorded answer {text}")
    answer = text.read_bytes()
    digest = sha256(answer).hexdigest()
    if digest != receipt["answer_sha256"]:
        raise ValueError(f"Answer hash mismatch {path}")
    out = path.with_suffix(".grade.json" if side == "native" else ".cross.json")
    if out.exists():
        data = read_receipt(out)
        if data["answer_sha256"] != digest:
            raise ValueError(f"Stale grade {out}")
        status = check_grade(data, index, digest)
    else:
        if receipt.get("no_final_answer"):
            assert (
                not answer
                and receipt["finish_reason"] == "length"
                and receipt["completion_tokens"] == 65536
            )
            status = "missing"
        else:
            status = grade(folder, rows[index], answer)
        data = {
            "index": index,
            "status": status,
            "reward": int(status == "correct"),
            "answer_sha256": digest,
        }
        check_grade(data, index, digest)
        with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
            tmp.write((json.dumps(data) + "\n").encode())
        try:
            os.link(tmp.name, out)
        finally:
            os.unlink(tmp.name)
        print(phase, side, path.stem, status, flush=True)
    if side == "harbor":
        other = path.with_suffix(".grade.json")
        if not other.exists():
            return False
        if check_grade(read_receipt(other), index, digest) != status:
            raise ValueError(f"Harbor / native mismatch {path.stem}")
    return True


def run(base, folder, rows, expected, workers, watch, idle):
    progress = None
    last = time.monotonic()
    with ThreadPoolExecutor(workers) as executor:
        while True:
            paths = [
                p
                for side in SIDES
                for p in sorted((base / side).glob("cmt-*.json"))
                if re.fullmatch(r"cmt-\d+\.json", p.name)
            ]
            keys = {
                side: {p.stem for p in paths if p.parent.name == side} for side in SIDES
            }
            if watch and (len(keys["native"] | keys["harbor"]) > expected):
                raise ValueError("More distinct tasks than expected")
            completed = list(executor.map(lambda p: process(p, folder, rows), paths))
            counts = (len(keys["native"]), len(keys["harbor"]), sum(completed))
            if counts != progress:
                print(
                    f"{base.name} native={counts[0]} harbor={counts[1]} verified={counts[2]}",
                    flush=True,
                )
                progress = counts
                last = time.monotonic()
            if not watch or counts == (expected, expected, 2 * expected):
                return
            if time.monotonic() - last >= idle:
                raise TimeoutError(f"Idle waiting for paired receipts in {base}")
            time.sleep(min(1, idle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", required=True, choices=["sanity", "round1", "round2", "round3"]
    )
    parser.add_argument("--runs", type=Path, default=HERE / "runs")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--idle", type=float, default=900)
    parser.add_argument("--expected", type=int)
    args = parser.parse_args()
    expected = (
        args.expected
        if args.expected is not None
        else (5 if args.phase == "sanity" else 50)
    )
    if not 1 <= expected <= 50 or args.workers < 1 or args.idle <= 0:
        parser.error("Require 1–50 tasks and positive worker count and idle timeout")
    with tempfile.TemporaryDirectory(prefix="cmt-grading-") as temporary:
        folder = Path(temporary).resolve()
        rows = prepare(folder)
        run(
            args.runs / args.phase,
            folder,
            rows,
            expected,
            args.workers,
            args.watch,
            args.idle,
        )


if __name__ == "__main__":
    main()
