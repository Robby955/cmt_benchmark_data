"""Prepare and compare both request paths without making model calls."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from urllib.request import urlopen

from cmt_benchmark.adapter import DATA_URL, RAW, CMTBenchmarkAdapter

import audit_requests
from measure import grading, reverse


def snapshot(offline):
    manifest = Path("cmt-sources.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != grading.PINS:
        raise ValueError("Source manifest hash mismatch")
    pins = json.loads(manifest)
    urls = {"cmt.jsonl": DATA_URL}
    urls.update(
        (name.split("/", 1)[1], f"{RAW}/{name}") for name in pins["git_blob_sha1"]
    )
    for name, url in urls.items():
        path = audit_requests.PROBE / name
        if path.is_file():
            continue
        if offline:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=60) as stream:
            data = stream.read(2 * 1024 * 1024)
        path.write_bytes(data)
        path.chmod(0o644)
    for directory in (
        audit_requests.PROBE,
        audit_requests.PROBE / "cmtbench",
        audit_requests.PROBE / "cmtbench/config",
    ):
        directory.chmod(0o755)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="Use cached sources and Docker images"
    )
    args = parser.parse_args()
    if not __debug__ or Path.cwd() != Path(__file__).resolve().parent:
        parser.error("Run python prepare.py in the reproduction directory, without -O")
    snapshot(args.offline)
    if not audit_requests.DATA.exists():
        count = CMTBenchmarkAdapter(
            output_dir=audit_requests.DATA, source_dir=audit_requests.PROBE
        ).run()
        if count != 50:
            raise ValueError("Expected 50 tasks")
    if not args.offline:
        # Send just the Dockerfile for the original dependencies.
        subprocess.run(
            ["docker", "build", "-t", grading.IMAGE, "-"],
            input=Path("CMT-Dockerfile").read_bytes(),
            check=True,
        )
        subprocess.run(
            [
                "docker",
                "build",
                "-t",
                reverse.IMAGE,
                str(reverse.DATA / "cmt-000/tests"),
            ],
            check=True,
        )
    audit_requests.main()
    reverse.verify_worker()
    print("PASS worker and grading source hashes for all 50 tasks")


if __name__ == "__main__":
    main()
