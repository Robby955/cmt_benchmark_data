"""Compare the original runner's outgoing messages with Harbor without calling a provider."""

import hashlib
import json
import subprocess
from pathlib import Path

from cmt_benchmark.single_turn import completion_options, request_for, request_hash

HERE = Path(__file__).resolve().parent
PROBE = HERE / "source"
DATA = HERE / "datasets/cmt-benchmark"
MODEL = "deepseek/deepseek-v4.1-flash-1214"

CAPTURE = """
import asyncio, contextlib, json, sys
from pathlib import Path
from types import SimpleNamespace
from cmtbench import query

async def main():
    rows = [json.loads(line) for line in Path("cmt.jsonl").read_text().splitlines()]
    assert [r["index"] for r in rows] == list(range(50))
    calls = []
    async def record(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=""))])
    client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=record)))
    query.SUPPORTED_MODELS_OPENAI["pinned"] = sys.argv[1]
    for row in rows:
        response, idx, _, failed = await query.query_openai_async(client, row["prompt"], "pinned", row["index"])
        assert idx == row["index"] and not failed
    return calls

with contextlib.redirect_stdout(sys.stderr):
    requests = asyncio.run(main())
print(json.dumps(requests))
"""


def capture_native_requests():
    pins = json.loads((PROBE.parent / "cmt-sources.json").read_text())
    for filename, key in pins["git_blob_sha1"].items():
        path = PROBE / filename.split("/", 1)[1]
        data = path.read_bytes()
        assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == key
    assert (
        hashlib.sha256((PROBE / "cmt.jsonl").read_bytes()).hexdigest()
        == pins["dataset_sha256"]
    )
    command = [
        "docker",
        "run",
        "--pull=never",
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt=no-new-privileges",
        "--user",
        "65534:65534",
        "--pids-limit",
        "64",
        "--memory",
        "1g",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "--workdir",
        "/probe",
        "--mount",
        f"type=bind,source={PROBE},target=/probe,readonly",
        "cmt-check-only:py312-c1141831",
        "python",
        "-B",
        "-c",
        CAPTURE,
        MODEL,
    ]
    native = json.loads(subprocess.check_output(command, timeout=90))
    assert len(native) == 50
    return native


def main():
    pins = json.loads((PROBE.parent / "cmt-sources.json").read_text())
    native = capture_native_requests()
    (HERE / "measure/native-requests.json").write_text(
        json.dumps(native, indent=2) + "\n"
    )
    settings = completion_options("deepinfra-fp8")
    records = []
    for index, original in enumerate(native):
        slug = f"cmt-{index:03d}"
        instruction = (DATA / slug / "instruction.md").read_text()
        for source in [instruction, instruction.removesuffix("\n")]:
            harbor = request_for(source, MODEL)
            if original != harbor:
                raise ValueError(f"Different outgoing model or messages on {slug}")
        records.append(
            {
                "task": slug,
                "original_sha256": request_hash(original),
                "harbor_sha256": request_hash(harbor),
            }
        )
    result = {
        "mode": "offline capture, no inference",
        "upstream": pins["commit"],
        "dataset": pins["dataset_revision"],
        "model": MODEL,
        "planned_options_excluded_from_message_comparison": settings,
        "count": len(records),
        "requests": records,
    }
    (HERE / "request-check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS {len(records)} original model + message pairs equal to Harbor at both newlines"
    )


if __name__ == "__main__":
    main()
