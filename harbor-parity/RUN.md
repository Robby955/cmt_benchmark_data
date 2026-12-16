# Reproduce the full CMT comparison

Use a clean, writable copy of this directory. The commands below assume Bash, Git, uv (0.13.5 or later) and Docker with Linux containers. Run them from that copy. Keep the generated files private, especially `measure/raw` and `measure/jobs`.

## Prepare without inference

The following commands download the [adapter revision](https://github.com/Robby955/harbor-index-adapters/tree/a800f61ef028bb86f5ef27a67692e22a5d137814/src/cmt-benchmark) and [Harbor 0.28.0](https://github.com/harbor-framework/harbor/tree/3fec2719c2e0e4270e55d771df5898557eeba9c0). The Harbor lockfile supplies the host OpenAI SDK (2.24.0). No provider credentials are needed for setup or the local tests.

```bash
git init -q adapter
git -C adapter fetch --depth=1 https://github.com/Robby955/harbor-index-adapters.git a800f61ef028bb86f5ef27a67692e22a5d137814
git -C adapter checkout --detach FETCH_HEAD
git init -q harbor
git -C harbor fetch --depth=1 https://github.com/harbor-framework/harbor.git 3fec2719c2e0e4270e55d771df5898557eeba9c0
git -C harbor checkout --detach FETCH_HEAD
(cd harbor && uv sync --frozen --no-dev --python 3.13)
export PATH="$PWD/harbor/.venv/bin:$PATH"
export PYTHONPATH="$PWD/adapter/src/cmt-benchmark/src"
export HARBOR_TELEMETRY=0 PYTHONDONTWRITEBYTECODE=1
python prepare.py
```

Preparation downloads the [upstream code](https://github.com/JamesRoggeveen/cmt_benchmark_data/tree/c1141831af337724a4a47f66f2410c525c861b66) and [v2.1.0 tasks](https://huggingface.co/datasets/CMTBenchmark/cmt_benchmark/tree/35e1697c9ae50f7eba63762113aeb6d98964f245) pinned in `cmt-sources.json`. It generates the 50 tasks and builds two Docker images. The original code runs in a separate offline container. It captures requests from `query_openai_async` with a recording client, mapping the model alias to the pinned ID. It checks each captured request against the adapter reconstruction and saves the 50 pairs of hashes in `request-check.json`. Provider settings are compared separately at dispatch.

With the same environment variables and cached sources and images, repeat the checks offline. Four tests cover unparseable submissions, control grades, missing files and inconsistent records.

```bash
python prepare.py --offline
TEST_CMT_DOCKER=1 python -m unittest discover -s measure -v
```

To rerun the oracle and blank controls without model calls, allow Docker to download any uncached dependencies at build time.

```bash
harbor run -p datasets/cmt-benchmark -a oracle -n 4 --no-force-build --max-retries 0 --jobs-dir jobs --job-name cmt-oracle
harbor run -p datasets/cmt-benchmark -a nop -n 2 --no-force-build --max-retries 0 --jobs-dir jobs --job-name cmt-nop -i cmt-001 -i cmt-004 -i cmt-009 -i cmt-016 -i cmt-037
```

## Generate new answers

These commands incur provider charges. Set `CMT_API_KEY` through the host environment to an OpenRouter key. The measurement client pins the endpoint to `https://openrouter.ai/api/v1`. The first command makes five calls per side on indices 1, 4, 9, 16 and 37. Inspect the report before starting the 300 full-round calls.

```bash
bash run.sh --live sanity
bash run.sh --live round1 round2 round3
```

Each phase launches `python measure/measurement.py` for the original requests and `bash measure/run-harbor.sh` for Harbor. The latter loads the adapter’s single-turn agent with an instrumented SDK client. Both routes send independent requests to `deepseek/deepseek-v4.1-flash-1214` via DeepInfra FP8 only. Both use a 65,536-token output limit, a 600-second HTTP timeout, no tools and no provider fallback. The client verifies the actual outgoing JSON against the capture plus the shared model options. Empty HTTP bodies, connection failures and HTTP 429 responses allow up to four transport retries. Harbor trial retries are disabled. The script refuses to overwrite an existing phase. For interrupted jobs, inspect the logs and reconcile provider receipts before attempting recovery.

## Recalculate scores

The runner verifies Harbor task checksums, answer hashes and raw rewards. Each submitted answer is graded with both the original evaluator and the packaged scoring worker. A failed parser or an exhausted generation with no final answer counts as a miss. Infrastructure failures stop the audit. No manual scoring is applied.

After a complete run, these commands repeat the local checks and summary without inference.

```bash
for phase in sanity round1 round2 round3; do
    python measure/collect.py "$phase"
    python measure/grading.py --phase "$phase"
done
python measure/reverse.py
python measure/results.py all --include-sanity --require-cross --plan request-check.json --markdown
```

The report excludes sanity from accuracy, computes each side’s mean and sample standard error across three 50-question runs and compares their minimum and maximum accuracies. Fresh generations can yield different results. Cost here comes from response usage fields. The published reconciliation also checks generation billing records.
