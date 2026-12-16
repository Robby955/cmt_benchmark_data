#!/bin/bash
set -eu
set --
workers=12
if [[ $CMT_PHASE == sanity ]]; then
    workers=8
    set -- -i cmt-001 -i cmt-004 -i cmt-009 -i cmt-016 -i cmt-037
fi
harbor run -p datasets/cmt-benchmark "$@" -a measurement:MeasuredAgent -m deepseek/deepseek-v4.1-flash-1214 --ak profile=deepinfra-fp8 -n "$workers" --max-retries 0 --jobs-dir measure/jobs --job-name "$CMT_PHASE" --no-force-build
