#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ ${1:-} != --live || $# -lt 2 ]]; then
    echo "Usage: bash run.sh --live sanity | bash run.sh --live round1 round2 round3" >&2
    exit 2
fi
shift
: "${CMT_API_KEY:?Set CMT_API_KEY on the host}"
export HARBOR_TELEMETRY=0 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/measure${PYTHONPATH:+:$PYTHONPATH}"
python prepare.py --offline
export CMT_LIVE=1
for phase in "$@"; do
    case "$phase" in
        sanity) prev="" ;;
        round1) prev=sanity ;;
        round2) prev=round1 ;;
        round3) prev=round2 ;;
        *) echo "Unknown phase $phase" >&2; exit 2 ;;
    esac
    if [[ -n $prev ]]; then
        python measure/results.py "$prev" --require-cross --plan request-check.json >"measure/$prev-audit.json"
    fi
    for dir in raw jobs runs; do
        if [[ -e "measure/$dir/$phase" ]]; then
            echo "Existing $phase data. Inspect the saved receipts first." >&2
            exit 1
        fi
    done
    export CMT_PHASE=$phase
    echo "Starting $phase"
    python -u measure/measurement.py >"measure/$phase-native.log" 2>&1 & native=$!
    bash measure/run-harbor.sh >"measure/$phase-harbor.log" 2>&1 & harbor=$!
    failures=0
    for step in "$native" "$harbor"; do
        wait "$step" || failures=$((failures + 1))
    done
    if [[ $failures -gt 0 ]]; then
        echo "Check measure/$phase-*.log" >&2
        exit 1
    fi
    python measure/collect.py "$phase"
    python measure/grading.py --phase "$phase"
    python measure/reverse.py
    python measure/results.py "$phase" --require-cross --plan request-check.json --markdown
done
if [[ -f measure/jobs/round3/result.json ]]; then
    python measure/results.py all --include-sanity --require-cross --plan request-check.json --markdown
fi
