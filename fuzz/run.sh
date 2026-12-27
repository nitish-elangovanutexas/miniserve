#!/bin/sh
# Runs every fuzz target for the given number of seconds (default 60).
# FUZZ_TARGETS="http api" runs only those.
# New inputs go to build/fuzz/corpus; the committed seeds are only read.
# Exits non-zero if any target finds a failure or does not run its full time.
set -eu
cd "$(dirname "$0")/.."
seconds="${1:-60}"
cmake --preset fuzz >/dev/null
cmake --build --preset fuzz >/dev/null
failed=0
for name in ${FUZZ_TARGETS:-json safetensors config tokenizer_file encode http api}; do
    mkdir -p "build/fuzz/corpus/$name" build/fuzz/artifacts
    log="build/fuzz/$name.log"
    attempt=1
    while :; do
        if ! "build/fuzz/fuzz/fuzz_$name" -max_total_time="$seconds" -max_len=16384 \
            -timeout=20 -rss_limit_mb=4096 -print_final_stats=1 \
            -artifact_prefix="build/fuzz/artifacts/$name-" \
            "build/fuzz/corpus/$name" "fuzz/corpus/$name" >"$log" 2>&1; then
            echo "fuzz_$name FAILED; last lines of $log:"
            tail -30 "$log"
            failed=1
            break
        fi
        # libFuzzer budgets by wall-clock time. If the clock is stepped (WSL2
        # does this), it stops early and still exits successfully.
        ran=$(sed -n 's/^Done [0-9]* runs in \(-\{0,1\}[0-9]*\) second.*/\1/p' "$log")
        if [ "${ran:-0}" -ge "$seconds" ]; then
            runs=$(sed -n 's/^stat::number_of_executed_units: *//p' "$log")
            coverage=$(sed -n 's/.* cov: \([0-9]*\) .*/\1/p' "$log" | tail -1)
            echo "fuzz_$name ok: ${ran}s, $runs inputs, $coverage edges covered"
            break
        fi
        if [ "$attempt" -ge 3 ]; then
            echo "fuzz_$name FAILED: ran ${ran:-?}s of ${seconds}s, three times"
            failed=1
            break
        fi
        echo "fuzz_$name stopped after ${ran:-?}s of ${seconds}s (clock step?); retrying"
        attempt=$((attempt + 1))
    done
done
exit "$failed"
