#!/bin/sh
# Plants each bug in tests/mutants/*.patch in a copy of the tree and requires the
# tests to fail. A surviving mutant means a test is missing. Arguments name the
# ones to run (without .patch); the default is all of them. The patches in cuda/
# need a GPU: kaggle/run.py plants those.
#
# Needs the parity fixtures (tools/dump_reference.py --tiny tests/data/generated)
# and tokenizer.json (tools/download_model.py --tokenizer-only).
set -eu
cd "$(dirname "$0")/../.."
root=$(pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

git ls-files -z --cached --others --exclude-standard | xargs -0 -I{} cp --parents {} "$work"
cp -r --parents tests/data/generated "$work"

deps="$root/build/release/_deps/googletest-src"
cd "$work"
cmake --preset release ${deps:+-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST="$deps"} >/dev/null

run_tests() {
    MINISERVE_REQUIRE_FIXTURES=1 ctest --preset release --timeout 300 >test.log 2>&1
}

echo "baseline: building and testing the unchanged tree"
cmake --build --preset release >build.log 2>&1 || { cat build.log; exit 1; }
run_tests || { tail -40 test.log; echo "baseline tests fail"; exit 1; }

total=0
killed=0
problems=""
if [ $# -eq 0 ]; then
    set -- $(basename -s .patch -a tests/mutants/*.patch)
fi
for name in "$@"; do
    patch="tests/mutants/$name.patch"
    total=$((total + 1))
    if ! git apply "$patch" 2>apply.log; then
        echo "STALE    $name (patch no longer applies)"
        problems="$problems $name"
        continue
    fi
    if ! cmake --build --preset release >build.log 2>&1; then
        echo "INVALID  $name (does not compile, so proves nothing)"
        grep -m3 'error' build.log || true
        problems="$problems $name"
    elif run_tests; then
        echo "SURVIVED $name"
        problems="$problems $name"
    else
        killed=$((killed + 1))
        failed=$(grep -cE '\*\*\*(Failed|Timeout|Exception)|SEGFAULT|Subprocess aborted' test.log ||
            true)
        echo "killed   $name ($failed failing tests)"
    fi
    git apply -R "$patch"
done

echo "mutants: $killed of $total killed"
[ -z "$problems" ]
