#!/bin/sh
# Formatting, static analysis and type checks. Needs a configured build
# directory (for compile_commands.json); run after `cmake --preset release`.
#
#   tools/lint.sh [build-dir]      default build/release
#
# CLANG_FORMAT, CLANG_TIDY, RUFF and MYPY override the tool names.
set -eu
cd "$(dirname "$0")/.."
build="${1:-build/release}"
venv=.venv/bin
[ -x "$venv/ruff" ] || venv=""

clang_format="${CLANG_FORMAT:-clang-format}"
clang_tidy="${CLANG_TIDY:-clang-tidy}"
ruff="${RUFF:-${venv:+$venv/}ruff}"
mypy="${MYPY:-${venv:+$venv/}mypy}"

sources=$(git ls-files --cached --others --exclude-standard '*.cpp' '*.hpp' '*.cu')
units=$(git ls-files --cached --others --exclude-standard '*.cpp' | grep -v '^fuzz/')
# The CUDA sources need the toolkit's headers: analyzed only in a CUDA build.
if ! grep -q cuda_backend.cpp "$build/compile_commands.json"; then
    units=$(echo "$units" | grep -v -e '^src/cuda/' -e '^tests/cuda/' -e 'cuda_bench.cpp')
    echo "== note: CUDA sources are not analyzed; run tools/lint.sh on a CUDA build"
fi

echo "== clang-format ($("$clang_format" --version))"
# shellcheck disable=SC2086
"$clang_format" --dry-run --Werror $sources

echo "== clang-tidy ($("$clang_tidy" --version | grep -i version | head -1 | sed 's/^ *//'))"
# shellcheck disable=SC2086
python3 tools/tidy.py -p "$build" --clang-tidy "$clang_tidy" $units

echo "== ruff"
"$ruff" check tools bench tests/integration kaggle

echo "== mypy"
"$mypy" tools bench tests/integration kaggle

echo "== README results"
python3 tools/readme_tables.py --check

echo "lint: clean"
