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

sources=$(git ls-files --cached --others --exclude-standard '*.cpp' '*.hpp')
units=$(git ls-files --cached --others --exclude-standard '*.cpp' | grep -v '^fuzz/')

echo "== clang-format ($("$clang_format" --version))"
# shellcheck disable=SC2086
"$clang_format" --dry-run --Werror $sources

echo "== clang-tidy ($("$clang_tidy" --version | grep -i version | head -1 | sed 's/^ *//'))"
echo "$units" | xargs -P "$(nproc)" -n 1 "$clang_tidy" -p "$build" --quiet \
    --warnings-as-errors='*'

echo "== ruff"
"$ruff" check tools bench tests/integration

echo "== mypy"
"$mypy" tools bench tests/integration

echo "lint: clean"
