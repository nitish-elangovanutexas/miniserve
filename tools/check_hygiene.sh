#!/bin/sh
# Refuses personal paths, email addresses, credentials, model weights and local
# notes in tracked files. With --history, also checks every commit.
#
#   tools/check_hygiene.sh            tracked and staged files
#   tools/check_hygiene.sh --history  plus all commit contents and authors
set -eu
cd "$(git rev-parse --show-toplevel)"

# Extended regular expressions. Written so that they do not match themselves.
paths='/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/|/mnt/[a-z]/Users/|[A-Z]:\\+Users\\+'
# An address starts with a letter or digit, so that the + or - which a patch puts
# before a decorator does not turn it into one.
email='[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}'
secrets='gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{30,}'
secrets="$secrets|sk-[A-Za-z0-9_-]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY"
secrets="$secrets|KGAT_[A-Za-z0-9]{20,}|\"key\"[[:space:]]*:[[:space:]]*\"[0-9a-f]{32}\""
# Addresses that identify no person.
allowed_email='@users\.noreply\.github\.com|^noreply@'
forbidden_names='(^|/)(PROGRESS|INTERVIEW|WALKTHROUGH|NOTES)[^/]*\.md$'
forbidden_names="$forbidden_names|\.(safetensors|gguf|pt|pth|onnx|parquet)$|(^|/)kaggle\.json$"
max_bytes=1048576

failed=0
report() {
    echo "hygiene: $1" >&2
    echo "$2" | head -10 >&2
    failed=1
}

files=$(git ls-files)

found=$(echo "$files" | grep -E "$forbidden_names" || true)
[ -z "$found" ] || report "files that must not be committed" "$found"

found=$(echo "$files" | while IFS= read -r f; do
    [ -f "$f" ] && [ "$(wc -c <"$f")" -gt "$max_bytes" ] && echo "$f"
done || true)
[ -z "$found" ] || report "files over 1 MiB" "$found"

# Every grep reads binary files as text (-a). Without it grep reports only that a
# binary file matched, which hides the matching lines from the checks below.
found=$(git grep --cached -naE -e "$paths" || true)
[ -z "$found" ] || report "personal paths" "$found"

found=$(git grep --cached -naE -e "$secrets" || true)
[ -z "$found" ] || report "possible credentials" "$found"

found=$(git grep --cached -ohaE -e "$email" | grep -avE "$allowed_email" || true)
[ -z "$found" ] || report "email addresses" "$found"

if [ "${1:-}" = "--history" ]; then
    found=$(git log --all --format='%ae%n%ce' | sort -u | grep -vE "$allowed_email" || true)
    [ -z "$found" ] || report "commits with a personal author address" "$found"

    # Piped, not held in a variable: the shell would drop NUL bytes.
    history() {
        git log --all -p --text --no-color --format='commit %H%n%B'
    }
    found=$(history | grep -aE -e "$paths|$secrets" || true)
    [ -z "$found" ] || report "personal paths or credentials in history" "$found"

    found=$(history | grep -aohE -e "$email" | grep -avE "$allowed_email" | sort -u || true)
    [ -z "$found" ] || report "email addresses in history" "$found"

    found=$(git log --all --name-only --format= | sort -u | grep -E "$forbidden_names" || true)
    [ -z "$found" ] || report "forbidden files in history" "$found"
fi

[ "$failed" -eq 0 ] && echo "hygiene: clean"
exit "$failed"
