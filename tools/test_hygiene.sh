#!/bin/sh
# Plants each kind of leak in a throwaway repository and requires
# check_hygiene.sh to reject it.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"

# The planted strings are assembled here so that this file does not contain them.
at='@'
slash='/'
mail="someone${at}example.com"
path="${slash}home${slash}someone${slash}notes"
token="ghp_$(printf 'a%.0s' $(seq 36))"

fresh() {
    rm -rf repo
    git init -q repo
    cd repo
    git config user.name test
    git config user.email "1+test${at}users.noreply.github.com"
    git config commit.gpgsign false
    echo clean >readme
    git add readme
    git commit -qm start
}

expect() { # expect pass|fail description [--history]
    want=$1
    what=$2
    shift 2
    if sh "$here/check_hygiene.sh" "$@" >/dev/null 2>&1; then got=pass; else got=fail; fi
    if [ "$got" != "$want" ]; then
        echo "test_hygiene: $what: expected $want, got $got"
        exit 1
    fi
    cd "$work"
}

fresh
expect pass "a clean repository" --history

for leak in "$mail" "$path" "$token"; do
    fresh
    echo "$leak" >file
    git add file
    expect fail "a staged leak"

    fresh
    printf '%s\n\000\n' "$leak" >file
    git add file
    expect fail "a leak in a file with a NUL byte"

    fresh
    printf '%s\n\000\n' "$leak" >file
    git add file
    git commit -qm leak
    git rm -q file
    git commit -qm removed
    expect fail "a leak that is only in history" --history
done

# Patches prefix lines with + and -; a decorator there is not an address.
fresh
printf '%s\n' "${at}functools.cache" >module.py
git add module.py
git commit -qm decorator
git rm -q module.py
git commit -qm removed
expect pass "a decorator that is only in history" --history

fresh
echo x >PROGRESS.md
git add PROGRESS.md
expect fail "a local notes file"

fresh
git -c user.email="$mail" commit -q --allow-empty -m other
expect fail "a personal author address" --history

echo "test_hygiene: the check rejects every planted leak"
