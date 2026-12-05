#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo "Usage: $0 {runtime|export-inputs|verify} [model-cache]" >&2
    exit 2
fi
case "$1" in
    runtime|export-inputs|verify) action=$1 ;;
    *) echo "Unknown action: $1" >&2; exit 2 ;;
esac
cache=${2:-"$HOME/.cache/3d-reconstruct-depth"}
manifest=$(dirname -- "${BASH_SOURCE[0]}")/models.lock
partial=

cleanup() {
    if [[ -n $partial ]]; then
        rm -f -- "$partial"
    fi
}
trap cleanup EXIT

verify() {
    local path=$1 expected=$2 actual
    if [[ ! -f $path ]]; then
        printf 'Missing model asset: %s\n' "$path" >&2
        return 1
    fi
    actual=$(sha256sum < "$path")
    if [[ ${actual%% *} != "$expected" ]]; then
        printf 'SHA-256 mismatch: %s\n' "$path" >&2
        return 1
    fi
}

download() {
    local path=$1 expected=$2 url=$3
    if [[ -e $path || -L $path ]]; then
        verify "$path" "$expected"
        return
    fi
    mkdir -p -- "$(dirname -- "$path")"
    partial=$(mktemp -- "$path.part.XXXXXX")
    curl --fail --location --retry 3 --connect-timeout 15 --output "$partial" "$url"
    verify "$partial" "$expected"
    mv -T --no-clobber -- "$partial" "$path"
    if [[ -e $partial ]]; then
        verify "$path" "$expected"
        cleanup
    fi
    partial=
}

while read -r group expected relative url; do
    path=$cache/$relative
    case "$action:$group" in
        runtime:runtime|export-inputs:export) download "$path" "$expected" "$url" ;;
        verify:runtime|verify:generated) verify "$path" "$expected" ;;
        *) continue ;;
    esac
    printf 'Verified %s\n' "$path"
done < "$manifest"
