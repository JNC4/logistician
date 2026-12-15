#!/usr/bin/env bash
# Run `BINARY bench` twice: the node counts must agree, and equal --expect N, else the
# `Bench: N` line of the latest commit that has one. With neither, only determinism is checked.
#
#   tools/bench_check.sh BINARY [--expect N]
set -uo pipefail
bin=${1:?usage: tools/bench_check.sh BINARY [--expect N]}
shift
expect=
from=
b=
while [[ $# -gt 0 ]]; do
    case $1 in
        --expect) expect=$2; from="--expect"; shift 2 ;;
        *) echo "usage: tools/bench_check.sh BINARY [--expect N]" >&2; exit 2 ;;
    esac
done
if [[ -z $from ]]; then
    repo=$(dirname "$0")/..
    c=$(git -C "$repo" log --format=%H -E --grep='^Bench: *[0-9]+' -n 1 HEAD 2>/dev/null)
    if [[ -n $c ]]; then
        expect=$(git -C "$repo" log -1 --format=%B "$c" | sed -n 's/^Bench: *\([0-9][0-9]*\).*/\1/p' | tail -1)
        from="commit ${c:0:10}"
    fi
fi

# A bench that runs for minutes is a failure.
limit=${BENCH_TIMEOUT:-300}
nodes() {
    timeout "$limit" "$bin" bench 2>&1 | sed -n 's/^Nodes searched *: *\([0-9][0-9]*\).*/\1/p' | tail -1
}
a=$(nodes)
[[ -n $a ]] && b=$(nodes)
if [[ -z $a || -z $b ]]; then
    echo "bench_check: FAIL no 'Nodes searched' line in bench output (or bench ran over ${limit} s)"
    exit 1
fi
if [[ $a != "$b" ]]; then
    echo "bench_check: FAIL not deterministic: $a then $b"
    exit 1
fi
if [[ -n $expect && $a != "$expect" ]]; then
    echo "bench_check: FAIL bench $a, but $from says Bench: $expect"
    exit 1
fi
echo "bench_check: PASS Bench: $a${expect:+ (matches $from)}"
