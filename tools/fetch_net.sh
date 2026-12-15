#!/usr/bin/env bash
# Fetch the network and check its SHA-256.
#   tools/fetch_net.sh          nets/default.nnue (what `cargo build` embeds)
#   tools/fetch_net.sh --web    web/net/logistician-cea66511.nnue.gz (to serve web/ locally)
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=${LOGISTICIAN_NET_BASE:-https://huggingface.co/jnc4/logistician/resolve/main}
NAME=logistician-cea66511.nnue
SHA=cea66511ab2a20bfd7ddd9348d20f77fb0a74e8997469e0978e731746cc8477c
GZ_SHA=6198731a8c48f33a57396508167cb1ba12f2b1ab996d1758f5f2b573eefc2612

fetch() { # url out sha
    local tmp="$2.part"
    curl -fL --retry 3 -o "$tmp" "$1"
    echo "$3  $tmp" | sha256sum -c --quiet - || { rm -f "$tmp"; echo "fetch_net: $1: wrong SHA-256" >&2; exit 1; }
    mv "$tmp" "$2"
    echo "fetch_net: $2"
}

if [[ ${1:-} == --web ]]; then
    mkdir -p web/net
    fetch "$BASE/$NAME.gz" "web/net/$NAME.gz" "$GZ_SHA"
else
    mkdir -p nets
    fetch "$BASE/$NAME" nets/default.nnue "$SHA"
fi
