#!/usr/bin/env bash
# Build the browser engine into web/logistician.wasm (no net inside: the page fetches it).
# Needs the wasm32 target: rustup target add wasm32-unknown-unknown
set -euo pipefail
cd "$(dirname "$0")/.."
# The remap keeps the build machine's home directory out of the file's panic messages.
cargo rustc --lib --release --target wasm32-unknown-unknown --no-default-features \
    --crate-type cdylib "$@" -- --remap-path-prefix="$HOME=~"
cp target/wasm32-unknown-unknown/release/logistician.wasm web/logistician.wasm
ls -l web/logistician.wasm
