#!/usr/bin/env bash
# Build the engine for one CPU variant, profile-guided, and print the binary's path on the
# last line of stdout.
#
#   tools/build.sh [v3|vnni|avx512] [--features F1,F2] [-j N] [--no-pgo]
#
#   v3      x86-64-v3 (AVX2, BMI2): the default
#   vnni    v3 + AVX-VNNI
#   avx512  x86-64-v4 + AVX512-VNNI
#
# PGO needs llvm-profdata matching rustc's LLVM (`rustup component add llvm-tools`); without
# it the build falls back to a plain one. The training run executes the binary, so build on
# a CPU that runs the variant. Each variant builds into target/<variant>/. EVALFILE chooses
# the net, as for cargo build.
set -euo pipefail
cd "$(dirname "$0")/.."

variant=${1:-v3}
[[ $# -gt 0 ]] && shift
profile=release
jobs=()
cargo_features=()
dir=$variant
pgo=1
while [[ $# -gt 0 ]]; do
    case $1 in
        --features)
            if [[ -n $2 ]]; then
                cargo_features=(--features "$2")
                dir="$variant+${2//,/+}"
            fi
            shift 2 ;;
        -j) jobs=(-j "$2"); shift 2 ;;
        --no-pgo) pgo=0; shift ;;
        *) echo "build.sh: unknown argument $1" >&2; exit 2 ;;
    esac
done

case $variant in
    v3)     cpu=x86-64-v3; features=+crt-static ;;
    vnni)   cpu=x86-64-v3; features=+crt-static,+avxvnni ;;
    avx512) cpu=x86-64-v4; features=+crt-static,+avx512vnni ;;
    *) echo "build.sh: variant must be v3, vnni or avx512" >&2; exit 2 ;;
esac

# cargo_build TARGET_DIR [RUSTC_FLAG...]: build into TARGET_DIR; cargo's output goes to stderr.
# The flags replace .cargo/config.toml's rustflags (and any RUSTFLAGS), so every flag is set
# here, 0x1f-separated so paths may contain spaces.
cargo_build() {
    local target_dir=$1
    shift
    local flags=(-C "target-cpu=$cpu" -C "target-feature=$features" -C relocation-model=pie "$@")
    local IFS=$'\x1f'
    CARGO_ENCODED_RUSTFLAGS="${flags[*]}" cargo build --profile "$profile" "${jobs[@]}" \
        "${cargo_features[@]}" --target-dir "$target_dir" >&2
}

plain() {
    cargo_build "target/$dir"
    echo "$PWD/target/$dir/$profile/logistician"
    exit 0
}

no_pgo() {
    echo "build.sh: $1: plain build, no PGO" >&2
    plain
}

[[ $pgo == 1 ]] || plain

# The llvm-profdata matching the LLVM that rustc (as cargo runs it) is built on.
rustc=${RUSTC:-rustc}
rustc_vv=$("$rustc" -vV 2>/dev/null) || no_pgo "cannot run $rustc"
llvm_major=$(sed -n 's/^LLVM version: \([0-9]*\).*/\1/p' <<<"$rustc_vv")
host=$(sed -n 's/^host: //p' <<<"$rustc_vv")
[[ -n $llvm_major && -n $host ]] || no_pgo "cannot read rustc's LLVM version"
profdata=$("$rustc" --print sysroot)/lib/rustlib/$host/bin/llvm-profdata
if [[ ! -x $profdata ]]; then
    profdata=$(command -v llvm-profdata || true)
    if [[ -z $profdata ]] \
        || [[ $("$profdata" --version 2>/dev/null | sed -n 's/.*LLVM version \([0-9]*\).*/\1/p') != "$llvm_major" ]]; then
        no_pgo "no llvm-profdata for rustc's LLVM $llvm_major (rustup component add llvm-tools)"
    fi
fi

pgo_dir=$PWD/target/pgo/$dir
mkdir -p "$pgo_dir"
exec 8>"$pgo_dir/lock"
flock 8 # one PGO build per target dir at a time: they share the counts directory

# 1. Instrumented build.
gen_bin=$pgo_dir/gen/$profile/logistician
cargo_build "$pgo_dir/gen" -C "profile-generate=$pgo_dir/raw" || no_pgo "the instrumented build failed"

# 2. Training run (`logistician bench`) and merge, redone whenever the instrumented binary changes.
merged=$pgo_dir/$profile.profdata
gen_sum=$(sha256sum "$gen_bin" | cut -d' ' -f1)
if [[ ! -s $merged || $(cat "$merged.gen" 2>/dev/null) != "$gen_sum" ]]; then
    rm -rf "$pgo_dir/raw"
    mkdir -p "$pgo_dir/raw"
    echo "build.sh: PGO training run: logistician bench" >&2
    LLVM_PROFILE_FILE="$pgo_dir/raw/bench-%p.profraw" "$gen_bin" bench </dev/null >&2 \
        || no_pgo "the instrumented bench failed (exit $?)"
    rm -f "$merged" "$merged.gen"
    "$profdata" merge -o "$merged.tmp" "$pgo_dir"/raw/*.profraw >&2 || no_pgo "llvm-profdata merge failed"
    mv "$merged.tmp" "$merged"
    echo "$gen_sum" >"$merged.gen"
fi

# 3. Final build. The counts' hash is in the path, so cargo rebuilds exactly when they change.
sum=$(sha256sum "$merged" | cut -c1-16)
use=$pgo_dir/$profile-$sum.profdata
if [[ ! -f $use ]]; then
    find "$pgo_dir" -maxdepth 1 -name "$profile-*.profdata" -delete
    cp "$merged" "$use"
fi
echo "build.sh: PGO build with $use" >&2
# The counts steer branch weights and block layout but not inlining: hot call sites keep the
# ordinary -O3 threshold and the cost-benefit inliner stays off, since PGO-driven inlining
# bloats the hot search code and makes it slower.
cargo_build "target/$dir" -C "profile-use=$use" -C llvm-args=-inline-enable-cost-benefit-analysis=false \
    -C llvm-args=-hot-callsite-threshold=250
echo "$PWD/target/$dir/$profile/logistician"
