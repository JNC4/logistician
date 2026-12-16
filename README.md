<img src="web/icon.svg" alt="" width="96">

# Logistician

"Map out the choke points, where the energy flows, and how the physical infrastructure is maintained; deploy resources [...] and create surplus"

A UCI chess engine with an NNUE evaluation, in Rust.

Play it in your browser: <https://logistician.juliuschandler.com>

Measured on CCRL 40/15's scale, in our own games at 60+0.6 against six engines CCRL has rated:
**3643 ±9** on four threads and **3620 ±6** on one. These are not CCRL ratings:
CCRL has not tested it.

## Build

Needs Rust 1.98 or newer and glibc's static libraries (`glibc-static`, or `libc6-dev` on
Debian and Ubuntu).

```sh
tools/fetch_net.sh                  # the network into nets/default.nnue
cargo build --release               # target/release/logistician, x86-64-v3 (AVX2)
target/release/logistician bench    # 15199202 nodes
cargo test --release
```

`tools/build.sh vnni` and `tools/build.sh avx512` build for newer CPUs.

UCI options: `Hash`, `Threads`, `Move Overhead`, `SyzygyPath`. Eleven small Syzygy WDL
tables are built in and used when no `SyzygyPath` is set.

The browser build (`web/`) runs on one thread without tablebases. Its bench equals that of
`cargo build --release --no-default-features`:

```sh
rustup target add wasm32-unknown-unknown
tools/web_build.sh                  # web/logistician.wasm
node tools/web_check.mjs nets/default.nnue 14942561
tools/fetch_net.sh --web && python3 -m http.server -d web
```

## Network

`logistician-cea66511.nnue`, on [Hugging Face](https://huggingface.co/jnc4/logistician).
Trained from random weights with [bullet](https://github.com/jw1912/bullet) on Leela Chess
Zero's self-play positions, rescored by Leela's BT4 network.

> This network was trained on data containing information from the Leela Chess Zero
> training data (https://storage.lczero.org/files/training_data/), which is made available
> here under the Open Database License (ODbL) v1.0
> (https://opendatacommons.org/licenses/odbl/1-0/); individual contents under the Database
> Contents License (DbCL) v1.0. Rescored with Leela's BT4 network by the Stockfish
> developers and xu-shawn (https://huggingface.co/datasets/vondele,
> https://huggingface.co/datasets/xushawn).

## Credits

The search, move ordering, time management and the network's output layers and pawn-pair
inputs are modelled on Stockfish's, with many of its constants. Mirrored king buckets follow
Koivisto and Gaia, threat inputs Coda and Gaia; ideas also from Ethereal.

## Licence

GPL-3.0-or-later (`LICENSE`). Third-party parts:

- `vendor/fathom/`: Fathom, the Syzygy prober, MIT (`vendor/fathom/LICENSE`).
- `src/syzygy/wdl/`: Syzygy tables made with Ronald de Man's generator, from
  <https://tablebase.lichess.ovh/tables/standard>.
- `web/pieces/`: Colin M. L. Burnett's chess pieces from Wikimedia Commons
  (`Chess_{k,q,r,b,n,p}{l,d}t45.svg`, renamed), used under the GPL, version 2 or later.
  `wL.svg` and `bL.svg` are his king with a gear for a crown, by Julius Chandler, under the
  same licence.
- The network: the ODbL notice above.
