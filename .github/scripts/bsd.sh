#!/bin/sh
set -eu
export RUSTFLAGS='-D warnings' CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0
export CARGO_BUILD_JOBS=2 RUST_BACKTRACE=1
uname -a
rustc -Vv
cargo -V
cargo check --workspace --all-targets --all-features --locked
cargo test --workspace --all-features --locked --no-fail-fast
