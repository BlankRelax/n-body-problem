#!/bin/sh
# Rewrite scenarios/*.toml from the built-in presets, as `nbody preset
# <name> -o` writes them, after a preset in crates/nbody-core/src/presets.rs
# has changed; the test scenario_files_match_the_presets fails until this
# has been run. A new preset needs its file written once by hand:
#   target/release/nbody preset <name> -o scenarios/<name>.toml
set -e
cd "$(dirname "$0")/.."
cargo build --release -p nbody-cli
for file in scenarios/*.toml; do
    name=$(basename "$file" .toml)
    target/release/nbody preset "$name" -o "$file"
done
