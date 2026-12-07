#!/bin/bash
# Job script (run in /job/src): builds a datagen copy of the workbench, then 4 self-play label streams.
# Output /job/out/d<seed>.txt: "<board64> <stm> <score> <game-id> <ply> <end>" (depth D, hand eval).
set -e
HOURS=${1:-6.5}; D=${2:-6}
rm -rf /tmp/dg && mkdir -p /tmp/dg && cp -r Cargo.toml src /tmp/dg/ && cp -r tools /tmp/dg/
python3 /tmp/dg/tools/datagen_patch.py /tmp/dg/src/main.rs
(cd /tmp/dg && cargo build --release 2>&1 | tail -1)
OUT=${OUT:-/job/out}; mkdir -p $OUT
for s in 1 2 3 4; do python3 tools/gen_data.py /tmp/dg/target/release/genome $OUT/d$s.txt $HOURS $D $s & done
wait
wc -l $OUT/d*.txt
