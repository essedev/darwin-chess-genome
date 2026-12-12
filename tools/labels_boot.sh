#!/bin/bash
# Job script (run in /job/src): builds a datagen copy of the workbench, then 4 self-play label streams.
# Output $OUT/d<seed>.txt: "<board64> <stm> <score> <game-id> <ply> <end>" (depth D, hand eval).
# Logs: $OUT/build.log (cargo), $OUT/gen<seed>.log (stderr). Job 30 failed: no d*.txt, cause unknown (s293 fix attempt).
HOURS=${1:-6.5}; D=${2:-6}
OUT=${OUT:-/job/out}; mkdir -p $OUT
{ echo "pwd=$(pwd) HOME=$HOME CARGO_HOME=$CARGO_HOME CTD=$CARGO_TARGET_DIR"; ls -la; which cargo; } > $OUT/env.log 2>&1
rm -rf /tmp/dg && mkdir -p /tmp/dg && cp -r Cargo.toml Cargo.lock src tools /tmp/dg/
python3 /tmp/dg/tools/datagen_patch.py /tmp/dg/src/main.rs
(cd /tmp/dg && cargo build --release --target-dir /tmp/dg/target > $OUT/build.log 2>&1); echo "build rc=$?" >> $OUT/build.log
ls -la /tmp/dg/target/release/genome >> $OUT/build.log 2>&1
for s in 13 14 15 16; do python3 tools/gen_data.py /tmp/dg/target/release/genome $OUT/d$s.txt $HOURS $D $s > $OUT/gen$s.log 2>&1 & done
wait
wc -l $OUT/d*.txt
