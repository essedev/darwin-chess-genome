#!/bin/bash
# usage: depth_job.sh CAND_REF CHAMP_REF DEPTH GAMES
set -e
OUT=/job/out; mkdir -p $OUT
rm -rf /tmp/h /tmp/c; mkdir -p /tmp/h /tmp/c
git archive $1 | tar -x -C /tmp/h
git archive $2 | tar -x -C /tmp/c
cargo build --release --manifest-path /tmp/h/Cargo.toml --target-dir /tmp/th 2>&1 | tail -1; cp /tmp/th/release/genome /tmp/cand
cargo build --release --manifest-path /tmp/c/Cargo.toml --target-dir /tmp/tc 2>&1 | tail -1; cp /tmp/tc/release/genome /tmp/champ
cp /job/src/tools_dt/*.py /tmp/
cd /tmp
DEPTH=$3 python3 farm.py /tmp/cand /tmp/champ $4 1000 10 4 2>&1 | tee $OUT/result.txt
