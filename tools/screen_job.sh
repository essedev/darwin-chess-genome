#!/bin/bash
# usage: screen_job.sh CHAMP_REF GAMES BASE_MS INC_MS   (run in a job's working copy; candidate = working tree)
set -e
OUT=/job/out; mkdir -p $OUT
cargo build --release 2>&1 | tail -1; cp target/release/genome /tmp/cand
rm -rf /tmp/c; mkdir -p /tmp/c; git archive $1 | tar -x -C /tmp/c
cargo build --release --manifest-path /tmp/c/Cargo.toml --target-dir /tmp/tc 2>&1 | tail -1; cp /tmp/tc/release/genome /tmp/champ
cd tools && python3 farm.py /tmp/cand /tmp/champ $2 $3 $4 4 2>&1 | tee $OUT/result.txt
