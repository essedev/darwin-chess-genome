#!/bin/bash
# Generic screen: bash tools/screen.sh CAND_REV GAMES BASE_MS INC_MS [CHAMP=refs/darwin/gen-42]
# Run from repo root (job cwd /job/src). Builds candidate and champion binaries, then tools/farm.py.
set -e
REV=$1; G=$2; B=$3; I=$4; CH=${5:-refs/darwin/gen-42}
TOP=$(pwd)
mkdir -p tools_job && cp tools/farm.py tools/match.py tools_job/
rm -rf /tmp/wt; git worktree prune; git worktree add --detach /tmp/wt $REV >/dev/null 2>&1
cd /tmp/wt; export CARGO_TARGET_DIR=/tmp/tgt; cargo build --release 2>&1 | tail -1
cp /tmp/tgt/release/genome $TOP/tools_job/cand
git checkout -q $CH; cargo build --release 2>&1 | tail -1
cp /tmp/tgt/release/genome $TOP/tools_job/champ
cd $TOP; git worktree remove --force /tmp/wt
cd tools_job && chmod +x champ cand && python3 farm.py ./cand ./champ $G $B $I
