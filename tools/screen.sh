#!/bin/bash
# Generic screen (s-Dec15): bash /memory/screen.sh CAND_REV GAMES BASE_MS INC_MS [CHAMP=refs/darwin/gen-42]
# Builds candidate and champion binaries from git revs, then farm.py. Run inside a job (cwd /job/src or /genome).
set -e
REV=$1; G=$2; B=$3; I=$4; CH=${5:-refs/darwin/gen-42}
mkdir -p tools_job && cp /memory/farm.py /memory/match.py tools_job/
rm -rf /tmp/wt; git worktree prune; git worktree add --detach /tmp/wt $REV >/dev/null 2>&1
cd /tmp/wt; export CARGO_TARGET_DIR=/tmp/tgt; cargo build --release 2>&1 | tail -1
cp /tmp/tgt/release/genome $OLDPWD/tools_job/cand
git checkout -q $CH; cargo build --release 2>&1 | tail -1
cp /tmp/tgt/release/genome $OLDPWD/tools_job/champ
cd $OLDPWD; git worktree remove --force /tmp/wt
cd tools_job && chmod +x champ cand && python3 farm.py ./cand ./champ $G $B $I
