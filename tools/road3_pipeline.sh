#!/bin/bash
# Road 3 (blended labels) pipeline. Job files grow while job 78 runs: snapshot first, then blend both label sets from the SAME snapshot.
# Usage: bash tools/road3_pipeline.sh BIN WORKDIR   (BIN = datagen-patched genome; WORKDIR gets snap/, lab_*.txt, nets)
# SNAP=dir overrides the source of g2_*.txt (default /jobs/78/out). Paths are relative to this script (runs inside jobs too).
TD=$(cd "$(dirname "$0")" && pwd); BIN=$(realpath "$1"); W=$(realpath -m "$2"); SNAP=${SNAP:-/jobs/78/out}
mkdir -p $W/snap && cp $SNAP/g2_*.txt $W/snap/ && cd $W
for f in snap/g2_1.txt snap/g2_2.txt snap/g2_3.txt snap/g2_4.txt; do b=$(basename $f .txt)
  python3 $TD/blend_labels.py $BIN $W/blend_$b.txt 0.7 600 $f > $W/blend_$b.log 2>&1 &
  python3 $TD/blend_labels.py $BIN $W/search_$b.txt 1.0 600 $f > $W/search_$b.log 2>&1 &
done; wait
# offset game ids per file (column 4 is game id), concatenate in the same order for both sets
for k in blend search; do : > $W/all_$k.txt; i=0; for b in 1 2 3 4; do awk -v o=$((i*10000)) '{$4=$4+o; print}' $W/${k}_g2_$b.txt >> $W/all_$k.txt; i=$((i+1)); done; done
python3 $TD/train_nnue.py $W/net_blend.pt 128 6 $W/all_blend.txt > $W/train_blend.log 2>&1
python3 $TD/train_nnue.py $W/net_search.pt 128 6 $W/all_search.txt > $W/train_search.log 2>&1
python3 $TD/evalnet.py $W/net_blend.pt 128 $W/all_search.txt $W/all_blend.txt > $W/eval_blend_vs_search.log 2>&1
python3 $TD/evalnet.py $W/net_search.pt 128 $W/all_search.txt $W/all_search.txt > $W/eval_search_vs_search.log 2>&1
echo done
