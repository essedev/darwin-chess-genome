#!/bin/bash
# s-Dec14b: held-MAE test of a 2-hidden-layer net (H128 -> 32 -> 1) vs 1-layer, same d8 rows, residual on hand eval.
set -e
cd /job/src
OUT=/job/out; mkdir -p $OUT; D=/job/src/tools_job; mkdir -p $D/d8
for f in 1 2 3 4; do cp /jobs/36/out/d$f.txt $D/d8/ 2>>$OUT/status.txt || { echo "missing d$f" >> $OUT/status.txt; exit 1; }; done
echo data copied >> $OUT/status.txt
sed -i 's/const USE_NNUE: bool = true/const USE_NNUE: bool = false/; s/const ATT_W: bool = true/const ATT_W: bool = false/' src/main.rs
cargo build --release 2>&1 | tail -1
sed 's#/genome/target#target#' tools/hand_rows.py > /tmp/hand_rows.py
python3 /tmp/hand_rows.py $D/hand.txt $D/d8/d1.txt $D/d8/d2.txt $D/d8/d3.txt $D/d8/d4.txt > $OUT/hand_rows.log 2>&1
echo hand rows done >> $OUT/status.txt
F="$D/d8/d1.txt $D/d8/d2.txt $D/d8/d3.txt $D/d8/d4.txt"
HANDF=$D/hand.txt LR=3e-4 L2=0 python3 tools/train2_nnue.py $D/n1.pt 128 6 $F > $OUT/train_1layer.log 2>&1
echo 1layer done >> $OUT/status.txt
HANDF=$D/hand.txt LR=3e-4 L2=32 python3 tools/train2_nnue.py $D/n2.pt 128 6 $F > $OUT/train_2layer.log 2>&1
echo 2layer done >> $OUT/status.txt
