#!/bin/bash
# s-now: depth-10 hand-eval labels, seeds 9-12 (fresh game ids). Run as job command.
cd /job/src && sed -i 's/const USE_NNUE: bool = true/const USE_NNUE: bool = false/; s/const ATT_W: bool = true/const ATT_W: bool = false/' src/main.rs && grep -n "const USE_NNUE\|const ATT_W" src/main.rs && bash tools/labels_d10_job.sh 18.5 10
