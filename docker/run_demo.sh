#!/bin/bash
# Train the RGB and depth FCN experts and the joint FusionFCN on SYNTHIA-RAND-CITYSCAPES,
# then compare Average / Bayes / Dirichlet fusion of the experts with the joint network.
# Expects the prepared dataset at /data/synthia (see docker/prepare_synthia.py).
# Environment: ITERS (per network, default 20000), BATCH (default 8), EVAL_LIMIT (0 = all),
# MSF_OUT (default /work/msf). Training resumes from the last checkpoint in MSF_OUT.
set -eo pipefail
cd /opt/modular_semantic_segmentation
ITERS=${ITERS:-20000}
BATCH=${BATCH:-8}
EVAL_LIMIT=${EVAL_LIMIT:-0}
export MSF_OUT=${MSF_OUT:-/work/msf}
if [ ! -f /data/synthia/RAND_CITYSCAPES/train_test_split.json ]; then
    echo "[demo] no prepared SYNTHIA data at /data/synthia (run docker/prepare_synthia.py first)"
    echo "[demo] RESULT: FAIL"
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "[demo] no GPU visible, running on CPU"
python3 docker/msf_pipeline.py train --model fcn --modality rgb --iters "$ITERS" --batch "$BATCH"
python3 docker/msf_pipeline.py train --model fcn --modality depth --iters "$ITERS" --batch "$BATCH"
python3 docker/msf_pipeline.py train --model fusion_fcn --iters "$ITERS" --batch "$BATCH"
python3 docker/msf_pipeline.py evaluate --eval-limit "$EVAL_LIMIT"
