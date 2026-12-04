#!/usr/bin/env bash
# Copyright 2026 Brainchip Holdings Ltd.  Apache 2.0 License
#
# End-to-end KWS pipeline on your own keywords: train with augmentation, convert to stateful,
# quantize, convert to Akida, and score the held-out test split at every stage.
#
# Same conversion and quantization steps as kws_train.sh (post-training quantization; 8-bit
# weights and activations and 16-bit input unless the config says otherwise); only the data and
# the training stage differ. Calibration uses the segments that kws_train_custom.py wrote from
# your training clips (100 of 1,024 samples by default; see the config's quantization section).
#
# Usage:
#   bash kws_custom.sh [CONFIG] [DATADIR]
# CONFIG defaults to kws_config.yaml; DATADIR, if given, overrides the config's `data`.
# Set SKIP_TRAINING=1 to reuse an existing models/kws_custom.h5.

set -e

CONFIG="${1:-kws_config.yaml}"
DATADIR="${2:-}"
DATA_ARG=${DATADIR:+-d "$DATADIR"}
MODEL=models/kws_custom
# The quantized models are named after the bits in the config: i8_w8_a8 by default
SUFFIX=$(python -c "import kws_settings as k; print(k.stage_suffix(k.load_config('$CONFIG')))")

mkdir -p models

if [ -z "$SKIP_TRAINING" ]; then
    python kws_train_custom.py -c "$CONFIG" -s $MODEL.h5 $DATA_ARG
fi

# Float, kernelized
python kws_eval.py -c "$CONFIG" -l $MODEL.h5 $DATA_ARG

# Stateful conversion (exact; the chunk is the product of the config's model.subsampling),
# post-training quantization (the config's quantization section) and Akida conversion
python kws_convert.py -c "$CONFIG" -l $MODEL.h5 --calibration ${MODEL}_calibration.npz

python kws_eval.py -c "$CONFIG" -l ${MODEL}_stateful.h5 $DATA_ARG
python kws_eval.py -c "$CONFIG" -l ${MODEL}_stateful_$SUFFIX.h5 $DATA_ARG
# The Akida model is evaluated one clip at a time, in the software simulator
python kws_eval.py -c "$CONFIG" -l ${MODEL}_stateful_$SUFFIX.fbz $DATA_ARG
