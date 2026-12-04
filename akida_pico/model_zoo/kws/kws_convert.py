#!/usr/bin/env python
# Copyright 2026 Brainchip Holdings Ltd.  Apache 2.0 License
"""
Convert a trained kernelized KWS model for Pico: stateful form, quantized, Akida.

Three steps, each writing a file next to the input (``models/x.h5`` gives):

  * ``models/x_stateful.h5``               the exact stateful form, ``chunk`` samples per call
  * ``models/x_stateful_i8_w8_a8.h5``      post-training quantized (the suffix follows the bits)
  * ``models/x_stateful_i8_w8_a8.fbz``     the Akida model

The chunk size is the product of the architecture's subsampling factors, and the quantization
recipe (bits, input type, calibration) is the ``quantization`` section of the config: see
``kws_defaults.yaml``. With no config it is the pretrained model's: 256-sample chunks, 8-bit weights
and activations, 16-bit input.

Quantization is calibrated on real audio: pass the ``.npz`` that ``kws_train_custom.py`` wrote
next to your model, or the one committed for the pretrained model.

Usage:
    python kws_convert.py -l models/tenn_recurrent_sc12.h5 \
        --calibration pretrained_models/sc12_calibration_batch100_1024samples.npz
    python kws_convert.py -c kws_config.yaml -l models/kws_custom.h5 \
        --calibration models/kws_custom_calibration.npz
"""
import argparse
import pathlib

import numpy as np
import tf_keras as keras

import akida_models  # noqa: F401  registers the custom layers for load_model

from kws_settings import chunk_size, load_config, stage_suffix
from kws_model import quantize_kws_model, to_akida, to_stateful

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stateful conversion, quantization and Akida '
                                                 'conversion of a trained Pico KWS model')
    parser.add_argument('-l', '--loadmodel', required=True, help='Trained kernelized model (.h5)')
    parser.add_argument('-c', '--config', default=None,
                        help='Config (YAML) with the architecture and the quantization recipe; '
                             'default: the pretrained model')
    parser.add_argument('--calibration', required=True,
                        help='Calibration samples (.npz with a "data" array of int16 segments)')
    args = parser.parse_args()

    config = load_config(args.config, require_keywords=False)
    model_path = pathlib.Path(args.loadmodel)
    stem = model_path.with_suffix('')

    model = keras.models.load_model(model_path, compile=False)
    chunk = chunk_size(config)
    stateful = to_stateful(model, chunk)
    stateful_path = f'{stem}_stateful.h5'
    stateful.save(stateful_path, include_optimizer=False)
    print(f'Stateful ({chunk} samples per call): {stateful_path}')

    samples = np.load(args.calibration)['data']
    quantized = quantize_kws_model(stateful, samples, config)
    quantized_path = f'{stem}_stateful_{stage_suffix(config)}.h5'
    quantized.save(quantized_path, include_optimizer=False)
    print(f'Quantized: {quantized_path}')

    akida_path = f'{stem}_stateful_{stage_suffix(config)}.fbz'
    to_akida(quantized).save(akida_path)
    print(f'Akida: {akida_path}')
