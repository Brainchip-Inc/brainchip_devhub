#!/usr/bin/env python
# Copyright 2026 Brainchip Holdings Ltd.  Apache 2.0 License
"""
Model definition and Pico conversion steps for the Pico KWS model.

The architecture is a stack of *kernelized* state-space (SSM) blocks on raw audio, the same one
as ``akida_models.tenn_recurrent_sc12``. :func:`build_kws_model` builds it from a few numbers, so
you can change its size or shape (see ``kws_config.py``): the ``base`` preset reproduces the
pretrained model exactly, and ``small`` and ``large`` scale its widths. Training uses the
kernelized form, which processes a whole clip at once. Pico runs the equivalent *stateful*
form, one chunk at a time, carrying the SSM state between chunks. The pipeline is:

    kernelized float  ->  stateful float  ->  quantized (8-bit weights and activations,
                                              16-bit input)  ->  Akida model  ->  mapped on Pico

The stateful conversion is exact, so it costs no accuracy. Quantization is post-training
(no QAT) and needs calibration samples. Its recipe comes from the ``quantization`` section of
the config.

Usage:
    python kws_model.py [-c CONFIG] [-s OUTPUT_PATH]   # build an untrained float model
"""
import argparse
import importlib

import akida
import cnn2snn
import quantizeml
import tensorflow as tf
from akida_models.layer_blocks import kernelized_block
from akida_models.tenn_recurrent.convert_recurrent import convert_to_stateful
from quantizeml.models import QuantizationParams
from tf_keras.layers import GlobalAveragePooling1D, Input, Rescaling, SpatialDropout1D
from tf_keras.models import Model

from kws_config import architecture, chunk_size, default_config, load_config
from kws_data import NUM_CLASSES


def build_kws_model(num_classes=NUM_CLASSES, config=None):
    """Untrained kernelized model: ``(batch, window, 1)`` int16 in, ``num_classes`` logits out.

    The architecture is the one the config's ``model`` section describes (the ``base`` preset
    by default, which is the pretrained model's), and the input length is ``audio.window``. If
    the config names a ``model.builder`` (``'module:function'``), that function is called as
    ``function(num_classes=..., window=...)`` and must return an untrained keras model.

    Args:
        num_classes (int): outputs of the classification head.
        config (dict, optional): a config from :func:`kws_config.load_config`.
    """
    config = config or default_config()
    window = config['audio']['window']
    if config['model']['builder']:
        module, function = config['model']['builder'].split(':', 1)
        return getattr(importlib.import_module(module), function)(num_classes=num_classes,
                                                                   window=window)
    arch = architecture(config)

    inputs = Input(shape=(window, 1), dtype=tf.int16, name='input')
    # The input is int16: scale it to [-1, 1) so that every layer sees one global scale.
    x = Rescaling(1. / 2**15, 0, name='rescaling')(inputs)
    for i, (channels, subsampling) in enumerate(zip(arch['channels'], arch['subsampling'])):
        x = kernelized_block(x, arch['num_coeffs'], channels, subsampling=subsampling,
                             add_batchnorm=True, relu_activation='ReLU', name=f'ssm_layer_{i}')
        x = SpatialDropout1D(arch['dropout'], name=f'ssm_layer_{i}/dropout')(x)
    # The head: one output per class, raw logits.
    x = kernelized_block(x, arch['num_coeffs'], num_classes, subsampling=False, add_batchnorm=False,
                         relu_activation=False, name='ssm_layer_head')
    # Average the logits over the whole clip to get one prediction per clip.
    x = GlobalAveragePooling1D(name='gap')(x)
    return Model(inputs, x, name='tenn_recurrent_kws')


def load_kws_model(weights_path, num_classes=NUM_CLASSES, config=None):
    """Kernelized float model with the given weights loaded."""
    model = build_kws_model(num_classes, config)
    model.load_weights(weights_path)
    return model


def to_stateful(model, chunk=None, config=None):
    """Rewrite the kernelized model to consume ``chunk`` samples per call.

    The input becomes ``(1, chunk, 1)`` and the output ``(1, 1, num_classes)``. The chunk is
    the smallest step that completes an output, which is the product of the architecture's
    subsampling factors (256 for the default one): pass it, or a config to derive it from.
    """
    if chunk is None:
        chunk = chunk_size(config or default_config())
    return convert_to_stateful(model, chunk)


def quantize_kws_model(stateful_model, samples, config=None):
    """Post-training quantization, with the recipe of the config's ``quantization`` section.

    By default that is 8-bit weights and activations and a 16-bit input. The input stays
    16-bit because the model reads raw audio samples; 8 bits would discard most of the
    signal's dynamic range.

    Args:
        stateful_model: output of :func:`to_stateful`.
        samples (np.ndarray): calibration segments, ``(count, length, 1)`` int16.
        config (dict, optional): a config from :func:`kws_config.load_config`.
    """
    q = (config or default_config())['quantization']
    return quantizeml.models.quantize(
        stateful_model,
        qparams=QuantizationParams(activation_bits=q['activation_bits'], weight_bits=q['weight_bits'],
                                   input_dtype=q['input_dtype']),
        batch_size=q['batch_size'], epochs=q['epochs'], samples=samples)


def to_akida(quantized_model, device=None):
    """Convert a quantized model to Akida and, optionally, map it on ``device``.

    With no device the model is returned unmapped. ``device`` can be a Pico FPGA from
    ``akida.devices()`` or a software ``akida.PicoIP()``.
    """
    model_akida = cnn2snn.convert(quantized_model)
    if device is not None:
        model_akida.map(device, hw_only=True)
    return model_akida


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build the Pico KWS model')
    parser.add_argument('-c', '--config', default=None,
                        help='Config (YAML) with the architecture; default: the pretrained model')
    parser.add_argument('-n', '--num-classes', type=int, default=NUM_CLASSES,
                        help='Outputs of the head (default: the 12 Speech Commands classes)')
    parser.add_argument('-s', '--savemodel', default=None, help='Where to save the untrained model (.h5)')
    args = parser.parse_args()

    config = load_config(args.config, require_keywords=False)
    model = build_kws_model(args.num_classes, config)
    model.summary()
    if args.savemodel:
        model.save(args.savemodel, include_optimizer=False)
        print(f'Saved {args.savemodel}')
