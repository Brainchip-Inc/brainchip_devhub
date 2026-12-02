#!/usr/bin/env python
# Copyright 2026 Brainchip Holdings Ltd.  Apache 2.0 License
"""
Accuracy of the Pico KWS model at each stage of the pipeline, on the Speech Commands
12-class test set (4,890 clips).

The stage is picked from the file you load:

  * ``tenn_recurrent_sc12.h5``                  kernelized float  (whole clip at once)
  * ``*_stateful.h5``                           stateful float    (256-sample chunks)
  * ``*_stateful_i8_w8_a8.h5``                  quantized stateful
  * ``*.fbz``                                   Akida model

Stateful models are scored the way Pico runs them: the clip goes through one chunk at a
time (256 samples for the pretrained model; read from the model's input) with the state
carried between chunks, giving one logit vector per chunk: 64 per clip for the pretrained
model. The clip's prediction is the argmax of the **mean of those logit vectors** (not of
their softmax probabilities).

Alongside accuracy the scripts report macro-F1: the mean of every class's F1 score. The
Speech Commands test set is balanced, so the two are close there. On your own data, where
``unknown`` usually has far more clips than any keyword, accuracy alone can hide weak keywords;
macro-F1 weights each class equally.

An Akida model is evaluated in the software simulator unless you pass ``--hardware``, which
runs it on the attached Pico FPGA.

Example
-------
    python kws_eval.py -l pretrained_models/tenn_recurrent_sc12.h5
    python kws_eval.py -l models/tenn_recurrent_sc12_stateful_i8_w8_a8.h5

With ``-c <config>`` the same stages are scored on the held-out test split of your own data
instead (see ``kws_train_custom.py``):

    python kws_eval.py -c kws_config.yaml -l models/kws_custom.h5
"""
import argparse
import json
import os
import pathlib
import re

import numpy as np
import tensorflow as tf
import tf_keras as keras
from tqdm import tqdm

import akida
import quantizeml  # noqa: F401  registers the quantized layers for load_model
from akida_models.tenn_recurrent.convert_recurrent import convert_to_stateful  # noqa: F401
from quantizeml.layers import StatefulRecurrent, reset_states, update_batch_size
from quantizeml.models.transforms.transforms_utils import get_layers_by_type

from kws_data import SAMPLE_LENGTH, load_split

# quantizeml asserts on integer ranges while tracing; they are for debugging and slow
# the evaluation down.
os.environ.setdefault('ASSERT_ENABLED', '0')


def _clip_predictions(logits_sum, num_chunks):
    """Mean of the per-chunk logits, then argmax."""
    return np.argmax(logits_sum / num_chunks, axis=-1)


def macro_f1(y, predictions):
    """Macro-averaged F1: the mean over classes of each class's F1 score.

    Accuracy counts every clip equally, so on a test set where one class (usually ``unknown``)
    dominates it can look good while the keywords are missed. Macro-F1 weights every class
    equally, so a weak keyword pulls it down. Classes that appear in neither the labels nor the
    predictions are left out of the mean.
    """
    y, predictions = np.asarray(y), np.asarray(predictions)
    scores = []
    for c in np.union1d(y, predictions):
        tp = np.sum((predictions == c) & (y == c))
        fp = np.sum((predictions == c) & (y != c))
        fn = np.sum((predictions != c) & (y == c))
        scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


def scores(y, predictions):
    """``(accuracy, macro_f1)`` for the predicted classes returned by the ``predict_*`` functions."""
    return float(np.mean(np.asarray(predictions) == np.asarray(y))), macro_f1(y, predictions)


def predict_kernelized(model, X, batch_size=64):
    """Predicted classes of a kernelized float model, which takes a whole clip at once."""
    logits = model.predict(X, batch_size=batch_size, verbose=0)
    # The kernelized model returns one logit vector per output step: average them.
    logits = logits.reshape(len(X), -1, logits.shape[-1]).mean(axis=1)
    return np.argmax(logits, axis=-1)


def evaluate_kernelized(model, X, y, batch_size=64):
    """Accuracy of a kernelized float model (see :func:`predict_kernelized`)."""
    return scores(y, predict_kernelized(model, X, batch_size))[0]


def predict_stateful(model, X, chunk=None, batch_size=64):
    """Predicted classes of a stateful keras model (float or quantized), a batch of clips at a time.

    The state is reset between batches, so every clip starts from a zero state. ``chunk`` is
    the number of samples per call; by default it is read from the model's input.
    """
    chunk = chunk or model.input_shape[1]
    model = update_batch_size(model, batch_size)
    run = tf.function(model)
    num_chunks = X.shape[1] // chunk
    predictions = []
    for start in tqdm(range(0, len(X), batch_size), desc='Evaluating stateful model'):
        clips = X[start:start + batch_size]
        n = len(clips)
        if n < batch_size:      # the last batch is zero-padded to the model's batch size
            clips = np.concatenate([clips, np.zeros((batch_size - n,) + clips.shape[1:],
                                                    clips.dtype)])
        total = 0
        for t in range(num_chunks):
            frame = clips[:, t * chunk:(t + 1) * chunk, :]
            total = total + np.asarray(run(tf.convert_to_tensor(frame))).reshape(batch_size, -1)
        reset_states(model)
        predictions.append(_clip_predictions(total[:n], num_chunks))
    return np.concatenate(predictions)


def evaluate_stateful(model, X, y, chunk=None, batch_size=64):
    """Accuracy of a stateful keras model (see :func:`predict_stateful`)."""
    return scores(y, predict_stateful(model, X, chunk, batch_size))[0]


def predict_akida(model, X, chunk=None):
    """Predicted classes of an Akida model, one clip at a time (batch size 1).

    Akida keeps the recurrent state inside the model, so the model is rebuilt from its layers
    between clips to start each one from a zero state. ``chunk`` is the number of samples per
    call; by default it is read from the model's input.
    """
    chunk = chunk or model.input_shape[1]
    num_chunks = X.shape[1] // chunk
    predictions = []
    for i in tqdm(range(len(X)), desc='Evaluating Akida model'):
        total = 0
        for t in range(num_chunks):
            frame = X[i, t * chunk:(t + 1) * chunk, :].astype(np.int16)
            total = total + model.forward(frame[np.newaxis, np.newaxis]).reshape(-1)
        predictions.append(int(_clip_predictions(total, num_chunks)))
        model = akida.Model(model.layers)
    return np.array(predictions)


def evaluate_akida(model, X, y, chunk=None):
    """Accuracy of an Akida model (see :func:`predict_akida`)."""
    return scores(y, predict_akida(model, X, chunk))[0]


def mapping_summary(akida_model):
    """Map a copy of the model on the software Pico (``akida.PicoIP``) and report where it runs.

    Mapping checks the model against the Pico hardware limits without a board and raises an
    error naming the limit if it does not fit. A model mapped on a virtual device can't run
    inference, so the copy is mapped and the model you pass is left alone.

    Returns:
        dict: ``hardware_sequences`` and ``software_sequences`` (a sequence is a run of layers
        mapped together; a software one would run on the host CPU, not on Pico),
        ``program_bytes`` (the size of the hardware program) and ``components`` (how many
        processing elements of each type the mapping uses).
    """
    model = akida.Model(akida_model.layers)
    model.map(akida.PicoIP())
    hardware = [s for s in model.sequences if s.backend == akida.BackendType.Hardware]
    components = {}
    for sequence in hardware:
        for pass_ in sequence.passes:
            for layer in pass_.layers:
                for np_ in (layer.mapping.nps if layer.mapping is not None else []):
                    components[np_.type.name] = components.get(np_.type.name, 0) + 1
    return {'hardware_sequences': len(hardware),
            'software_sequences': len(model.sequences) - len(hardware),
            'program_bytes': sum(len(s.program) for s in hardware),
            'components': components}


def metrics_key(path, hardware=False):
    """Metrics key for an evaluated file, from its name (see docs/metrics.json)."""
    stem = pathlib.Path(path).stem
    if path.endswith('.fbz'):
        return 'akida_hw_acc' if hardware else 'akida_acc'
    if re.search(r'_i\d+_w\d+_a\d+', stem):
        return 'quant_acc'
    if 'stateful' in stem:
        return 'stateful_acc'
    return 'float_acc'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate a Pico KWS model on Speech Commands (12 classes)')
    parser.add_argument('-l', '--loadmodel', required=True,
                        help='Model to load (.h5 keras model or .fbz Akida model)')
    parser.add_argument('-c', '--config', default=None,
                        help='Score the held-out test split of your own data (the config you trained '
                             'with, see kws_train_custom.py) instead of Speech Commands')
    parser.add_argument('-d', '--data', default=None,
                        help='TFDS data directory (default: ~/tensorflow_datasets), or with --config '
                             "the data folder (overrides the config's 'data')")
    parser.add_argument('-b', '--batch-size', type=int, default=64,
                        help='Clips per batch for keras models (Akida runs one clip at a time)')
    parser.add_argument('--hardware', action='store_true',
                        help='Run an Akida model on the attached Pico FPGA instead of the simulator')
    parser.add_argument('--save-metrics', action='store_true',
                        help='Write the accuracy (and parameter count for the float model) to docs/metrics.json')
    args = parser.parse_args()

    if args.config:
        if args.save_metrics:
            parser.error('--save-metrics records the Speech Commands example; it cannot be used with --config')
        from kws_custom_data import load_config, load_dataset_from_config
        X, y = load_dataset_from_config(load_config(args.config), args.data).test
    else:
        X, y = load_split('test', SAMPLE_LENGTH, args.data)
    print(f'Test set: {X.shape[0]} clips of {X.shape[1]} samples')

    if args.loadmodel.endswith('.fbz'):
        model = akida.Model(args.loadmodel)
        if args.hardware:
            devices = akida.devices()
            if not devices:
                raise SystemExit('No Akida device found: run without --hardware to use the simulator')
            model.map(devices[0], hw_only=True)
        predictions = predict_akida(model, X)
    else:
        model = keras.models.load_model(args.loadmodel, compile=False)
        if get_layers_by_type(model, StatefulRecurrent):
            predictions = predict_stateful(model, X, batch_size=args.batch_size)
        else:
            predictions = predict_kernelized(model, X, batch_size=args.batch_size)
    accuracy, f1 = scores(y, predictions)
    print(f'Accuracy: {accuracy * 100:.2f}%   macro-F1: {f1:.4f}')

    if args.save_metrics:
        # Updates the stored metrics used to generate the README. For code maintenance
        # only, run against the pretrained model and its converted variants.
        metrics_path = pathlib.Path(__file__).parent / 'docs' / 'metrics.json'
        metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        key = metrics_key(args.loadmodel, args.hardware)
        metrics[key] = f'{accuracy * 100:.2f}%'
        if key == 'float_acc':
            metrics['params'] = f'{model.count_params():,}'
        metrics_path.write_text(json.dumps(metrics, indent=4, sort_keys=True) + '\n')
        print(f'Metrics saved to {metrics_path}')
