# Copyright 2026 Brainchip Holdings Ltd.  Apache 2.0 License
"""
Settings for the Pico KWS pipeline: defaults, validation and the model presets.

Everything the pipeline treats as a number you may want to change lives here or in the YAML
file that overrides it (``kws_config.yaml``): the audio format, the architecture, the
quantization recipe and the training settings. Nothing in this module imports TensorFlow, so
it loads instantly and the config can be checked before a long run.

The defaults reproduce the pretrained Speech Commands model (16 kHz audio, a 16,384-sample
window, 256-sample streaming chunks, an 8-bit model with 16-bit input). The one exception is the
length of the calibration segments, see ``quantization.calibration_length``. All of them are defaults,
not limits: change them together, and check the result on your data and on a mapped model.

**How the values depend on each other**

* ``audio.window`` is the length of one training clip in samples. The kernelized layers need a
  power of two.
* The model downsamples time by the product of ``model.subsampling``. That product is the
  **chunk**: the number of samples one stateful call consumes, and the smallest number that
  completes an output step. With the default ``[4, 4, 2, 2, 2, 2]`` it is 256 samples, which is
  16 ms of 16 kHz audio. So the chunk is derived from the architecture, not set on its own.
* ``audio.window`` must be a whole number of chunks.
* ``audio.sample_rate`` sets what recordings are resampled to and how long a chunk lasts in
  time (``chunk / sample_rate``). Pico itself only sees samples, so a different rate needs
  data recorded or resampled to it, and a window long enough to hold your keyword.

Use :func:`load_config` to read and check a YAML file, and :func:`chunk_size` and
:func:`architecture` to resolve the derived values.
"""
import copy
import math

# Model presets: the channel width of each of the SSM blocks, and by how much each one downsamples
# time. ``base`` is the architecture of the pretrained model. ``small`` halves its widths; it was
# not trained or benchmarked for this example, so measure it on your data and map it on Pico before
# relying on it. There is no larger preset on purpose: the ``base`` model already sits close to
# what one ``TNP_R`` can hold. In the software Pico mapper, models from 55k parameters up (base is
# 47.6k) were rejected for exceeding the TNP_R's TSRAM (see the README).
ARCHITECTURES = {
    'small': {'channels': [8, 16, 16, 32, 48, 64], 'subsampling': [4, 4, 2, 2, 2, 2],
              'num_coeffs': 32, 'dropout': 0.1},
    'base': {'channels': [8, 16, 32, 64, 96, 128], 'subsampling': [4, 4, 2, 2, 2, 2],
             'num_coeffs': 32, 'dropout': 0.1},
}

DEFAULT_CONFIG = {
    # --- data
    'data': 'data/keywords',
    'keywords': None,           # required for your own data: list of keyword folder names
    'silence': True,
    'unknown': True,
    'validation_fraction': 0.1,
    'test_fraction': 0.1,
    'silence_clips': None,      # silence clips per validation/test split; default: median keyword count
    # --- audio
    'audio': {
        'sample_rate': 16000,   # Hz: recordings are resampled to this
        'window': 16384,        # samples per training clip: a power of two, a whole number of chunks
    },
    # --- model: a preset, optionally with any of its fields overridden, or your own builder
    'model': {
        'preset': 'base',       # small | base
        'channels': None,       # output channels of each SSM block
        'subsampling': None,    # time downsampling of each block; the product is the chunk size
        'num_coeffs': None,     # SSM embedding coefficients per block
        'dropout': None,        # SpatialDropout1D rate after each block
        'builder': None,        # 'module:function': your own function(num_classes, window)
    },
    # --- training
    'epochs': 100,
    'batch_size': 128,
    'clips_per_class': None,    # clips per class per epoch; default: the largest keyword class
    'seed': 42,
    'augmentations': [],
    # --- quantization (post-training)
    'quantization': {
        'weight_bits': 8,
        'activation_bits': 8,
        'input_dtype': 'int16',     # the model reads raw audio: 8 bits would discard its range
        'calibration_samples': 100,     # segments cut from the training clips
        # Samples in each calibration segment. The pretrained model's committed set uses 1,024, but
        # for models you train yourself use at least 4,096: on the demo model of the training
        # notebook, 1,024-sample segments cost 16 to 23 points of accuracy at the quantized stage and
        # 4,096-sample ones cost 1 to 3.
        'calibration_length': 4096,
        'batch_size': 100,          # calibration batch size
        'epochs': 1,                # calibration passes over the samples
    },
}

SECTIONS = ('audio', 'model', 'quantization')
INPUT_DTYPES = ('int8', 'int16')


def _merge(defaults, user, where):
    """Copy of ``defaults`` with ``user``'s entries on top; unknown names are an error."""
    unknown = set(user) - set(defaults)
    if unknown:
        raise ValueError(f"{where}: unknown setting(s) {sorted(unknown)}. Valid: {sorted(defaults)}")
    merged = copy.deepcopy(defaults)
    for key, value in user.items():
        if key in SECTIONS:
            if value is None:
                continue
            if not isinstance(value, dict):
                raise ValueError(f"{where}: '{key}' must be a mapping of settings, got {value!r}")
            merged[key] = _merge(defaults[key], value, f"{where}: {key}")
        else:
            merged[key] = value
    return merged


def default_config():
    """A copy of the defaults (the settings of the pretrained Speech Commands model)."""
    return copy.deepcopy(DEFAULT_CONFIG)


def load_config(path=None, require_keywords=True):
    """Read a YAML config, fill in the defaults and check the result.

    Args:
        path (str, optional): the YAML file. ``None`` gives the defaults.
        require_keywords (bool): your own data needs ``keywords``; the Speech Commands
            pipeline does not.
    """
    where = str(path) if path else 'config'
    user = {}
    if path:
        import yaml
        with open(path) as f:
            user = yaml.safe_load(f) or {}
    config = _merge(DEFAULT_CONFIG, user, where)
    if require_keywords:
        _check_keywords(config, where)
    if config['validation_fraction'] + config['test_fraction'] >= 1:
        raise ValueError(f"{where}: validation_fraction + test_fraction must be below 1")
    _check_quantization(config['quantization'], where)
    # Resolving the architecture checks the model section and the window against it.
    architecture(config)
    return config


def _check_keywords(config, where):
    if not config['keywords']:
        raise ValueError(f"{where}: 'keywords' is required, e.g. keywords: [hello, stop]")
    bad = [k for k in config['keywords'] if not isinstance(k, str)]
    if bad:
        raise ValueError(f"{where}: keywords must be text, but {bad} were read as other types. YAML reads "
                         "an unquoted yes, no, on, off, true or false as a boolean (and 1, 2 as numbers): "
                         "quote them, e.g. keywords: ['yes', 'no', 'on', 'off']")
    if len(set(config['keywords'])) != len(config['keywords']):
        raise ValueError(f"{where}: 'keywords' has duplicates")
    reserved = {'silence', 'unknown'} & set(config['keywords'])
    if reserved:
        raise ValueError(f"{where}: {sorted(reserved)} can't be keywords; use the silence/unknown settings")


def _check_quantization(quantization, where):
    for name in ('weight_bits', 'activation_bits'):
        if quantization[name] not in (4, 8):
            raise ValueError(f"{where}: quantization.{name} must be 4 or 8, got {quantization[name]!r}")
    if quantization['input_dtype'] not in INPUT_DTYPES:
        raise ValueError(f"{where}: quantization.input_dtype must be one of {INPUT_DTYPES}, "
                         f"got {quantization['input_dtype']!r}")
    for name in ('calibration_samples', 'calibration_length', 'batch_size', 'epochs'):
        if not isinstance(quantization[name], int) or quantization[name] < 1:
            raise ValueError(f"{where}: quantization.{name} must be a positive integer, "
                             f"got {quantization[name]!r}")


def architecture(config):
    """The architecture the ``model`` section describes, checked against ``audio``.

    Returns:
        dict: ``channels``, ``subsampling``, ``num_coeffs`` and ``dropout``. For a custom
        ``builder`` the model section holds no architecture, so the chunk and window can't be
        checked: the returned dict has only ``subsampling``, if you gave it, else ``None``.
    """
    model, window = config['model'], config['audio']['window']
    where = 'config: model'
    if not isinstance(window, int) or window < 1 or window & (window - 1):
        raise ValueError(f"config: audio.window must be a power of two, got {window!r}")
    rate = config['audio']['sample_rate']
    if not isinstance(rate, int) or rate < 1:
        raise ValueError(f"config: audio.sample_rate must be a positive integer (Hz), got {rate!r}")
    if model['builder']:
        if ':' not in model['builder']:
            raise ValueError(f"{where}.builder must look like 'module:function', got {model['builder']!r}")
        return {'channels': None, 'subsampling': model['subsampling'], 'num_coeffs': None,
                'dropout': None}
    if model['preset'] not in ARCHITECTURES:
        raise ValueError(f"{where}.preset must be one of {sorted(ARCHITECTURES)}, got {model['preset']!r}")
    arch = copy.deepcopy(ARCHITECTURES[model['preset']])
    arch.update({k: model[k] for k in arch if model[k] is not None})
    channels, subsampling = arch['channels'], arch['subsampling']
    if not channels or len(channels) != len(subsampling):
        raise ValueError(f"{where}: channels {channels} and subsampling {subsampling} must be lists of "
                         "the same length, one entry per SSM block")
    if any(not isinstance(c, int) or c < 1 for c in channels):
        raise ValueError(f"{where}.channels must be positive integers, got {channels}")
    if any(not isinstance(s, int) or s < 1 for s in subsampling):
        raise ValueError(f"{where}.subsampling must be positive integers, got {subsampling}")
    if not isinstance(arch['num_coeffs'], int) or arch['num_coeffs'] < 1:
        raise ValueError(f"{where}.num_coeffs must be a positive integer, got {arch['num_coeffs']!r}")
    if not 0 <= arch['dropout'] < 1:
        raise ValueError(f"{where}.dropout must be in [0, 1), got {arch['dropout']!r}")
    chunk = math.prod(subsampling)
    if window % chunk:
        raise ValueError(f"config: audio.window ({window}) must be a multiple of the chunk size "
                         f"({chunk}, the product of model.subsampling {subsampling})")
    return arch


def chunk_size(config):
    """Samples per streaming step: the product of the model's subsampling factors.

    It is the smallest chunk that completes an output step, so it is derived from the
    architecture. For a custom ``builder`` give ``model.subsampling`` so it can be derived,
    or the default architecture's chunk is returned.
    """
    subsampling = architecture(config)['subsampling'] or ARCHITECTURES['base']['subsampling']
    return math.prod(subsampling)


def chunk_ms(config):
    """Duration of one chunk in milliseconds: how often a decision is made."""
    return chunk_size(config) / config['audio']['sample_rate'] * 1000


def stage_suffix(config):
    """File-name suffix for the quantized model, e.g. ``i8_w8_a8`` (the pretrained name)."""
    q = config['quantization']
    return f"i8_w{q['weight_bits']}_a{q['activation_bits']}"
