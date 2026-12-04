"""Unit tests for the Pico KWS config (audio, model presets, quantization) and the model builder.

No dataset download and no hardware.
"""
import math
import pathlib
import sys

import pytest

KWS_DIR = pathlib.Path(__file__).resolve().parents[1] / 'akida_pico' / 'model_zoo' / 'kws'
sys.path.insert(0, str(KWS_DIR))

import kws_settings  # noqa: E402


def load(tmp_path, text):
    pytest.importorskip('yaml')
    path = tmp_path / 'c.yaml'
    path.write_text(text)
    return kws_settings.load_config(path)


# ----------------------------------------------------------------------- defaults

def test_defaults_are_the_pretrained_models_settings():
    config = kws_settings.load_config(require_keywords=False)
    assert config['audio'] == {'sample_rate': 16000, 'window': 16384}
    assert kws_settings.architecture(config)['channels'] == [8, 16, 32, 64, 96, 128]
    assert kws_settings.chunk_size(config) == 256
    assert kws_settings.chunk_ms(config) == 16.0
    q = config['quantization']
    assert (q['weight_bits'], q['activation_bits'], q['input_dtype']) == (8, 8, 'int16')
    # Long calibration segments are cheap insurance against the loss seen on a weak model (akida.md)
    assert q['calibration_length'] >= 4096
    assert kws_settings.stage_suffix(config) == 'i8_w8_a8'


def test_default_config_is_a_copy():
    config = kws_settings.default_config()
    config['audio']['window'] = 1
    assert kws_settings.DEFAULT_CONFIG['audio']['window'] == 16384


def test_every_preset_is_a_valid_architecture():
    for name, arch in kws_settings.ARCHITECTURES.items():
        assert len(arch['channels']) == len(arch['subsampling']), name
        assert 16384 % math.prod(arch['subsampling']) == 0, name


def test_template_config_is_valid_and_repeats_the_defaults():
    pytest.importorskip('yaml')
    config = kws_settings.load_config(KWS_DIR / 'kws_config.yaml')
    assert config['audio'] == kws_settings.DEFAULT_CONFIG['audio']
    assert config['quantization'] == kws_settings.DEFAULT_CONFIG['quantization']
    assert config['model'] == kws_settings.DEFAULT_CONFIG['model']


def test_every_default_lives_in_the_defaults_yaml():
    import yaml
    shipped = yaml.safe_load((KWS_DIR / 'kws_defaults.yaml').read_text())
    assert set(shipped) == set(kws_settings.DEFAULT_CONFIG) | {'presets', 'reference', 'benchmark'}
    assert shipped['presets'] == kws_settings.ARCHITECTURES
    # Unquoted no/off/on/yes would load as booleans: the labels must all be text.
    assert all(isinstance(label, str) for label in kws_settings.REFERENCE['labels'])
    assert len(kws_settings.REFERENCE['labels']) == 12 and kws_settings.REFERENCE['labels'][-2:] == ['silence', 'unknown']
    assert kws_settings.REFERENCE['clips_per_class'] == 3100
    assert kws_settings.BENCHMARK['num_frames'] == 1000


# ----------------------------------------------------------------------- overrides

def test_sections_merge_field_by_field(tmp_path):
    config = load(tmp_path, 'keywords: [a]\naudio: {sample_rate: 8000}\n'
                            'quantization: {weight_bits: 4}\nmodel: {preset: small}\n')
    assert config['audio'] == {'sample_rate': 8000, 'window': 16384}
    assert config['quantization']['weight_bits'] == 4 and config['quantization']['activation_bits'] == 8
    assert kws_settings.architecture(config)['channels'] == kws_settings.ARCHITECTURES['small']['channels']
    assert kws_settings.chunk_ms(config) == 32.0         # the same 256 samples last twice as long


def test_model_fields_override_the_preset(tmp_path):
    config = load(tmp_path, 'keywords: [a]\nmodel: {channels: [4, 8, 8, 8, 8, 8], dropout: 0.2}\n')
    arch = kws_settings.architecture(config)
    assert arch['channels'] == [4, 8, 8, 8, 8, 8] and arch['dropout'] == 0.2
    assert arch['subsampling'] == kws_settings.ARCHITECTURES['base']['subsampling']


def test_chunk_is_the_product_of_the_subsampling(tmp_path):
    config = load(tmp_path, 'keywords: [a]\nmodel: {subsampling: [4, 4, 2, 2, 2, 1]}\n')
    assert kws_settings.chunk_size(config) == 128
    config = load(tmp_path, 'keywords: [a]\naudio: {window: 8192}\n')
    assert kws_settings.chunk_size(config) == 256


def test_custom_builder_keeps_the_audio_checks(tmp_path):
    config = load(tmp_path, 'keywords: [a]\nmodel: {builder: "my_models:build", subsampling: [8, 8, 4]}\n')
    assert kws_settings.chunk_size(config) == 256 and kws_settings.architecture(config)['channels'] is None


# ----------------------------------------------------------------------- errors

@pytest.mark.parametrize('text, message', [
    ('epochs: 3\n', 'keywords'),
    ('keywords: [a]\nepoch: 3\n', 'unknown setting'),
    ('keywords: [a]\naudio: {rate: 8000}\n', r'audio: unknown setting'),
    ('keywords: [a]\naudio: 5\n', 'must be a mapping'),
    ('keywords: [a]\naudio: {window: 16000}\n', 'power of two'),
    ('keywords: [a]\naudio: {window: 128}\n', 'multiple of the chunk size'),
    ('keywords: [a]\naudio: {sample_rate: 0}\n', 'sample_rate'),
    ('keywords: [a]\nmodel: {preset: huge}\n', 'preset must be one of'),
    ('keywords: [a]\nmodel: {channels: [8, 16]}\n', 'same length'),
    ('keywords: [a]\nmodel: {subsampling: [4, 4, 2, 2, 2, 0]}\n', 'positive integers'),
    ('keywords: [a]\nmodel: {dropout: 1.5}\n', 'dropout'),
    ('keywords: [a]\nmodel: {builder: my_models}\n', 'module:function'),
    ('keywords: [a]\nquantization: {weight_bits: 5}\n', 'weight_bits'),
    ('keywords: [a]\nquantization: {input_dtype: float32}\n', 'input_dtype'),
    ('keywords: [a]\nquantization: {calibration_samples: 0}\n', 'calibration_samples'),
])
def test_bad_settings_are_clear_errors(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        load(tmp_path, text)


# ----------------------------------------------------------------------- the model builder

@pytest.fixture(scope='module')
def kws_model():
    pytest.importorskip('akida_models')
    import kws_model
    return kws_model


def config_with(**sections):
    config = kws_settings.default_config()
    for name, values in sections.items():
        config[name].update(values)
    return config


def test_base_preset_is_the_pretrained_architecture(kws_model):
    model = kws_model.build_kws_model(12)
    assert model.count_params() == 47584
    assert model.input_shape == (None, 16384, 1) and model.output_shape == (None, 12)


def test_presets_change_the_size_and_keep_the_interface(kws_model):
    sizes = {name: kws_model.build_kws_model(12, config_with(model={'preset': name})).count_params()
             for name in ('small', 'base')}
    assert sizes['small'] < sizes['base']


def test_window_and_classes_come_from_the_config(kws_model):
    model = kws_model.build_kws_model(5, config_with(audio={'window': 8192}))
    assert model.input_shape == (None, 8192, 1) and model.output_shape == (None, 5)


def test_chunk_matches_the_models_time_downsampling(kws_model):
    """One chunk of samples must produce exactly one output step."""
    for subsampling in ([4, 4, 2, 2, 2, 2], [4, 4, 2, 2, 2, 1], [4, 2, 2, 2, 2, 2]):
        config = config_with(model={'subsampling': subsampling})
        model = kws_model.build_kws_model(12, config)
        head = model.get_layer('ssm_layer_head')
        steps = head.output.shape[1]
        assert steps == 16384 // kws_settings.chunk_size(config) == 16384 // math.prod(subsampling)
