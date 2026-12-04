# ---
# # Copyright 2026 Brainchip Holdings Ltd.  Apache 2.0 License
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: brainchip_devhub_env
#     language: python
#     name: python3
# ---

# %% [markdown]
# <img src="https://raw.githubusercontent.com/Brainchip-Inc/brainchip_devhub/main/docs/assets/0.-BC-dev-hub-LOGO-flicker.svg" alt="BrainChip Dev Hub" width="200"/>
#
# # Keyword Spotting (KWS) on Akida Pico — Training on Your Own Keywords
#
# <p align="right">
# Run Time: ~80 minutes on a GPU (an NVIDIA RTX 2080 Ti), about an hour of it training: set `TRAIN = False` to skip it, or `epochs: 30` for ~30 minutes / most of a day on a CPU
# </p>
#
# This notebook walks through the complete pipeline to train, quantize, convert, and evaluate a
# keyword-spotting model on **your own keywords** for **Akida Pico** hardware, one step at a time,
# and explains what each step does and why it is done that way. It is the step-by-step version of
# `bash kws_custom.sh`, which runs the same pipeline in one command.
#
# The example data is a small demo set cut from the public **Speech Commands** dataset: four
# keywords (*yes, no, up, down*), plus *silence* and *unknown*.
#
# The standard Akida Pico workflow is:
#
# 1. **Configure** the audio format, the model and the quantization in one config file.
# 2. **Prepare the data**: split it by speaker, balance it and add silence.
# 3. **Augment** the training clips so the model copes with real rooms and microphones.
# 4. **Choose the model** and check that it fits Pico *before* spending time on training.
# 5. **Train** a float model, in the kernelized form.
# 6. Convert it to the **stateful** form, **quantize** it (8-bit weights and activations, 16-bit
#    input) and convert it to **Akida**, checking the accuracy after each step.
#
# **What the demo trains.** The `base` model (the pretrained architecture) for 100 epochs on every
# clip of the four keywords (a few thousand of each) and 200 clips of each other word. It is a
# **6-class demo**, so its accuracy is **not comparable** with the pretrained 12-class model's, which
# reaches about 95% on the Speech Commands test set (see the [README](README.md) and
# [kws_notebook_evaluation.ipynb](kws_notebook_evaluation.ipynb)): the demo has less data, fewer
# epochs, and a weaker `unknown` class. Step 5 shows what moves its accuracy. To use your own
# recordings, change the `data` and `keywords` settings in the config below and skip the demo-data
# cell.

# %%
# Colab-only setup. Local users: ignore this cell — it does nothing for you.
import sys, os

if 'google.colab' in sys.modules:
    if not os.path.exists('colab_setup.py'):
        !wget -q https://raw.githubusercontent.com/Brainchip-Inc/brainchip_devhub/main/akida_pico/model_zoo/kws/colab_setup.py
    import colab_setup; colab_setup.setup()

# %%
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import json
import pathlib
import warnings
import numpy as np
import matplotlib.pyplot as plt
import akida
from tf_keras.utils import set_random_seed
from akida_models.tenn_recurrent.sc12_train import compile_model, train_model

from kws_augment import build_pipeline
from kws_settings import chunk_ms, chunk_size, load_config, stage_suffix
from kws_custom_data import (calibration_samples, load_dataset_from_config,
                             make_eval_dataset, make_train_dataset)
from kws_eval import (predict_akida, predict_kernelized, predict_stateful, scores,
                      mapping_summary)
from kws_model import load_kws_model, build_kws_model, quantize_kws_model, to_akida, to_stateful

# The models are saved as .h5, the format of the pretrained weights, which Keras calls legacy.
warnings.filterwarnings('ignore', message='You are saving your model as an HDF5 file')

# %% [markdown]
# ## 1. Configure
#
# **What.** Everything you may want to change lives in one YAML file, and every script and this
# notebook read it: the audio format, the model, the quantization recipe and the training settings.
# The file shipped with the example, [kws_config.yaml](kws_config.yaml), documents each setting and
# shows its default. The defaults are the values the pretrained model uses.
#
# **Why one file.** The settings depend on each other, and a mismatch is an easy mistake to make
# when they are scattered through the code:
#
# - the **chunk** (the samples one streaming step consumes) is the product of the model's
#   `subsampling` factors, so changing the architecture changes the chunk;
# - the **window** (the length of a training clip) has to be a power of two and a whole number of
#   chunks;
# - the **sample rate** decides how long a chunk lasts in time, and so how often Pico makes a
#   decision.
#
# `load_config` checks all of this when it reads the file, so a bad combination fails here, in a
# second, instead of an hour into training.
#
# **What to look for.** The derived values printed at the end: the chunk and the decision period.
# The demo below writes a small override file; your own project would edit `kws_config.yaml`.

# %%
DEMO_DATA = 'data/keywords_demo'
CONFIG_PATH = pathlib.Path('models/demo_config.yaml')
CONFIG_PATH.parent.mkdir(exist_ok=True)

CONFIG_PATH.write_text(f"""
data: {DEMO_DATA}
keywords: ['yes', 'no', 'up', 'down']     # quote yes/no: YAML would read them as booleans
epochs: 100                                # about 600 steps each; 30 takes a third of the time
batch_size: 32
model:
  preset: base                             # small | base, or set channels yourself
augmentations:
  - {{name: time_shift, p: 0.5, max_shift_ms: 100}}
  - {{name: background_noise, p: 0.8, min_snr_db: 5, max_snr_db: 20}}
  - {{name: gain, p: 1.0, min_db: -9, max_db: 3}}
""")

config = load_config(CONFIG_PATH)
print(f"sample rate {config['audio']['sample_rate']} Hz | window {config['audio']['window']} samples")
print(f"chunk {chunk_size(config)} samples = one decision every {chunk_ms(config):.0f} ms")
print(f"quantization: {config['quantization']['weight_bits']}-bit weights, "
      f"{config['quantization']['activation_bits']}-bit activations, "
      f"{config['quantization']['input_dtype']} input")

# %% [markdown]
# ## 2. Prepare the data
#
# **The folder layout.** The label of a clip is the name of its folder:
#
# ```
# data/keywords_demo/
#     yes/*.wav  no/*.wav  up/*.wav  down/*.wav     one folder per keyword in the config
#     <other words>/*.wav                            every other folder counts as "unknown"
#     _background_noise_/*.wav                       long noise recordings: silence + augmentation
# ```
#
# `silence` can come from your own `silence/` folder; if there is none, silence clips are cut from the
# noise recordings at a random volume.
#
# **Getting demo data.** The next cell downloads the Speech Commands v0.02 archive (about 2.3 GB,
# [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and copies a small subset into that
# layout: every clip of each keyword, up to 200 clips of each other word as `unknown`, and the
# background-noise recordings. **Skip this cell if you have your own folder.**

# %%
import tarfile
import urllib.request

URL = 'https://download.tensorflow.org/data/speech_commands_v0.02.tar.gz'
ARCHIVE = pathlib.Path('data/speech_commands_v0.02.tar.gz')
PER_KEYWORD, PER_OTHER_WORD = None, 200      # None: keep every clip of a keyword

kept = {}
if not pathlib.Path(DEMO_DATA).exists():
    ARCHIVE.parent.mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        print('Downloading the Speech Commands archive (about 2.3 GB)...')
        urllib.request.urlretrieve(URL, ARCHIVE)
    with tarfile.open(ARCHIVE) as tar:
        for member in tar:
            parts = pathlib.PurePosixPath(member.name).parts
            if not member.isfile() or len(parts) != 2 or not parts[1].endswith('.wav'):
                continue
            folder = parts[0]
            limit = (None if folder == '_background_noise_' else
                     PER_KEYWORD if folder in config['keywords'] else PER_OTHER_WORD)
            if limit is not None and kept.get(folder, 0) >= limit:
                continue
            kept[folder] = kept.get(folder, 0) + 1
            target = pathlib.Path(DEMO_DATA) / folder / parts[1]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(tar.extractfile(member).read())
print(dict(sorted(kept.items())) if kept else f'{DEMO_DATA} already there')

# %% [markdown]
# **Splitting by speaker.** Clips of the same speaker are near-duplicates, so a random split of clips
# puts the same voice in training and test and inflates the score. The loader therefore assigns
# every file to train, validation or test by a hash of the part of its name before `_nohash_`
# (`<speaker>_nohash_<n>.wav`, the Speech Commands naming), and a speaker never appears in two
# splits. The split is the same on every run.
#
# - **train**: what the model learns from.
# - **validation**: used to pick the best epoch.
# - **test**: used once at the end for the number you report. The model never sees it, and unlike
#   the reference Speech Commands recipe the best epoch is *not* picked on it.
#
# **Balance.** The validation and test splits are balanced: `unknown` and generated `silence` are
# capped at the median keyword count, so a model that always answers "unknown" does not score well.
# Training is balanced differently: every epoch draws the same number of clips of each class, and
# upsamples the small ones.
#
# **What to look for.** Every class present in every split, and counts that are not wildly uneven.
# The test split of this demo has about 2,000 clips, so its accuracy carries an uncertainty of about a point.

# %%
set_random_seed(config['seed'])
data = load_dataset_from_config(config)
print('Classes:', data.labels)
for name in ('train', 'validation', 'test'):
    X, y = getattr(data, name)
    counts = np.bincount(y, minlength=data.num_classes)
    print(f'  {name:<10} {len(y):>5} clips  ' + ' '.join(f'{l}={c}' for l, c in zip(data.labels, counts)))

# %% [markdown]
# Here is one training clip of each class. The model reads exactly this: raw samples on one global
# scale, `(window, 1)`, with no spectrogram. Clips shorter than the window are zero-padded at the
# end.

# %%
fig, axes = plt.subplots(1, data.num_classes, figsize=(14, 2.2), sharey=True)
X_train, y_train = data.train
for c, ax in enumerate(axes):
    ax.plot(X_train[np.where(y_train == c)[0][0], :, 0], lw=0.4)
    ax.set_title(data.labels[c])
    ax.set_xticks([])
axes[0].set_ylabel('int16 samples')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Augment
#
# **What.** During training each clip is randomly changed on the fly: shifted in time, mixed with
# background noise at a random signal-to-noise ratio, made louder or quieter. Validation and test
# clips are left untouched.
#
# **Why.** A model trained on a few hundred clean recordings has only seen those. In a product the
# keyword arrives with room noise, at a different distance from the microphone, and at a different
# level. Augmentation shows the model that variety without recording more data. The `augmentations`
# list in the config chooses the steps and their strength; the file shipped with the example also
# has speed change and room echo, and you can add your own with `name: "module:factory"` (see
# `kws_augment.py`).
#
# **How to do it right.** Keep the augmentation close to your deployment: noise recordings from the
# environment the product listens in help more than generic ones.
#
# **What to look for.** The augmented copies differ from the original but stay recognisable, and
# they stay on the same int16 scale.

# %%
augment = build_pipeline(config['augmentations'], data.noise, sample_rate=config['audio']['sample_rate'])
print('Pipeline:', augment)

clip = X_train[np.where(y_train == 0)[0][0], :, 0]
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 4, figsize=(14, 2.2), sharey=True)
axes[0].plot(clip, lw=0.4); axes[0].set_title('original')
for i in range(1, 4):
    axes[i].plot(augment(clip, rng), lw=0.4); axes[i].set_title(f'augmented {i}')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Choose the model, and check it fits Pico first
#
# **What.** The model is a stack of state-space blocks whose size comes from the config: pick a
# `preset` (`small` or `base`, the pretrained architecture) or set `channels`, `subsampling` and
# `num_coeffs` yourself. The head has one output per class. To use your own architecture, name a
# function in `model.builder`.
#
# **Why check the fit now.** The whole model has to fit **one `TNP_R`**, Pico's recurrent processing
# element, and the pretrained `base` model is already close to its memory limit. Models only about
# 15% larger were rejected by the mapper in our tests. So a wider model that trains perfectly can
# still be undeployable. An *untrained* model can be converted and mapped, which takes about a
# minute, so find out before you train for hours.
#
# The chain below is the same one the trained model goes through at the end: stateful conversion,
# quantization, Akida conversion, mapping.
#
# **Pico's hardware limits.** The [Akida Pico capabilities](https://doc.brainchipinc.com/user_guide/hardware/pico.html)
# page lists what the mapper accepts. For a model made of `StatefulRecurrent` layers like this one:
#
# - **At most 8 `StatefulRecurrent` layers.** The head counts: the pretrained model has six blocks
#   plus the head, 7 of the 8, so you can add at most one more block.
# - **Subsampling of at most 4 per layer**, and at most 256 output channels per layer.
# - **The first layer takes 16-bit input up to 128 channels** (8-bit up to 256). Single-channel
#   audio is far inside that.
# - **A ReLU must be unbounded**, and only a `Dequantizer` (or `PicoPostProcessing`) may follow the
#   last recurrent layer, as the last layer of the model. The model built here already follows both.
# - **Memory.** On top of these, the mapper checks every layer's events, states, filters and time
#   constants against the SRAM sizes of the device. That is the limit `base` is close to.
#
# `kws_settings.py` does not check these for you, so the mapping below is where you find out.
#
# **What to look for.** `1` hardware sequence, `0` software sequences and `1 × TNP_R` in the mapping summary. If mapping raises an
# error, the message says which memory ran out: make the model smaller.

# %%
model = build_kws_model(data.num_classes, config)
print(f'{model.count_params():,} parameters | input {model.input_shape} | output {model.output_shape}')

q = config['quantization']
calibration = calibration_samples(*data.train, count=q['calibration_samples'],
                                  length=q['calibration_length'], seed=config['seed'])

untrained = to_akida(quantize_kws_model(to_stateful(model, config=config), calibration, config))
untrained.map(akida.PicoIP(), hw_only=True)          # raises an error if it does not fit one TNP_R
untrained.summary()
print(mapping_summary(untrained))

# %% [markdown]
# ## 5. Train
#
# **What.** Training uses the *kernelized* form of the model, which processes a whole window at once.
# The recipe is the reference one: AdamW with weight decay, a learning rate that warms up linearly
# and then decays on a cosine curve, and class-balanced epochs. At the end the **best epoch on the
# validation split** is restored.
#
# **Why from scratch.** The pretrained weights fit the pretrained architecture and its 12 classes.
# You can start from them for a model with the same architecture and a new head (the
# [guide](docs/customizing_the_kws_model.md) shows how), but a different architecture or very
# different audio means training from scratch.
#
# **How to do it right.** Watch the validation accuracy, not the training accuracy. If training
# keeps improving while validation does not, the model is memorising your clips: add data or
# augmentation.
#
# **How long it takes.** This demo is about 60,000 training steps: roughly an hour on a GPU (an RTX
# 2080 Ti). On a CPU allow most of a day (a step took about a second in our test of a smaller demo), so
# use a GPU if you have one (Colab provides one). For a shorter run set `epochs: 30` in the config: about
# 30 minutes, and about 2.5 points less accurate (see below).
#
# **What moves the accuracy.** We trained this recipe on the same four keywords and scored every
# variant on one shared test split, where `unknown` is a sixth of the clips (float model, whole
# clips): 30 epochs with 40 clips of each other word scored 88.5%; 200 clips of each other word,
# 89.1%; 100 epochs instead of 30, 90.2%; both, 91.6% (the setting used here). The run saved in
# this notebook scored 93.7% at those settings: it draws a different sample of other-word clips, and
# that choice alone moved the score by about two points. The amount of data per keyword mattered more: 250,
# 1,000 and every clip (about 3,200 each) per keyword scored 76%, 88% and 92 to 93%, each on its
# own test split. The `small` and `base` models scored alike at 1,000 clips. If your accuracy is low,
# collect more and more varied data (above all for `unknown`) and train for longer before making
# the model larger. Each figure is one run, so differences of a point are within the noise.
#
# **Skipping training.** Set `TRAIN = False` in the next cell to reuse `models/kws_demo.h5`, saved at the
# end of an earlier run of this notebook, and go straight to evaluation and conversion. That is handy
# when you are only changing the quantization settings: they do not affect training, so there is no
# need to wait for it again. It needs that file, so run the notebook once with `TRAIN = True` first.

# %%
TRAIN = True      # False: reuse models/kws_demo.h5 from an earlier run instead of training

if TRAIN:
    train_ds, steps_per_epoch = make_train_dataset(
        *data.train, batch_size=config['batch_size'],
        clips_per_class=config['clips_per_class'] or data.default_clips_per_class(),
        augment=augment, seed=config['seed'])
    val_ds = make_eval_dataset(*data.validation, batch_size=config['batch_size'])

    compile_model(model, steps_per_epoch * config['epochs'])
    train_model(model, train_ds, val_ds, steps_per_epoch, config['epochs'])
else:
    if not pathlib.Path('models/kws_demo.h5').exists():
        raise FileNotFoundError('models/kws_demo.h5 does not exist yet: run the notebook once with '
                                'TRAIN = True, which saves it in step 7')
    model = load_kws_model('models/kws_demo.h5', data.num_classes, config)

# %% [markdown]
# ## 6. Evaluate, convert and check every step
#
# From here the model goes through the same chain as in the
# [evaluation notebook](kws_notebook_evaluation.ipynb), which explains each conversion in more
# depth. Every stage is scored on the **test split**, so you can see where the score changes. Two numbers are
# reported: **accuracy**, and **macro-F1**, the mean over classes of each class's F1 score. Accuracy counts
# every clip equally, so with a dominant `unknown` class it can look fine while a keyword is missed;
# macro-F1 gives each class the same weight, so a weak keyword pulls it down. Watch both.
#
# **Float, kernelized.** The training result, scored on the held-out test split.

# %%
X_test, y_test = data.test
acc_kernelized, f1_kernelized = scores(y_test, predict_kernelized(model, X_test, batch_size=config['batch_size']))
print(f'float, kernelized: {acc_kernelized * 100:.2f}% accuracy, macro-F1 {f1_kernelized:.3f}  ({len(y_test)} test clips)')

# %% [markdown]
# **Stateful.** The same weights in the chunk-at-a-time form that Pico runs. The chunk comes from the
# config: the product of the model's subsampling factors. The conversion is exact, so the accuracy
# must match the line above.

# %%
stateful = to_stateful(model, config=config)
print('stateful input:', stateful.input_shape, ' output:', stateful.output_shape)
acc_stateful, f1_stateful = scores(y_test, predict_stateful(stateful, X_test))
print(f'float, stateful:   {acc_stateful * 100:.2f}% accuracy, macro-F1 {f1_stateful:.3f}')

# %% [markdown]
# **Quantization.** Post-training quantization with the recipe from the config, calibrated on audio
# cut from your **training** clips (the `calibration` array built above), the same number from every
# class, `unknown` and `silence` included. Calibration should cover every class and the noise you
# expect: a large drop here usually means it does not.
#
# **Calibration segments.** The config cuts 100 segments of 4,096 samples. The model is recurrent,
# and on an early, weakly trained version of this demo (76% float), segments of 1,024 samples (what
# the pretrained model's committed set uses) cut the quantized accuracy to between 53% and 60%. On a
# later, well-trained version, 1,024 and 4,096 samples gave the same quantized accuracy. So long
# segments are cheap insurance, not a requirement. That was one model each, so check the quantized
# accuracy of yours.

# %%
quantized = quantize_kws_model(stateful, calibration, config)
acc_quantized, f1_quantized = scores(y_test, predict_stateful(quantized, X_test))
print(f'quantized:         {acc_quantized * 100:.2f}% accuracy, macro-F1 {f1_quantized:.3f}')

# %% [markdown]
# **Akida.** Convert, map on a software Pico (or the Pico FPGA if one is attached) and score it. The
# Akida model runs one clip at a time in the simulator, so this is the slowest cell.

# %%
device = akida.devices()[0] if akida.devices() else None
model_akida = to_akida(quantized)
mapped = to_akida(quantized, device or akida.PicoIP())
mapped.summary()
print(mapping_summary(model_akida))
acc_akida, f1_akida = scores(y_test, predict_akida(model_akida, X_test))
print(f'Akida:             {acc_akida * 100:.2f}% accuracy, macro-F1 {f1_akida:.3f}')

# %% [markdown]
# ### Reading the results
#
# | Stage | What to expect |
# |---|---|
# | Float, kernelized | Your training result |
# | Float, stateful | The same (the conversion is exact) |
# | Quantized | Close to the float result. A large drop points at the calibration data |
# | Akida | Close to the quantized result. A large gap is a conversion or mapping problem |
#
# Macro-F1 follows accuracy when the classes are balanced. If it is clearly lower, some class is doing
# much worse than the rest: look at which one before trusting the accuracy.
#
# Here the macro-F1 follows the accuracy, because the test split has about the same number of clips
# of each of the six classes. If yours were clearly lower, some class would be doing much worse than
# the rest. The per-class report below shows where the remaining errors are. For a reference of what
# the pipeline gives on the full 12-class test set, see the [README](README.md).

# %%
print(f'{"stage":<22}{"accuracy":>10}{"macro-F1":>10}')
for name, acc, f1 in [('float, kernelized', acc_kernelized, f1_kernelized),
                      ('float, stateful', acc_stateful, f1_stateful),
                      ('quantized', acc_quantized, f1_quantized), ('Akida', acc_akida, f1_akida)]:
    print(f'{name:<22}{acc * 100:>9.2f}%{f1:>10.3f}')

# %% [markdown]
# **Which class is weak?** The per-class report of the float model on the test split. Expect the
# keywords and `silence` to score well and `unknown` to score lower: the demo keeps only 200
# clips of each other word, so the model has heard little of what "not a keyword" sounds like, and
# it is the class that is easiest to confuse with a keyword. More varied non-keyword speech in
# `unknown` is what improves it, and it is the first thing to check when macro-F1 lags accuracy.

# %%
from sklearn.metrics import classification_report

print(classification_report(y_test, predict_kernelized(model, X_test, batch_size=config['batch_size']),
                            target_names=data.labels, digits=3))

# %% [markdown]
# ## 7. Save what you need to deploy
#
# Keep the files that define the deployed model: the trained weights, the Akida model, the **class
# names** (the model only outputs numbers, so you need the list to turn a prediction back into a
# word) and the config you built it with.

# %%
out = pathlib.Path('models')
suffix = stage_suffix(config)
model.save(out / 'kws_demo.h5', include_optimizer=False)
quantized.save(out / f'kws_demo_stateful_{suffix}.h5', include_optimizer=False)
model_akida.save(str(out / f'kws_demo_stateful_{suffix}.fbz'))
(out / 'kws_demo_labels.json').write_text(json.dumps(data.labels) + '\n')
np.savez(out / 'kws_demo_calibration.npz', data=calibration)
print(sorted(p.name for p in out.glob('kws_demo*')))

# %% [markdown]
# ## Where next
#
# - **Run it on your own recordings:** put them in the folder layout above, point `data` and
#   `keywords` in [kws_config.yaml](kws_config.yaml) at them, and run `bash kws_custom.sh`: it
#   does everything in this notebook in one command and keeps the same file names.
# - **Run the model as Pico does**, on a stream with a trigger: see the
#   [evaluation notebook](kws_notebook_evaluation.ipynb).
# - **Why each choice is made**, what you can change and what it costs:
#   [Customizing the KWS model](docs/customizing_the_kws_model.md).
