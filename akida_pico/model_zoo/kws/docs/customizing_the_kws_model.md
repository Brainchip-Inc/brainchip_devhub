# Customizing the Akida Pico keyword spotting model

This guide shows how to adapt the Pico keyword spotting (KWS) example to your own keywords: choose
the keyword set, prepare data, train or fine-tune, quantize, map to Pico and check the result. It
is a short path through BrainChip's *Model Training & Fine-Tuning Guide* and *Model Development
Guide*, which have the full detail ([pico_guide](https://github.com/Brainchip-Inc/pico_guide)).
Every step here has a script or a notebook in this folder: the guide explains what each one does
and why, so you can change it with confidence.

## Defaults, and what depends on what

Nothing below is a hard rule of the hardware. These are the values the pretrained model uses and
the ones the scripts start from. You change them in [`kws_config.yaml`](../kws_config.yaml), and the
training, conversion and evaluation scripts all read it. They depend on each other, so change them
together and re-check the result.

| Setting (config key) | Default | What it controls, and what to check when you change it |
| --- | --- | --- |
| `audio.sample_rate` | 16,000 Hz | What recordings are resampled to, and how long a chunk lasts (`chunk / sample_rate`). Pico only sees samples, so a different rate needs data at that rate. The pretrained weights were trained on 16 kHz audio, so use them with 16 kHz input only; another rate means training your own model (not tested here). |
| `audio.window` | 16,384 samples (about 1.02 s) | The length of one training clip. It must be a power of two and a whole number of chunks, and long enough to hold your keyword. |
| `model.subsampling` | `[4, 4, 2, 2, 2, 2]` | How much each block downsamples time. **Their product is the chunk**: the samples one streaming step consumes. Here it is 256, which at 16 kHz is one decision every 16 ms. A smaller chunk gives faster decisions; measure the mapping after changing it. |
| `model.preset`, `model.channels`, `model.num_coeffs` | `base` | The size of the network. See [Choosing a model size](#choosing-a-model-size). |
| `quantization.*` | 8-bit weights and activations, 16-bit input | The quantization recipe. Keep the input at 16 bits for raw audio: 8 bits discards most of its dynamic range. |
| `epochs`, `batch_size`, `clips_per_class` | 100, 128, the largest keyword class | The training recipe. The reference model used 200 epochs and 3,100 clips per class (the `--target-per-class` flag of `kws_train.py`). |

What the hardware does constrain is how big the mapped model can be: the whole network has to fit
one `TNP_R`. [Choosing a model size](#choosing-a-model-size) shows what that means in practice.

## The path at a glance

1. Define the keyword set.
2. Prepare the data.
3. Train from scratch, or fine-tune the zoo model.
4. Convert to stateful, calibrate and quantize.
5. Map to Pico and check accuracy at every stage.
6. Build the trigger logic and check false accepts on your own audio.

The notebook [`kws_notebook_training.ipynb`](../kws_notebook_training.ipynb) walks
through steps 1 to 5 with code you can run, and
[`kws_notebook_evaluation.ipynb`](../kws_notebook_evaluation.ipynb) goes through 4 to 6 on the
pretrained model.

## 1. Define the keyword set

The zoo model has 12 classes: 10 keywords, `silence` and `unknown`. Keep that structure for your
own model: *N* keywords, plus `silence` for background noise, plus `unknown` for everything else a
user might say. In the config these are `keywords`, `silence` and `unknown`.

- The `unknown` class is what stops ordinary speech from triggering a keyword. Give it a wide
  variety of words and speakers.
- Every extra keyword makes the task harder. Start with the fewest keywords that meet your product
  need.
- Choose keywords that sound different from each other and from common words.

Keeping the architecture and changing only the head (one output per class) keeps the model's
structure. Measure its cycles per chunk after mapping rather than assuming they match the zoo
model's.

## 2. Prepare the data

The model reads fixed windows of raw samples, `(N, window, 1)`, on one global int16 scale.
`kws_train_custom.py` builds these from a folder of `.wav` files (the folder layout is in the
[README](../README.md#train-on-your-own-recordings)): it resamples to `audio.sample_rate`, mixes to
mono and fits each clip to `audio.window`.

- **Clips.** Shorter clips are zero-padded at the end and longer ones cropped, keeping the last
  samples, as the Speech Commands recipe does.
- **Scale.** Keep samples in the int16 range and use one scale for the whole dataset. Do not
  normalise each clip to its own peak, because a live microphone has no per-clip peak to use.
- **Coverage.** Record each keyword from many speakers, at different distances from the microphone,
  and in the noise conditions of your product.
- **Silence and noise.** Build the `silence` class from real background audio from your target
  environment.
- **Unknown.** Include many other words and speakers. The public Speech Commands v0.02 dataset can
  supply `unknown` and `silence` examples alongside your own keywords.
- **Split by speaker,** never by random clips. Clips from one speaker are near-duplicates, so a
  random split inflates the score. Name files `<speaker>_nohash_<n>.wav` and the scripts keep each
  speaker in one split. Keep a validation set for choosing the best epoch and a separate test set
  you use once.
- **Balance the classes.** The reference recipe draws an equal number of clips per class each epoch,
  downsampling `unknown` and upsampling `silence`. Removing this cost about 2 points in one run, so
  check its effect on your data.
- **Augment.** The `augmentations` list in the config applies speed, time shift, room echo,
  background noise and gain to training clips only.

## 3. Train from scratch, or fine-tune

`kws_train_custom.py` trains from scratch with the reference recipe (AdamW, peak learning rate
0.01, cosine schedule with a short warm-up), picks the best epoch on the validation split and
reports accuracy on the held-out test split:

```bash
python kws_train_custom.py -c kws_config.yaml -s models/kws_custom.h5
```

Fine-tuning starts from the zoo weights and needs less data and time. Train from scratch if your
audio differs a lot from speech at 16 kHz, or if you change the architecture, because the weights
only fit the architecture they were trained with.

> **Starting points, not validated results.** The learning rates and epoch counts below are
> suggestions based on general practice. BrainChip has not published validated fine-tuning results
> for Pico models. Tune them on your own validation set.

```python
import tf_keras as keras
from akida_models.param_scheduler import CosineDecayWithLinearWarmup
from akida_models.training import RestoreBest

from kws_model import build_kws_model, load_kws_model

NUM_CLASSES = 8                                   # your keywords + silence + unknown

pre = load_kws_model("pretrained_models/tenn_recurrent_sc12.h5")     # the zoo model, 12 classes
model = build_kws_model(NUM_CLASSES)              # same architecture, new head
for layer in model.layers:                        # copy every block except the head
    if layer.name != "ssm_layer_head":
        layer.set_weights(pre.get_layer(layer.name).get_weights())

def compile_for(lr, steps):
    sched = CosineDecayWithLinearWarmup(lr, 0.025, steps)
    model.compile(
        optimizer=keras.optimizers.experimental.AdamW(learning_rate=sched, weight_decay=0.05),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[keras.metrics.SparseCategoricalAccuracy()])

def best_epoch():                                 # one per phase: it cleans up after itself
    return RestoreBest(model, monitor="val_sparse_categorical_accuracy")

# Phase 1: new head only
for layer in model.layers:
    layer.trainable = layer.name == "ssm_layer_head"
compile_for(1e-3, steps_per_epoch * 8)
model.fit(train_ds, validation_data=val_ds, epochs=8, steps_per_epoch=steps_per_epoch,
          callbacks=[best_epoch()])

# Phase 2: all layers, lower learning rate
for layer in model.layers:
    layer.trainable = True
compile_for(1e-4, steps_per_epoch * 20)
model.fit(train_ds, validation_data=val_ds, epochs=20, steps_per_epoch=steps_per_epoch,
          callbacks=[best_epoch()])

model.save("my_kws.h5", include_optimizer=False)
```

`train_ds` and `val_ds` yield batches of `(int16 windows, integer labels)`: the notebook builds
them with `make_train_dataset` and `make_eval_dataset` from `kws_custom_data.py`. The head is the
only layer with a new shape, so it starts from a fresh initialization. Evaluate the untouched zoo
model on your test set first. If your fine-tuned model does not beat that baseline, or a
from-scratch run on the same split, train from scratch.

### Choosing a model size

`model.preset` picks the size of the network, and `model.channels` sets the width of each block
yourself:

| Preset | Channels per block | Parameters (12 classes) |
| --- | --- | --- |
| `small` | 8, 16, 16, 32, 48, 64 | 26,464 |
| `base` | 8, 16, 32, 64, 96, 128 | 47,584 (the pretrained model) |

`small` is a starting point that was not trained or benchmarked for this example: measure its
accuracy and cost on your data. There is no larger preset because the mapped model has to fit one
`TNP_R`, and `base` is already close to that limit. Widening the same architecture was rejected by
the software Pico mapper from 55,000 parameters up, because the `TNP_R` ran out of TSRAM (see
[`.claude/knowledge/akida.md`](../../../../.claude/knowledge/akida.md) for the measurements). So
check every architecture you define by mapping it, as the notebook does, before you train it for
long:

```python
model_akida.map(akida.PicoIP(), hw_only=True)    # raises an error if it does not fit one TNP_R
```

Memory is not the only limit. The [Akida Pico capabilities](https://doc.brainchipinc.com/user_guide/hardware/pico.html)
page lists the structural ones, and `kws_settings.py` does not check them for you:

- At most **8** `StatefulRecurrent` layers. The head counts: the pretrained model has six blocks
  plus the head, so 7 of 8, and you can add at most one more block.
- Subsampling of at most **4** per layer, and at most 256 output channels per layer.
- A first layer with 16-bit input takes up to 128 channels (8-bit up to 256). Single-channel audio
  is far inside that.
- A ReLU must be unbounded, and only a `Dequantizer` (or `PicoPostProcessing`) may follow the last
  recurrent layer, as the last layer of the model. If you bring your own builder, keep to that.

`mapping_summary` in `kws_eval.py` reports where a model ends up after mapping on the software Pico:
the number of hardware and software sequences (you want `0` software ones), the program size and the
processing elements used. The pretrained model gives one hardware sequence on one `TNP_R`.

## 4. Convert, calibrate and quantize

`kws_convert.py` does the three conversions and writes a file for each:

```bash
python kws_convert.py -c kws_config.yaml -l models/kws_custom.h5 \
    --calibration models/kws_custom_calibration.npz
```

In Python, the same steps are:

```python
import numpy as np
from kws_settings import load_config
from kws_model import to_stateful, quantize_kws_model

config = load_config("kws_config.yaml")
stateful = to_stateful(model, config=config)                 # streams one chunk at a time

# Calibration: segments cut from the middle of training clips (kws_train_custom.py saves them)
samples = np.load("models/kws_custom_calibration.npz")["data"]
quantized = quantize_kws_model(stateful, samples, config)    # the config's quantization recipe
```

Calibrate on your own data, covering every keyword, `silence` and `unknown`, and the noise
conditions you expect. The calibration file committed for the zoo model does not represent your
data.

**Calibrate on every class, and prefer long segments.** The calibration set takes the same number of
segments from each class, `unknown` and `silence` included, so each kind of audio sets the
activation ranges equally. The config's default is segments of 4,096 samples (the zoo model's
committed set uses 1,024). On a weakly trained demo model, a float accuracy of 76% fell to 53 to
60% with 1,024-sample segments and stayed at 73 to 75% with 4,096 or more. On a later version of the demo,
trained on all of its keyword clips (92.9% float), both lengths scored 92.3% after quantization. That is one
model each, so check the quantized accuracy on yours; we think the state of the recurrent layers
needs time to build up to its normal range, but we have not tested that.

## 5. Map to Pico and check each stage

```python
import akida, cnn2snn
model_akida = cnn2snn.convert(quantized)
model_akida.map(akida.devices()[0], hw_only=True)    # akida.PicoIP() without the board
model_akida.summary()                                # expect 1 sequence, 1 x TNP_R
```

Score the same held-out clips at four stages and compare them in one table. `kws_eval.py -c
kws_config.yaml -l <model>` does this on your test split for each file `kws_convert.py` wrote:

| Stage | Expect |
| --- | --- |
| Float, kernelized | Your training result |
| Float, stateful | Within about 1 point of the stage above |
| Quantized, 8-bit stateful | A drop of about 0.3 to 1 point on the zoo model |
| Akida, mapped | Within about 0.3 point of the quantized score |

These are the sizes of the gaps seen on the zoo model; your data may differ. Score each clip by
averaging the model's per-chunk logits over the clip and taking the argmax (64 logit vectors per
clip with the default chunk). Do not average softmax probabilities.

A large drop at the quantized stage usually means the calibration data does not match your
deployment audio. A large drop at the mapped stage is a conversion or mapping problem; please
report it to BrainChip.

## 6. Trigger logic and false accepts

A live system does not wait for a full clip. It runs one chunk at a time and applies its own logic
to the per-chunk outputs.

1. Call `model_akida.forward` once per chunk, with input shape `(1, 1, chunk, 1)` as int16. The
   state is carried between calls.
2. Smooth the logits with a sliding mean, then apply softmax.
3. Fire when a keyword's smoothed probability passes a threshold for a number of consecutive
   chunks.

The threshold and the smoothing window set the balance between false accepts and false rejects.
Choose them on your own recordings: record hours of realistic background audio, count the false
accepts, and measure how often real keywords are missed. The accuracy figure on a benchmark clip
set does not tell you the false-accept rate of a product. The evaluation notebook shows the
streaming loop.

For the zoo model on the Pico FPGA, one chunk takes about 1.45 ms against a 16 ms period (the
measured latency is in the README). Measure your customized model's cycles after mapping it, with
`kws_benchmark.py` or the method in the Model Development Guide.

## What to expect

- **Your data decides the accuracy.** The zoo figures (about 94 to 96% on Speech Commands, 12
  classes) do not transfer to other keywords or noise.
- **Runs vary.** Two identical training runs can differ by 1 to 1.5 points, so compare designs over
  several seeds before drawing conclusions.
- **Keywords are set at build time.** Pico does not train. Changing a keyword means retraining
  off-device, then quantizing again and reloading the whole model.
- **BrainChip does not guarantee accuracy on customer data.** This guide shows the flow and the
  checks.

## Where to go next

- The [Model Training & Fine-Tuning Guide](https://github.com/Brainchip-Inc/pico_guide/blob/main/customer/Akida_Pico_Model_Training_and_Fine-Tuning_Guide.md):
  full data preparation, evaluation protocol, architecture changes and troubleshooting.
- The [Model Development Guide](https://github.com/Brainchip-Inc/pico_guide/blob/main/customer/Akida_Pico_Model_Development_Guide.md):
  hardware limits, validation at every stage, deployment and power measurement.
- The [MetaTF documentation](https://doc.brainchipinc.com/index.html) and the
  [bc_cloud_pico](https://github.com/Brainchip-Inc/bc_cloud_pico) KWS notebook, which runs the
  pipeline end to end on the Akida Pico FPGA cloud platform.
