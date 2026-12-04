# Akida hardware knowledge base

How Akida hardware and its toolchain actually behave: facts that matter when building,
mapping and explaining models, and that are easy to get wrong. It is loaded into every
Claude session through `CLAUDE.md`, and written for developers too, so entries can move
into tutorials as they are.

**Rules for entries**
- Tag the platform: **[Akida 1]**, **[Akida 2]** or **[both]**.
- Give a source: a link to the official docs, *BrainChip engineering* (with date) for
  knowledge passed on directly, *measured* (with the example) for results from this
  repo, or a file in this repo.
- Mark anything not yet confirmed as **(unconfirmed)**, and say what would confirm it.
- When Claude is corrected about Akida, the correction is added here in the same PR as
  the fix. General Akida behaviour only; example-specific findings stay in the example.

---

## Input layer (dedicated input processor)

**[both] The first layer of a model usually runs on a dedicated input processor, not on
a standard NP.** It appears as
[`InputConvolutional`](https://doc.brainchipinc.com/api_reference/akida_apis.html#akida.InputConvolutional)
in Akida 1 and
[`InputConv2D`](https://doc.brainchipinc.com/api_reference/akida_apis.html#akida.InputConv2D)
in Akida 2. Internally it is called the HRC ("high-resolution convolution"; the exact
expansion is unconfirmed). In mapping statistics it counts as a single NP, but it is a
separate unit, and no mapping mode can spread it over more hardware.
*Source: BrainChip engineering, 2026-10-09.*

**[both] It was designed for dense image input.**
- It takes 1-channel (greyscale) or 3-channel (RGB) input.
- It accepts uint8 inputs. It is the only layer that does on Akida 1: see
  [Input ranges](#input-ranges).
- It is a conventional convolution and **does not exploit sparsity**. Its cost depends
  on kernel size, input size and number of filters, not on how many inputs are zero.
- In most image models it does a small share of the work: its input has few channels
  and it usually has few filters, even though its spatial size is the largest in the
  network. A large kernel over a large input can change that. In
  `akida1/model_zoo/uored_vafcls` a 7 × 7 stem over a 300 × 140 input is the slowest
  layer (measured, AKD1500, 2026-10-08).

*Source: BrainChip engineering, 2026-10-09; measured as noted.*

**[both] It sets a hard limit on the second input dimension: 256 on Akida 1, 384 on
Akida 2.** Standard NPs have a smaller per-NP limit on the second dimension (32 on
Akida 1, 64 on Akida 2), but a standard layer can be split spatially across several NPs,
up to the number available, so in practice the input layer's limit is the one that
constrains input shapes. That is why `uored_vafcls` frames its input as 300 × 140 rather
than 140 × 300, and why the planned Akida 2 segmentation example feeds a 384 × 768 image to
Akida transposed, as 768 × 384.
*Source: BrainChip engineering, 2026-10-09.*

## Input ranges

**[Akida 1] Standard NPs take 4-bit unsigned inputs (0–15).** At the Python level the
values are passed as uint8 (the type isn't enforced there), but values above 15 make the
hardware raise errors. **(unconfirmed:** whether every path raises an error, or some
saturate silently. A deliberate out-of-range test on AKD1500 would settle it.)
*Source: BrainChip engineering, 2026-10-09.*

**[Akida 2] Standard NPs take int8 inputs**, signed so that layers can receive the output
of non-ReLU activations.
*Source: BrainChip engineering, 2026-10-09.*

## Sparsity

**[both] Standard NPs process events, i.e. non-zero activations.** A layer's cost scales
with how many of its inputs are non-zero, so activation sparsity saves both time and
energy. Benchmarks must therefore use real inputs: random or synthetic data drives
unrepresentative activity and gives misleading timings. The input layer is the
exception (see above).
*Source: akida1/README.md, "The technology"; benchmark notebooks in this repo.*

**[Akida 2] Activity regularization raises sparsity and cuts latency, but the training
recipe has to be found per model.** Both Akida 2 sparse variants use Hoyer-Square on
every ReLU (`brainchip_utils.training_utils.HoyerSquare`), but they needed different
recipes:

| | Regularizer in QAT? | Sparsity, dense → sparse | Akida acc., dense → sparse | HwPr cycles |
| --- | --- | --- | --- | --- |
| Speech Commands 8-bit (1e-4) | yes | 44.81 % → 75.01 % | 95.77 % → 93.69 % | −31 % |
| Speech Commands 4-bit (2e-5) | yes | 50.49 % → 70.00 % | 94.67 % → 93.37 % | −15 % |
| PlantVillage 8-bit (2e-6) | no | 29.04 % → 45.03 % | 99.43 % → 99.28 % | −15 % |
| PlantVillage 4-bit (2e-6) | no | 33.69 % → 48.90 % | 98.97 % → 97.88 % | −17 % |

- Post-training quantization of a regularized model can fail outright: PlantVillage at
  strength 1e-4 went from 75.1 % float to 1.6 % after 8-bit PTQ. So QAT is used at 8
  bits as well. *Source: BrainChip engineering (repo owner), 2026-10-16; measured.*
- Keeping the regularizer during QAT worked for Speech Commands: 8-bit QAT accuracy was
  at or above the regularized float model's (QAT without it wasn't tried there). On
  PlantVillage it lost 0.1–0.65 points against PTQ at every strength tried (5e-7 to
  1e-5), so the 99 % target was only met with QAT *without* the regularizer. The
  sparsity from float training mostly survived that (47.5 % after PTQ, 45.0 % after QAT,
  at 2e-6).
- **Not a general conclusion** (repo owner, 2026-10-19). Keep comparing strategies on
  the next sparse models (regularizer in QAT or not, PTQ or QAT, strength per bit
  width) before writing one-size-fits-all guidance.
- During QAT a `QuantizedReLU` outputs a quantizeml `FixedPoint`, so a custom
  activity regularizer must convert it with `to_float()`, as `HoyerSquare` does.

*Source: measured on the Akida 2 FPGA, 2026-10-16 to 2026-10-19 (HUB-21), values from
each example's `docs/metrics.json`; sweep trials in the HUB-21 PR.*

## Mapping modes

**[both] `akida.MapMode` has three strategies.**
- `Minimal`: the fewest NPs that hold the model.
- `AllNps`: as many NPs as possible while keeping the minimum number of passes.
- `HwPr` (hardware partial reconfiguration): splits the model into several passes so
  each layer can use more NPs. The weights are reloaded between passes on every
  inference.

*Source: `.claude/commands/model-zoo-eval-example.md`; akida1/README.md.*

**[Akida 1] HwPr needs AKD1500.** AKD1000 does not support it.
*Source: akida1/README.md, chips table.*

**[Akida 2] Both Akida 2 platforms support HwPr:** AKD2500 and the Akida 2 FPGA.
*Source: BrainChip engineering, 2026-10-09.*

**[Akida 1] Which mode is fastest depends on the model.**
- `AllNps` traded power for time in the examples measured here: more power, less time,
  about the same dynamic energy per inference. *Source: measured: `uored_vafcls`
  (2026-10-08) and `arrhythmia_classification` benchmark notebooks.*
- `HwPr` gave a strong advantage for most model zoo models on AKD1500. Only a few of
  the smallest showed no gain, or rarely a loss. *Source: BrainChip internal
  benchmarking of the Akida 1 model zoo, 2026.*
- For a small model that already fits in a single pass, reloading weights between
  passes can cost more than the per-layer gain: in `uored_vafcls`, `HwPr` was slower
  than `AllNps` and used more energy. *Source: measured, AKD1500, 2026-10-08.*
- Across this repo's Akida 1 examples, `HwPr` was fastest and used the least energy for
  the AkidaNet image models (`vww`, `plant_village`, and every `imagenet_akidanet`
  variant). For the small models it either lost outright (`speech_commands`: about 4.5×
  slower than `AllNps`) or was slightly faster but used more energy
  (`arrhythmia_classification`). So benchmark all three modes; don't assume.
  *Source: measured, AKD1500, 2026-10-09 (#58); numbers in each example's `metrics.json`.*

## Platforms and clocks

| | NPs | HwPr | Clock | Notes |
| --- | --- | --- | --- | --- |
| AKD1000 [Akida 1] | 80 | no | 300 MHz | |
| AKD1500 [Akida 1] | 32 | yes | 400 MHz | reference chip for Akida 1 numbers in this repo |
| AKD2500 [Akida 2] | | yes | 1 GHz target | pre-production; the clock may change |
| Akida 2 FPGA [Akida 2] | 24 (6 nodes) | yes | 25 MHz | current Akida 2 benchmark platform; no power measurement |
| Pico FPGA [Pico] | 1 × `TNP_R` used by KWS (total unconfirmed) | unconfirmed | 50 MHz | only Pico benchmark platform in this repo; no power measurement |

**[both] A node is 4 NPs.** Akida 2 hardware is often described in nodes, so the
6-node FPGA has 24 NPs.

*Source: akida1/README.md; `brainchip_utils/hardware_utils.py` (`AKIDA_CLOCKS_HZ`);
BrainChip engineering, 2026-10-09 (Akida 2 HwPr, nodes and NP counts); Pico row:
`akida_pico/model_zoo/kws/kws_benchmark.py` (`FPGA_CLOCK_HZ`) and its `docs/metrics.json`.*

## Akida Pico

**[Pico] Pico is delivered as IP, and the Pico FPGA is the only platform benchmarked in this
repo.** It runs at 50 MHz and has no power measurement, so Pico results are latency only.
*Source: `akida_pico/docs/README.md.template`; `akida_pico/model_zoo/kws/kws_benchmark.py`.*

**[Pico] The processing element is the `TNP_R`, and the KWS model maps to one.** The
whole model runs as a single hardware sequence on one `TNP_R`, so there are no mapping modes
to compare. `model.map(device, hw_only=True)` is expected to report 1 sequence and 1 `TNP_R`.
*Source: measured, Pico FPGA, `akida_pico/model_zoo/kws` (`kws_notebook_evaluation`).*

**[Pico] Latency follows from cycles, not from the clock.** The cycles per chunk come from
`model.metrics['inference_clk']` divided by the number of chunks, and latency is cycles ÷
clock. The KWS model's 256-sample chunk at 16 kHz is a 16 ms decision period, and it
runs in 1.448 ms per chunk at 50 MHz.
*Source: measured, Pico FPGA, `akida_pico/model_zoo/kws/docs/metrics.json`.*

**[Pico] Models read raw 1-D input and carry state between chunks.** Training uses the
kernelized state-space form; conversion to the stateful form (`convert_to_stateful`) is
exact and takes one chunk per call. Quantization is post-training with `quantizeml`
(8-bit weights and activations, 16-bit input for raw audio).
*Source: `akida_pico/model_zoo/kws/docs/README.md.template`.*

**[Pico] A model has to fit one `TNP_R`, and the KWS model is already close to the limit.**
In the software Pico mapper (`akida.PicoIP()`, `map(..., hw_only=True)`, akida 2.19.1), the
mapper checks the model against two memories of the `TNP_R` and raises a `RuntimeError` when
either is exceeded. Widening the channels of the KWS architecture (12 classes, 6 SSM blocks):

| Parameters | Channels per block | Result |
| --- | --- | --- |
| 26,464 | 8, 16, 16, 32, 48, 64 | maps: 1 sequence, 1 `TNP_R` |
| 47,584 (the pretrained model) | 8, 16, 32, 64, 96, 128 | maps: 1 sequence, 1 `TNP_R` |
| 54,976 | 16, 32, 64, 64, 96, 128 | rejected: TSRAM 911 words, limit 892 |
| 56,032 | 8, 16, 32, 64, 128, 160 | rejected: TSRAM 920 words, limit 892 |
| 63,424 | 16, 32, 64, 96, 128, 128 | rejected: TSRAM 983 words, limit 892 |
| 92,992 | 16, 32, 64, 128, 192, 256 | rejected: TSRAM 1,235 words (limit 892), FSRAM 11,144 words (limit 8,192) |

The limits are the mapper's own: TSRAM 892 51-bit words and FSRAM 8,192 64-bit words per
`TNP_R`. So there is little headroom above the pretrained model, which is why the KWS example
has a `small` and a `base` preset and no larger one. The same measurements mapped a smaller
chunk (subsampling `[4, 4, 2, 2, 2, 1]`, 128 samples per call) and a shorter window (8,192
samples) of the `base` model to 1 sequence and 1 `TNP_R` as well.
*Source: measured, software Pico mapper, `akida_pico/model_zoo/kws` (`kws_model.py`
architectures). **(unconfirmed:** whether the Pico FPGA's `TNP_R` has the same limits, and which
of the memory limits scales with channels or with state size; mapping the same models on the
FPGA, or BrainChip engineering input, would settle both.)*

**[Pico] Structural limits of the recurrent layers.** Besides the memory checks above, the
[Akida Pico capabilities](https://doc.brainchipinc.com/user_guide/hardware/pico.html) page (MetaTF
2.19.3) limits a model of `StatefulRecurrent` layers to:
- at most 8 `StatefulRecurrent` layers;
- only a `Dequantizer` or `PicoPostProcessing` after the last of them, as the last layer;
- an unbounded ReLU, if the layer has one;
- a first layer with 16-bit inputs of up to 128 channels (8-bit: up to 256), the packed input row
  (channels × bits) filling a power-of-2 number of 32-bit words of at most 512 bytes. MetaTF does
  not pad the channels for you;
- subsampling of at most 4 and at most 256 output channels per layer, and the same number of
  "stateful channels" in every layer (the page doesn't say which parameter that is);
- 8, 28 or 32-bit outputs from the last recurrent layer.

CNN2SNN and the simulator don't enforce them; they are checked when the model is mapped, on a real
or virtual device. The pretrained KWS model has seven recurrent layers in its Akida form (six
blocks and the head), so by the first rule one more block would still map. **(unconfirmed:** that
an eight-layer model maps. Mapping one on `akida.PicoIP()` would confirm it.)
*Source: the capabilities page above; layer count measured on the pretrained model
(`akida_pico/model_zoo/kws`).*

**[Pico] Calibrate recurrent models on long segments.** Post-training quantization of a stateful
KWS model lost most of its accuracy when calibrated on short segments. The demo model of the
Pico KWS training notebook (the `small` preset, 6 classes, float accuracy 76% on a 100-clip test
split) quantized to:

| Calibration set | Quantized accuracy |
| --- | --- |
| 100 × 1,024 samples, from the middle of training clips | 53 % (58 % in the notebook run) |
| 500 × 1,024, middle | 58 % |
| 100 × 1,024, random position | 60 % |
| 100 × 4,096, middle | 75 % (73 % in the notebook run) |
| 500 × 4,096, random position | 75 % |
| 100 whole 16,384-sample clips | 75 % |

So on that model the length of the segments mattered, and their number and position did not.
That model was under-trained, though (76 % float, 250 clips per keyword). On the same demo
retrained on every clip of its four keywords (92.9 % float, 1,762 test clips), 100 segments of
1,024 samples and of 4,096 both gave **92.3 %** after quantization, and the pretrained model's
committed 1,024-sample set loses only 0.4 points. So short segments are not a general problem:
the loss showed on a weakly trained model. The KWS custom pipeline still defaults to 4,096 as
cheap insurance. Calibration segments are also taken in equal numbers from every class, `unknown`
and `silence` included; that made no measurable difference on the retrained demo (92.1 % against
92.3 % with random clips, four clips out of 1,762).
*Source: measured, one model per row and one seed, `akida_pico/model_zoo/kws`
(`kws_notebook_training`, `quantization.calibration_length`), December 2026. **(unconfirmed:**
why short segments hurt the weak model. We think the recurrent state needs time to build up to
its normal range; checking the activation ranges per segment length, or repeating this on other
under-trained models and seeds, would settle it.)*

**Not yet recorded (unconfirmed; BrainChip engineering input would settle each):**
how many `TNP_R` the FPGA has, and how a `TNP_R` relates to an Akida 2 NP; whether Pico has a
HwPr equivalent; what the TSRAM and FSRAM hold and which model dimensions use them; input-size
limits; silicon status and target clock; power or energy figures.

## Graph constraints

**[both] An Akida graph cannot contain a reshape.** Reshape the input in the data
pipeline instead, so the deployed model receives an already-shaped tensor.
*Source: `akida1/model_zoo/uored_vafcls` data and model docstrings.*

**[Akida 1] Global average pooling needs at least 3 columns at its input.** That limits
how much pooling can come before it.
*Source: `akida1/model_zoo/uored_vafcls/uored_vafcls_model.py` docstring.*

## Backbones and blocks

**[both] Separable convolutions: fused on Akida 1, two layers on Akida 2.**
- On Akida 1 a depthwise-separable convolution is a single fused layer
  (`SeparableConv2D`). It can't have a ReLU between its depthwise and pointwise parts.
- On Akida 2 the depthwise convolution is a distinct layer (`DepthwiseConv2D` followed by
  a pointwise `Conv2D`), so a block can have a ReLU after the depthwise layer as well, as
  in MobileNet.
- Without that ReLU the depthwise outputs are dense, and the pointwise layer that takes
  them processes more events (see [Sparsity](#sparsity)). Adding it should make Akida 2
  models faster, and it's one reason MobileNet runs faster than AkidaNet there. The risk
  is accuracy, possibly because quantization gets harder.
- `akida_models` factories don't add it. Under `set_akida_version(AkidaVersion.v2)`,
  `separable_conv_block` (with `fused=False`) and models built from it, such as
  `ds_cnn_kws` and `akidanet_imagenet`, still go depthwise → pointwise → BN → ReLU, with
  nothing in between. Adding the ReLU means defining the block locally.

- **Measured** on Akida 2 Speech Commands (DS-CNN, #101 / PR #107):
  - With the ReLU, the pointwise layers' input sparsity rose from 11–30 % to 52–60 %
    (8-bit).
  - Projected AKD2500 latency fell 8–11 % (8-bit) and 19–23 % (4-bit) in every mapping
    mode, with the same NP counts.
  - 8-bit accuracy was unchanged. 4-bit QAT lost 0.23 points, after raising the QAT
    learning rate from 1e-4 to 1e-3 (it lost 0.65 at 1e-4). That's within run-to-run
    noise.

*Source: BrainChip engineering (repo owner), 2026-10-10; layer structure checked with
akida_models 1.14.0; measured on the Akida 2 FPGA, 2026-10-10
(`akida2/model_zoo/speech_commands/docs/metrics.json`).*

**[Akida 2] Prefer an ImageNet-pretrained MobileNet (V1) backbone to AkidaNet.**
AkidaNet (`akida_models.akidanet_imagenet`) was designed around Akida 1. On Akida 2, an
off-the-shelf `tf_keras.applications.mobilenet.MobileNet` with ImageNet weights is
expected to do better, and `akida2/model_zoo/vww` uses one (#26). Build it as
`vww_model.py` does: `include_top=False, pooling='avg'`, then
`quantizeml.models.transforms.insert_rescaling(scale=1/127.5, offset=-1)`, so the model
still takes uint8 inputs. So an Akida 2 example
ported with an AkidaNet backbone is a candidate for a follow-up improvement that swaps in
MobileNet at the same alpha and resolution. Port first as the source has it, then raise
the swap as its own ticket in the Akida 2 model zoo epic, as #99 does for
PlantVillage.

**Measured** on PlantVillage, alpha 0.5, 224 × 224 (#99):

| | AkidaNet | MobileNet |
| --- | --- | --- |
| HwPr projected latency (AKD2500) | 6.870 ms (8-bit), 8.324 ms (4-bit) | 5.784 ms (8-bit), 4.802 ms (4-bit) |
| Minimal projected latency (AKD2500) | 11.483 ms (8-bit), 12.254 ms (4-bit) | 7.872 ms (8-bit), 8.621 ms (4-bit) |
| Accuracy: float / 8-bit / 4-bit QAT | 99.67 % / 99.63 % / 99.65 % | 99.61 % / 99.43 % / 98.97 % |

- MobileNet is 16–42 % faster depending on mapping mode and bit width.
- It's also smaller: no 512-unit dense layer, which made no accuracy difference here.
- It lost accuracy in quantization: 0.2 points at 8 bits and 0.7 at 4 bits. A higher QAT
  learning rate made 4-bit worse here, unlike on Speech Commands.
- So expect a speed gain, but check quantized accuracy.

*Source: BrainChip engineering (repo owner), 2026-10-10; `akida2/model_zoo/vww` (#26);
measured on the Akida 2 FPGA, 2026-10-10 (`akida2/model_zoo/plant_village/docs/metrics.json`
after #99, AkidaNet values from before it).*

## Toolchain

**[both] The default `cnn2snn` context is Akida 2.** Akida 1 model construction and
conversion must be wrapped in `set_akida_version(AkidaVersion.v1)`, or the wrong
architecture is built silently.
*Source: `.claude/commands/model-zoo-eval-example.md` (verified against akida_models 1.14.0).*

**[both] The quantization route differs by platform.**
- Akida 1 uses `cnn2snn.quantize`: 4-bit weights and activations, with an 8-bit first
  layer, usually followed by quantization-aware training.
- Akida 2 uses `quantizeml`, defaulting to 8 bits, where post-training quantization
  alone should come close to float accuracy, without QAT. *Source: BrainChip
  engineering, 2026.*

The model-building defaults also differ: fused versus split separable convolutions,
global average pooling before versus after ReLU, ReLU6 versus ReLU3.75. The verified
table is in `.claude/commands/model-zoo-eval-example.md`.
*Source: that table; akida1/README.md.*

**[Akida 2] PyTorch models reach Akida through ONNX and `onnx2akida`.**
`onnx2akida.convert` returns a hybrid model (Akida parts plus CPU parts) and a
compatibility report. *Source: measured with onnx2akida 0.7.0 (2026-10-09), PR #82.*

**[Akida 1] The ONNX route is, in practice, Akida 2 only.** In that pipeline the
quantized model is held in ONNX form, and there is currently no way to run
quantization-aware training on it. Without QAT, post-training quantization is the only
option, which in practice means 8 bits, and that is Akida 2. Akida 1's 4-bit weights and
activations need QAT to recover accuracy. So a PyTorch model targeting Akida 1 would
have to be rebuilt in Keras and go through `cnn2snn` with QAT.
*Source: BrainChip engineering, 2026-10-09.*

Version constraints between torch, TensorFlow and `onnx2akida` are in the README, under
Requirements → "PyTorch and TensorFlow in one environment".
