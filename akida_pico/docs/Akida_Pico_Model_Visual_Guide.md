# Akida Pico: Model Visual Guide

BrainChip Holdings Ltd. · December 2026

A picture-first tour of the two Akida Pico reference models, `tenn_recurrent_sc12` (keyword spotting) and `tenn_recurrent_uored` (bearing fault classification). It answers one question: **what is inside these networks, and why is each part shaped the way it is?**

- **Audience:** ML engineers working with Akida Pico who want to understand or modify a model. It assumes you know what a convolution and a batch norm are, and no prior Akida or state-space knowledge.
- **How it relates to the other guides:** the [Model Development Guide](Akida_Pico_Model_Development_Guide.md) says *what to do* (workflow, limits, validation). This guide shows *what you are working on*. The [Training & Fine-Tuning Guide](Akida_Pico_Model_Training_and_Fine-Tuning_Guide.md) covers getting weights.
- **Where the numbers come from:** layer shapes and parameter counts were read from the Keras models built with `akida_models` and converted with `convert_to_stateful`. [Checking the numbers yourself](#checking-the-numbers-yourself) shows how to repeat that.

## 1. The big picture: one network, two forms

Every Pico model exists twice, with the same weights. You train the **kernelized** form on a GPU, where it sees a whole window at once. You deploy the **stateful** form, which sees 256 samples at a time and remembers the past in a small state.

![The kernelized form (Kernelized, Stride, BatchNorm, ReLU, Dropout per block, then a head and global average pooling) converted by convert_to_stateful into the stateful form (input projection, recurrent state, real part, output projection, ReLU per block, then a head and one output per chunk)](figs/model_two_forms.png)

How to read it:

- **Same stack, different block internals.** Both forms are a plain feed-forward stack of 6 blocks and a head (4 blocks and a head for UORED). Nothing skips or branches, which is a hardware requirement.
- **The orange box is the memory.** In the kernelized form it is one layer that convolves a whole window. In the stateful form it is a diagonal recurrence that carries 64 complex numbers forward from chunk to chunk.
- **Some layers disappear at conversion.** Stride, Dropout and the final pooling are removed. Batch norm is folded into the weights. The stride's time reduction moves into the output projection, so no separate layer subsamples.
- **The pooling you lose becomes your job.** Training averaged 64 steps into one prediction. On the device you get one output per chunk and average them yourself (section 6).

## 2. The two models side by side

| | `tenn_recurrent_sc12` | `tenn_recurrent_uored` |
| --- | --- | --- |
| Task | 12-class keyword spotting | 4 independent bearing-fault labels |
| Training window | 16,384 samples (about 1 s at 16 kHz) | 8,192 samples (about 195 ms at 42 kHz) |
| Blocks plus head | 6 + head | 4 + head |
| Channels per block | 8, 16, 32, 64, 96, 128 | 8, 16, 32, 64 |
| Stride per block | 4, 4, 2, 2, 2, 2 | 4, 4, 4, 4 |
| States per layer | 64 (32 coefficients × repeat 2) | 64 |
| Head output | 12 logits | 4 logits |
| Stateful parameters | about 46,000 (about 45 KB at int8) | about 16,500 (16.2 KB for the quantized model) |
| Chunk | 256 samples = 16 ms | 256 samples = about 6.1 ms |

### 2.1 Keyword spotting: `tenn_recurrent_sc12`

![SC12 architecture. Top: each block of the stateful model shows its input projection, 64-state recurrent layer and output projection, with the time steps and channels left after it. Bottom: tensor shape after each stage in the training view, from 16,384 by 1 down to 64 by 128, then the 64 by 12 head](figs/model_sc12_architecture.png)

- **Top row is what runs on Pico for each chunk.** Every block has the same three parts. Only the channel counts and strides differ.
- **Bottom row is the training view.** Time falls from 16,384 steps to 64 while channels rise from 1 to 128. The network trades time resolution for feature width, which is the same shape as a conventional audio CNN.
- **Six blocks, where four would reach one step.** The strides must multiply to 256, and with at most 4 per layer, four layers are enough (UORED does exactly that). SC12 uses six, with 4·4·2·2·2·2, which adds depth and width in blocks that run at 8 steps per chunk or fewer. The depth is a tuned design choice, not a requirement.
- **The head is the same machinery.** It has the same four steps but no batch norm and no ReLU, so it outputs raw logits.

### 2.2 Bearing fault classification: `tenn_recurrent_uored`

![UORED architecture, laid out like the SC12 figure: 4 blocks and a head, 8 to 64 channels, stride 4 in every block, 8,192 by 1 down to 32 by 64 in the training view, 4 logits](figs/model_uored_architecture.png)

- **Same recipe, smaller.** Four blocks at stride 4 give 4·4·4·4 = 256 with the fewest layers allowed.
- **Use a current `akida_models`.** An earlier UORED model subsampled by 8 in its first layer, and the mapping step rejected it. Release 1.14.0 still builds that older layout (a 4,096-sample input, five blocks, strides 8·4·2·2·2). The diagram shows the current design, with stride 4 in every block. If your model summary does not match it, check your `akida_models` version first.
- **Four logits, not a softmax.** The labels are independent (a bearing can show more than one fault), so the head output goes through a sigmoid per label and trains with binary cross-entropy.

## 3. Inside one block

The figure follows SC12 block 1 (8 to 16 channels, stride 4). Shapes are `(time steps, channels)` as built from `akida_models`.

![Block 1 of SC12 in kernelized form (Input 4096 by 8, Kernelized, Stride by 4, BatchNorm, ReLU, Dropout) and its stateful rewrite (Input 64 by 8, input projection with 512 parameters, recurrent layer with 128 parameters and a state loop, extract real part, output projection with 1,040 parameters, ReLU)](figs/model_block_anatomy.png)

The stateful block does four jobs in sequence:

| Step | Layer | What it does | Parameters in this example |
| --- | --- | --- | --- |
| 1 | `StatefulProjection` (input) | Mixes the 8 input channels into 64 hidden channels with the discretized input matrix B̂. No bias. | 8 × 64 = 512 |
| 2 | `StatefulRecurrent` | Updates 64 complex states with a diagonal matrix Â, one multiply per state. This is the only layer with memory. | 64 real + 64 imaginary = 128 |
| 3 | `ExtractToken` | Keeps the real part of each state. | 0 |
| 4 | `StatefulProjection` (output) | Mixes 64 states into the 16 output channels with C, adds the bias left by the folded batch norm, and takes every 4th step. | 64 × 16 + 16 = 1,040 |

Then a ReLU. In the equations, for each time step `t`:

```
h[t] = Â ⊙ h[t−1] + B̂ · u[t]      (Â is diagonal, so ⊙ is element-wise)
y[t] = C · Re(h[t])
```

Three design details follow from the structure and the code:

1. **Hidden size is a free choice, within hardware limits.** The 64 hidden channels per layer come from `num_coeffs` (32) × `repeat` (2). It is the width of both projections, so it multiplies directly into parameter count (section 7). 64 is the size validated on hardware.
2. **The recurrence is cheap.** Because Â is diagonal, the recurrent layer adds only 128 parameters per block however wide the block is.
3. **Training bakes in the window length.** `Kernelized` initializes `log_dt`, its time-step parameter, from the length of the layer's input (`log(1 / (L − 1))`). This is why the training window size is a design decision and not just a data-loading one. Treat it as a reason to keep the training window length consistent across experiments.

## 4. How time shrinks

![Time steps left in a 256-sample chunk after each block. Both models start at 256, drop by 4 twice to reach 16, then SC12 halves four times (8, 4, 2, 1) while UORED divides by 4 twice (4, 1)](figs/model_time_reduction.png)

Two rules produce this picture:

- **The chunk size is the product of all strides.** 4·4·2·2·2·2 = 256 and 4·4·4·4 = 256. That is what makes the last block output exactly one step per chunk.
- **No layer may stride by more than 4.** The mapping step rejects a larger value. Spread a reduction of 8 over two layers (4 then 2).

The first two blocks (stride 4 each) remove most of the time resolution: they take 256 steps down to 16 while holding only 8 and 16 channels. Later blocks see few steps but many channels.

## 5. Where the stride went

In the training form a separate `Stride` layer drops steps after the convolution. The stateful model has no such layer. The conversion gives the output projection a `subsample` factor instead, equal to the stride that followed the original layer. Block 1 shows it: its recurrence runs on its 64 input steps, and its output projection turns 64 steps into 16. So the recurrence still sees every step, and the reduction happens right after it.

## 6. Streaming

![Six consecutive 256-sample chunks of a raw signal, each fed to the same Pico model, with an orange state arrow from each chunk to the next. Each chunk yields one logit vector. A grey box below says that user code smooths the logits with a sliding mean, then applies softmax or sigmoid and trigger logic](figs/model_streaming.png)

- **Same weights, state handed along.** Each chunk is processed by the same model. The only thing that crosses a chunk boundary is the state (64 complex numbers per recurrent layer).
- **Memory is constant.** A one-second stream and a one-hour stream need the same RAM.
- **Averaging is yours.** SC12 is scored by averaging the 64 per-chunk logits of a one-second clip. A live system usually fires earlier on a shorter window. Average raw logits, not probabilities, then apply softmax (SC12) or sigmoid (UORED).
- **State needs managing.** Reset it between independent clips. In continuous use, expect the first few chunks after a segment boundary to be unreliable while the state settles.

## 7. Where the parameters live

![Stacked bars of stateful parameters per layer for SC12 (total 46,104) and UORED (total 16,440), split into input projection, recurrent state and output projection with bias. The recurrent state is a thin sliver in every bar](figs/model_param_budget.png)

What the bars say:

- **Projections are almost everything.** Each recurrent layer adds 128 parameters. SC12 has seven (six blocks and the head), so 896 of 46,104 (about 1.9%).
- **Cost follows channel count.** Parameters per block are about `64 × (in + out)` plus the 128 recurrent weights, so the wide late blocks cost the most. In SC12, blocks 4 and 5 plus the head hold about 74% of all parameters (34,144 of 46,104).
- **The head is not free.** The SC12 head reads 128 channels, so its input projection alone is 8,192 parameters. Its output projection is small (768) because there is no bias.
- **UORED is about 2.8 times smaller than SC12** (16,440 against 46,104) because it has fewer blocks and stops at 64 channels.

Counts are parameters at one byte each at int8. They leave out quantization scales and any hardware-side overhead, so treat them as a lower bound on model memory, not a measured footprint.

## 8. If you change it, what moves

| You change | What it moves | What to check |
| --- | --- | --- |
| Channels in a late block | Parameters and compute, roughly with in × out | Mapping step; accuracy per added parameter |
| Number of blocks | Parameters, depth, and the stride split needed to reach the chunk size | Strides still multiply to the chunk size, each at most 4 |
| Hidden size (`num_coeffs` × `repeat`) | Width of both projections, so parameters in every block | 64 is the hardware-validated size |
| Chunk size | Decision rate, latency, and the stride product | Power of 2; equals total subsampling |
| Training window | `log_dt` initialization and context during training | Kernelized and stateful scores can differ at chunk boundaries |
| Number of output classes | Head output projection only (64 per class) | Loss and aggregation match the task |
| Input channels | First input projection; also the packed-input mapping rule | The Model Development Guide's first-layer rule |

After any change, run convert, quantize and `map()` on `akida.PicoIP()` before training, as the Model Development Guide advises.

## Checking the numbers yourself

The shapes and counts in this guide come from the models themselves, so you can reproduce them in a few lines:

```python
import akida_models
from akida_models.tenn_recurrent.convert_recurrent import convert_to_stateful

model = akida_models.tenn_recurrent_sc12()          # kernelized form, input (16384, 1)
stateful = convert_to_stateful(model, 256)          # stateful form, input (1, 256, 1)
stateful.summary()                                  # layer shapes and parameter counts
```

Use `akida_models.tenn_recurrent_uored()` for the bearing fault model.

A few things to keep in mind when comparing:

- **Counts are structural.** They depend on the architecture, not on trained weights, and they are parameters at one byte each at int8. They leave out any quantization scales and hardware-side overhead, so treat them as a lower bound on model memory, not a measured footprint.
- **Float and quantized counts can differ slightly.** The diagram counts the float stateful UORED model (16,440 weights). The packaged quantized model is listed at 16,564 parameters (16.2 KB) in the [Model Development Guide](Akida_Pico_Model_Development_Guide.md). This guide does not break that small difference down.
- **Accuracy and power are elsewhere.** This guide contains no accuracy or power figures of its own. See the Model Development Guide for measured scores and the power model.

© 2026 BrainChip Holdings Ltd. All rights reserved.
