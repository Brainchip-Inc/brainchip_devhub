<img src="../../../docs/assets/0.-BC-dev-hub-LOGO-flicker.svg" alt="BrainChip Dev Hub" width="200"/>

# Visual Wake Words (VWW)

## Model Card

<table>
  <thead>
    <tr>
      <th>Float acc.</th>
      <th>QAT acc.</th>
      <th>Akida acc.</th>
      <th>Sparsity</th>
      <th>Params</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">89.33%</td>
      <td align="center">88.54%</td>
      <td align="center">88.42%</td>
      <td align="center">52.24%</td>
      <td align="center">226,906</td>
    </tr>
  </tbody>
</table>

**AKD1500 hardware benchmark**

<table>
  <thead>
    <tr>
      <th>Mapping</th>
      <th>NPs</th>
      <th>Passes</th>
      <th>Cycles</th>
      <th>Latency (ms)</th>
      <th>Total Power (mW)</th>
      <th>Total Energy (mJ/inf)</th>
      <th>Dyn. Power (mW)</th>
      <th>Dyn. Energy (mJ/inf)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Minimal</td>
      <td align="center">17</td>
      <td align="center">1</td>
      <td align="center">3210855</td>
      <td align="center">8.027</td>
      <td align="center">137.2</td>
      <td align="center">1.112</td>
      <td align="center">25.2</td>
      <td align="center">0.204</td>
    </tr>
    <tr>
      <td>AllNPs</td>
      <td align="center">29</td>
      <td align="center">1</td>
      <td align="center">2228178</td>
      <td align="center">5.570</td>
      <td align="center">148.5</td>
      <td align="center">0.839</td>
      <td align="center">35.9</td>
      <td align="center">0.203</td>
    </tr>
    <tr>
      <td>HwPr</td>
      <td align="center">96</td>
      <td align="center">3</td>
      <td align="center">1590168</td>
      <td align="center">3.975</td>
      <td align="center">166.4</td>
      <td align="center">0.740</td>
      <td align="center">53.4</td>
      <td align="center">0.238</td>
    </tr>
  </tbody>
</table>

<img src="docs/ref_benchmark_results_full.png" alt="Power measurements and hardware mapping in Minimal, AllNps and HwPr mapping modes" width="1050">

The plot above shows power measurements captured during inference on hardware.
In **Minimal** mapping the model is scheduled onto the fewest NPs required,
keeping power consumption low. Switching to **AllNps** spreads the model across
more NPs (visible in the lower trace plots), which results in a slight increase
in power during inference but a proportional reduction in latency.

**HwPr** goes further: it splits the model over 3 passes so that each layer can
use more NPs (96 in total). The weights are reloaded between passes on every
inference, but for this model the extra parallelism more than pays for that: HwPr is the
fastest mode (3.975 ms against 5.570 ms for AllNps) and uses the
least energy per inference (0.740 mJ against 0.839 mJ).

The model is a standard **Akidanet** (from `akida_models`) with
width multiplier **alpha = 0.25** and input resolution **96 × 96**.

![Akidanet model diagram](docs/akidanet_vww.png)

Latency can also be profiled on a per-layer basis, making it possible to see
which layers dominate processing time. This is determined by several factors:
the volume of inputs to the layer and its number of filters, the type of layer
and kernel size, and the number of NPs the layer is spread over. On Akida,
input activation sparsity is another strong determinant — layers where input
sparsity is particularly high take very little processing time.

<img src="docs/ref_benchmark_results_layers.png" alt="Per-layer latency breakdown" width="700">

## Requirements

For environment requirements and setup, see the [Requirements](../../../README.md#requirements)
section of the top-level README.

## Dataset

![Sample VWW images (MS-COCO 2014, 96×96)](docs/vww_sample_mosaic.png)

Visual Wake Words is a binary image classification benchmark, specifically
designed to target edge deployment on resource-constrained devices. It is
derived from the MS-COCO 2014 dataset. Each image is labelled **person**
or **non-person** based on whether a person occupies at least 2% of the frame.
Images are resized to **96 × 96 RGB**. The dataset contains approximately
115k training images and 8k validation images.

Reference: Chowdhery et al., *Visual Wake Words Dataset* (2019),
[arXiv:1906.05721](https://arxiv.org/abs/1906.05721).

## Dataset setup

The dataset (derived from MS-COCO 2014) is downloaded automatically from the
BrainChip dataset mirror the first time the scripts or notebooks load it
(about 224 MB; it needs access to `data.brainchip.com`). Nothing needs to be
done by hand.

To download it manually instead (for example on an offline machine), fetch
`https://data.brainchip.com/dataset-mirror/vww/vw_coco2014_96_trainval.tar.gz`
and extract it into `./data`. The archive holds `train/` and `val/` folders,
but the scripts expect one folder per class (`person/` and `non_person/`)
under `./data/vw_coco2014_96`, so merge the two splits:

```bash
mkdir -p data && tar -xzf vw_coco2014_96_trainval.tar.gz -C data
cd data/vw_coco2014_96
mkdir -p person non_person
find train/person val/person -type f -exec mv -t person {} +
find train/non_person val/non_person -type f -exec mv -t non_person {} +
rmdir train/person train/non_person val/person val/non_person train val
```

The scripts default to looking for the data at `./data/vw_coco2014_96`. If you
want to store the dataset on a dedicated data drive, you can pass the path
explicitly to each script (see `--data` / `-d` in the individual scripts).
Alternatively, it may be more convenient to keep the dataset in its preferred
location and create a symbolic link from the default path (one-off step):

```bash
ln -s /path/to/your/data/vw_coco2014_96 ./data/vw_coco2014_96
```

This way the scripts work out of the box without any extra arguments.

## Pipeline

Training follows a three-stage quantization pipeline, followed
by conversion to Akida format:

| Stage | Description |
|---|---|
| Full-precision | Float32 training from scratch, 20 epochs |
| Post-training quantization | `cnn2snn quantize` reduces to 4-bit weights and activations (8-bit input) |
| Quantization-aware tuning | 5 epochs fine-tuning of the quantized model to recover accuracy |
| Conversion to Akida | Automated conversion to Akida model format |

## Reference Models

Pretrained models are made available here, within the `pretrained_models/`
folder. However, those are handled using the `git-lfs` package (git large
file storage). For those to be downloaded with the repo, you will need to
set up `git-lfs`. For further instructions, see the
[Trained models](../../../README.md#trained-models) section of the top-level README.

## Usage

### Notebook

Two notebooks are provided that walk through a) preparation of a trained Akida-compatible model and
b) evaluation and benchmarking of that model on Akida.

[vww_notebook_training.ipynb](vww_notebook_training.ipynb) walks through the 
complete training pipeline end-to-end. It is written to expose and explain the Akida-specific
aspects of the workflow: how the model is constructed for Akida compatibility,
what the quantization constraints mean in practice, and what the conversion
step does. Start here if you want to understand *why* the pipeline is structured
the way it is.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Brainchip-Inc/brainchip_devhub/blob/main/akida1/model_zoo/vww/vww_notebook_training.ipynb)

[vww_notebook_benchmark.ipynb](vww_notebook_benchmark.ipynb) walks through 
evaluation of model accuracy on Akida and, if a hardware device is available, covers benchmarking
of model latency and power.

> **Note:** the hardware benchmark section reads live power measurements from a physical AKD1500
> device over I2C. It will not run in Colab — use it locally with a connected board.

### Script

For straightforward reproduction of the training and evaluation results, run
the full pipeline in one shot:

```bash
bash vww_train.sh [DATADIR]
```

The optional `DATADIR` argument overrides the default dataset location
(`./data/vw_coco2014_96`).

That will take about 1 hour to run if a modern GPU is available.

## Contributing and Maintenance

This README is autogenerated generated from `docs/README.md.template`
so that the accuracy and hardware benchmark values are written directly 
by the code (via the `metrics.json` file, also in the docs folder).

When the associated model or training pipeline is modified to improve
performance, you should rerun the evaluations of the float, quantized
and Akida model versions, plus the hardware benchmark, including the 
`--save-metrics` argument, and then regenerate the README from the template
using `update_readme.py`: 
```bash
python vww_eval.py -l pretrained_models/akidanet_vww.h5 --save-metrics
python vww_eval.py -l pretrained_models/akidanet_vww_qat.h5 --save-metrics
python vww_eval.py -l pretrained_models/akidanet_vww_qat.fbz --save-metrics
python vww_benchmark.py -l pretrained_models/akidanet_vww_qat.fbz --save-metrics
python update_readme.py
```
Then commit the changed files (template, metrics and updated README).

Likewise, if you want to edit the contents of this README, you should
not edit it directly, but instead edit `docs/README.md.template` and 
then regenerate the README using
``` bash
python update_readme.py
```
