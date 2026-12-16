# Geometric Regularization for Domain Adaptation of Generative Models

Code and results for a thesis on adapting a pretrained variational autoencoder (VAE) to a new
domain with LoRA while keeping what the model learned on its source domain. Two regularizers
are studied, each added to the ordinary LoRA objective:

- **Transformation fingerprint** (`mode: output_gram`): the adapted decoder must respond to a
  set of input transformations with the same Gram structure as the frozen source decoder.
  A source-replay control (`source_loss`) is trained alongside it.
- **Target geometry** (`mode: target_geometry`): the pairwise geometry of real target batches
  must be preserved up to a tolerance measured on the source model. It has a full view and two
  one-view controls (`target_only`, `source_only`).
  See [the objective and parameter guide](docs/target_geometry.md).

Transfer tasks: MNIST → rotated MNIST, MNIST → EMNIST letters (mixed case), MNIST → uppercase
EMNIST letters, and ellipses → rotated ellipses.

This repository is the release version of the project. The complete development history,
including all exploratory runs and model weights, is kept in a private archive and is available
on request.

## Layout

| Path | Content |
| --- | --- |
| `src/domain_knowledge_analysis` | Package: VAE, LoRA adapters, regularizers, training, scoring, ablation runners, plotting |
| `config` | YAML files for source models (`vae_*`), single adaptations (`lora_*`) and studies (`ablation_*`) |
| `scripts` | Command-line entry points |
| `runs` | The two pretrained [source models](runs/README.md) |
| `ablations` | One directory per study: `models/<run>/config.yaml`, `results/*.csv`, `figures/*.png` |
| `experiments/jacobian_fingerprint` | [Diagnostic](experiments/jacobian_fingerprint/README.md) of what the transformation fingerprint measures |
| `output/ablation_shortlist.csv` | The configurations shortlisted from the single-seed studies |
| `tests` | Unit tests |

## Setup

```bash
python -m venv .venv
```

```bash
./.venv/bin/pip install -e .
```

```bash
./.venv/bin/python -m pytest
```

Run every command from the repository root. MNIST and EMNIST are downloaded into `datasets/`
on first use; the ellipse dataset is generated. Transformed targets are cached in
`datasets/transformed`.

## What is tracked

The repository tracks code, configurations, and for every study the per-run training YAML,
the metric tables and the figures. Model weights are not tracked, except `best.pt` of the two
source models. TensorBoard event files, training logs, FID reference statistics, notebooks and
datasets are not tracked either. The ablation runners train any model whose `best.pt` and
`last.pt` are missing and reuse the rest, so a study can be regenerated from its YAML.

## Studies

| Study YAML | Base LoRA YAML | Results |
| --- | --- | --- |
| `ablation_vae_mnist.yaml` | `lora_vae_mnist.yaml` | `ablations/vae_mnist_rotated_mnist_output_gram` |
| `ablation_vae_mnist_emnist_output_gram.yaml` | `lora_vae_mnist_emnist_output_gram.yaml` | `ablations/vae_mnist_emnist_output_gram` |
| `ablation_vae_mnist_upper_emnist_output_gram.yaml` | `lora_vae_mnist_upper_emnist_output_gram.yaml` | `ablations/vae_mnist_upper_emnist_output_gram` |
| `ablation_vae_ellipsis.yaml` | `lora_vae_ellipsis.yaml` | `ablations/vae_ellipsis_rotated_ellipsis_output_gram_2` |
| `ablation_vae_mnist_target_geometry.yaml` | `lora_vae_mnist_target_geometry.yaml` | `ablations/vae_mnist_target_geometry` |
| `ablation_vae_mnist_emnist_target_geometry.yaml` | `lora_vae_mnist_emnist.yaml` | `ablations/vae_mnist_emnist_target_geometry` |
| `ablation_vae_mnist_upper_emnist_target_geometry.yaml` | `lora_vae_mnist_upper_emnist.yaml` | `ablations/vae_mnist_upper_emnist_target_geometry` |
| `ablation_vae_ellipsis_target_geometry.yaml` | `lora_vae_ellipsis_target_geometry.yaml` | `ablations/vae_ellipsis_target_geometry` |
| `ablation_vae_mnist_selected_seeds.yaml` | the saved YAML of each selected run | `ablations/vae_mnist_selected_seeds` |

Two further result directories come from earlier revisions of `ablation_vae_mnist.yaml`:
`ablations/vae_mnist_rotated_mnist` (semantic versus random transformation subsets) and
`ablations/vae_mnist_rotated_mnist_output_gram_unnormalized` (Gram matrices without trace
normalization, base `lora_vae_mnist_unnormalized.yaml`).

Every model directory stores the exact training YAML of its run in `config.yaml`. The directory
name ends with the model ID, a hash of that training configuration. A changed training setting
gives a new ID; an unchanged one is reused.

## Commands

Train a source VAE (overwrites the run directory named in the YAML, if any):

```bash
./.venv/bin/python scripts/train_source_vae.py config/vae_mnist.yaml
```

Adapt with one LoRA YAML and score the adapted model:

```bash
./.venv/bin/python scripts/run_lora_experiment.py config/lora_vae_mnist.yaml
```

Train one target-geometry LoRA YAML without scoring:

```bash
./.venv/bin/python scripts/run_target_geometry.py config/lora_vae_mnist_target_geometry.yaml
```

Run a study (trains missing models, scores them, writes tables and figures):

```bash
./.venv/bin/python scripts/run_ablation.py config/ablation_vae_mnist.yaml
```

Redraw the figures of a target-geometry study from saved metrics and image banks:

```bash
./.venv/bin/python scripts/run_ablation.py config/ablation_vae_mnist_target_geometry.yaml --plots-only
```

List, then run, the selected configurations on additional seeds:

```bash
./.venv/bin/python scripts/run_selected_ablation.py config/ablation_vae_mnist_selected_seeds.yaml --plan
```

```bash
./.venv/bin/python scripts/run_selected_ablation.py config/ablation_vae_mnist_selected_seeds.yaml
```

During a study the overall bar counts completed models, including reused checkpoints, and each
worker has its own epoch bar. Detailed output is saved in each model directory as
`training.log`. Ctrl+C stops the parallel workers. CPU threads can be set for the entire run
with `OMP_NUM_THREADS`.

## Datasets

### EMNIST letters

`dataset.name: emnist` selects **B, G, I, L, O, Q, S, T, Y, Z** from the
[EMNIST Letters split](https://www.nist.gov/itl/products-and-services/emnist-dataset),
which combines uppercase and lowercase handwriting. The selection favors digit-like loops and
strokes. Labels `0–9` follow that alphabetical order and identify letters, not digits. Images
are upright, unmirrored `float32` tensors of shape `[1, 28, 28]` in `[0, 1]`, with the same
optional continuous Bernoulli dequantization as MNIST. The subset contains 48,000 training-pool
images (4,800 per letter) and 8,000 official test images (800 per letter). The default seeded
80/20 split yields 38,400 training and 9,600 validation examples.

`upper_emnist` keeps the same ten letters from EMNIST **ByClass**, where uppercase and lowercase
have separate labels, and excludes all lowercase and digit classes. It provides 89,033
training-pool images and 14,868 official test images; the default 80/20 split yields 71,226
training and 17,807 validation images. The class counts are unequal; all selected samples are
retained.

For a transfer from MNIST, keep the top-level `dataset.name: mnist` as the source and select
the target in the LoRA block:

```yaml
lora:
  transformed_dataset:
    name: emnist
    train_split: 0.8
    shape: [1, 28, 28]
```

A registered dataset name selects that dataset directly for target training, validation, test
scoring and FID; `type` and `intensity` are then ignored. Transformed targets keep their
configured transformation and cache:

```yaml
lora:
  transformed_dataset:
    name: rotated_mnist
    type: rotation
    intensity: 45.0
```

### Ellipses

`ellipsis_dataset` contains 28 × 28 grayscale ellipses with varying position, size, tilt and
thickness. Outer dimensions range from 10 × 5 to 22 × 11 pixels, with the same proportions.
The slope is sampled uniformly from −5% to +5%. Thickness ranges from 0.8 to 6 pixels; when it
reaches the ellipse's vertical radius, the hole closes and the ellipse is filled. Every ellipse
fits inside the image with a one-pixel margin. The outlines are drawn on a finer grid and
averaged to produce smooth grayscale edges. The generator provides 5,000 training-pool images
and 1,000 separately generated test images. `ellipse_dataset` is accepted as an alias. The
target of the ellipse studies is the same dataset rotated by 90°.

## Transformation fingerprint options

```yaml
lora:
  regularizer:
    mode: output_gram
    trace_normalization: false
```

`trace_normalization` defaults to `true`, including when the option is absent. With `false`
the source and adapted Gram matrices are compared without dividing each by its trace, so the
loss also reflects the magnitude of the responses and `eta` may need retuning. An omitted
option and an explicit `true` share one model identity; an explicit `false` is a different
experiment.

## Study outputs

### Metrics and FID

`results/metrics.csv` holds one row per model with test target MSE, test source MSE and
`test_target_fid`. FID compares generated images from each adapted decoder with the entire
held-out target test set. It generates as many images as there are test examples, using the
same prior latent samples for every model (`fid_seed`). Images are copied to three channels and
TorchMetrics resizes both sets to 299 × 299 for its standard 2048-feature Inception network,
whose weights are downloaded on first use. Inception runs in float32 on CUDA when available,
with TF32 disabled; feature statistics and the FID calculation use float64. On Apple MPS the
decoder runs on MPS and FID on CPU. `fid_batch_size` (default 512) can be reduced if the GPU
runs out of memory.

Real-image statistics are cached in `results/fid_reference`. The cache key identifies the test
images, the Inception weights, the evaluation settings, the library versions and a fixed
identifier of the FID implementation. Saved scores also record the model checkpoint and the FID
seed, and scores without a checkpoint fingerprint are evaluated again.

Inception was trained on natural images, so these FID values are a relative comparison within
a study, not an absolute measure of image quality.

### Figures of a transformation-fingerprint study

Figures 1–4 express each model's signed test reconstruction MSE change as a percentage of
ordinary LoRA's change for the same seed. Target gain is
100 × (source VAE target MSE − model target MSE) / (source VAE target MSE − ordinary LoRA target MSE).
Source degradation is
100 × (model source MSE − source VAE source MSE) / (ordinary LoRA source MSE − source VAE source MSE).
Ordinary LoRA therefore equals 100% for each metric when its change is nonzero; a zero
denominator leaves the point out. The CSV and the model selection keep the absolute MSE
differences.

Figure 1 has a pair of plots for each transformation strength. Figures 2 and 9 show the selected
model's strength and figure 3 its regularization weight. Figures 5–8 show reconstructions,
generations and model responses of the selected model. Lines connect comparable runs within
each seed; FID points are not connected.

An optional `ablation.local_sweep` defines an additional Cartesian grid of `eta_values`,
`m_values` and `s_values` for every configured seed. Figure 10 shows one row of target MSE,
source MSE and target FID improvement per s, each as
`100 × (ordinary LoRA score − regularized LoRA score) / ordinary LoRA score` on test scores for
the same seed. Local-sweep models share model identities with the main grid and also take part
in the other figures and in model selection.

The figures of a target-geometry study are described in
[its guide](docs/target_geometry.md#result-figures).

### Best-model selection

Automatic selection first excludes regularized models whose test target FID exceeds
`max_fid_increase_fraction` above ordinary LoRA's FID for the same seed (default `0.12`).
Among the remaining models, best overall keeps the validation target-gain requirement and
minimizes validation source degradation. If none meets both rules, the FID-eligible model with
the best target gain is used. If none meets the FID limit, no model is selected and figures
2, 3 and 5–9 are not regenerated. `results/best_models.yaml` records the thresholds, the
eligibility counts and the selection.

A specific regularized model can be chosen in the study YAML:

```yaml
ablation:
  max_fid_increase_fraction: 0.12
  best_model: {eta: 1000.0, m: 10, s: 0.1, seed: 42}
```

`best_model: null` selects automatically. The override selects the named run even when it fails
the automatic rules, and the output records it as manual. `eta`, `m` and `s` are required; add
`seed`, `mode`, `subset` or `model_id` when needed to identify exactly one run. The FID
criterion uses held-out test images, so selecting with it makes the test set part of model
selection.

### Selected configurations across seeds

`config/ablation_vae_mnist_selected_seeds.yaml` repeats the selected configurations and one
ordinary LoRA benchmark per task on seeds 17 and 73. Each entry names a scored model by its
study directory and model ID. The runner reads that model's saved training YAML and changes
only the seed and the run directory. All tasks use the same FID seed.

The output directory contains `results/metrics.csv` with individual seed scores and their
origins, `results/summary.csv` with means and sample standard deviations, and
`results/summary.png`. The summary combines the two new runs with the recorded seed-42 scores.

### Curated samples

`results/sample_archive` in the selected-seeds study holds one JSON per task, sample set and
seed. Each stores the latent vector of every sample and, for every image column, the checkpoint
path, its SHA-256 and the run metadata. Rendering needs this archive and the checkpoints.

```bash
./.venv/bin/python scripts/render_sample_archive.py
```

```bash
./.venv/bin/python scripts/render_sample_archive.py --update-archive
```

The first command renders tagged PNG files and `manifest.csv` into
`results/sample_archive_images`; the second first adds newly curated samples to the archive.

## Reproducibility

- Seeds are set from the YAML (`seed`, `fid_seed`, `visual_seed`).
- A model ID is the hash of the seed, the `pretrained_model` path and the dataset, dataloader,
  training, loss, model, optimizer, scheduler and LoRA sections. Renaming a source run directory
  changes every ID.
- The FID cache and the target-geometry calibration cache are keyed by fixed implementation
  identifiers (`FID_CODE_HASH` in `experiments/ablation.py`, `CALIBRATION_IMPLEMENTATION_HASH`
  in `utils/target_geometry_runtime.py`). Change the identifier when the corresponding
  computation changes, so that cached values are recomputed.
