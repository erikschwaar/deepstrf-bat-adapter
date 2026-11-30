# Linear training to validate the dataset integration

The purpose of training is to check that the prepared sounds and calcium
responses can be used together in deepSTRF. A single native Linear model predicts
all ROIs in the selected sites. Dataset checks and prediction results together
support this validation. Prediction accuracy alone cannot establish correct
sound mapping or timing.

## Run from the project root

Short check on two merged sites, including different sound inventories:

```powershell
.venv/Scripts/python.exe scripts/train_audio_models.py --sites 0 13 --smoke
```

Short check on the complete dataset:

```powershell
.venv/Scripts/python.exe scripts/train_audio_models.py --all-sites --smoke
```

Longer joint training on all sites:

```powershell
.venv/Scripts/python.exe scripts/train_audio_models.py --all-sites --epochs 100 --patience 15
```

Use `--sites 5 14 19 25 28` for a smaller merged selection or `--site 24`
for a single-site run. Indices are zero-based. Without a selection, site 24
is used for compatibility. Site selection flags are mutually exclusive.
All runs use only Linear. The older `--models linear` and `--validation-only`
flags remain accepted. Validation-only evaluation is now the default and test
sounds are always reserved. The old model-comparison launcher is retired.

## Protocol

- Split the common audio identities before training. All repeats of an identity
  remain together across every site. Three sounds are held out for validation,
  three for a future test; the remaining sounds are used for training.
- The default category-coverage strategy tries to cover categories in validation.
  `--split-seed` controls the split; `--seed` controls model initialization and
  minibatch order. Both default to 42. Each ROI must have training observations.
- The dataset preserves the original fluorescence. Batches convert to float32.
  Repeat means are calculated with NaN-aware averaging. Missing sound/ROI pairs
  and padded repetitions do not contribute to the loss or metrics.
- The readout uses fixed normalization moments measured on the initial filter
  activations for observed training bins. These moments are held constant in
  both training and evaluation. No validation or test targets enter calibration.
- Baseline initialization sets the STRF filters to zero and compensates the
  readout offset so every ROI initially predicts its training response mean.
  Output scales come from training repeat means. All filter and affine parameters
  remain learnable.
- The constant baseline uses the same training-only ROI means. Metrics compare
  model and baseline on identical observed targets. Overall MSE is the mean of
  the per-ROI MSE values over ROIs with observations; unobserved ROIs have null
  scores and explicit counts. Per-site metrics retain the original ROI mapping.
- Native CausalMelSpectrogram, 32 bands, power/threshold-clipped log, 1.25 ms window and hop.
  Calcium frames last 31.25 ms, read from the stored `FrametoSecond` axis.
  Linear uses 16 calcium bins of context by default (400 spectrogram frames of
  1.25 ms; the reported run uses 4 bins, see below), a stride-25 readout aligned to calcium-bin right edges, and Identity
  output. The sound onset at 0 ms remains a documented working assumption.
- Runs before 28 November 2026 assumed 32 ms per frame with a 1-ms frontend
  (32 columns per frame). Their results and checkpoints are kept for reference
  but are not comparable with runs on the corrected time grid.
- CPU, two threads, batch size two, AdamW, learning rate 0.0003 and weight decay
  0.0001. `--learning-rate` can be set explicitly. Earlier linear diagnostics
  used 0.001 and should be treated as a different protocol.
- `--smoke` runs three epochs. Regular runs use at most 100 epochs and patience
  15 by default. The native Fitter restores the validation-selected checkpoint.
- A RAM check includes the response payload and headroom for model parameters
  and optimizer state. The all-site model has 9,443 outputs. Close a previously
  loaded notebook dataset or restart its kernel if memory is insufficient.

## Saved results

Every run has its own directory under `outputs/linear_dataset_validation`.
Single-site names start with `site_`; merged runs start with `sites_`.

- `config.json` records sites, ROI metadata and ranges, sound identities and
  splits, model settings and the actual learning rate.
- `linear_initialization.json` records the training indices, per-ROI moments
  and observed-bin counts when training-statistics or baseline initialization is used.
- `linear_normalization.json` records the fixed moments and their training indices.
- `linear/` contains checkpoints, epoch histories, validation predictions,
  metrics, learning curves and example responses with the constant baseline.
- Metrics include aggregate scores, post-onset scores and scores for each site.
  Example ROIs are fixed; each uses its first observed validation sound.
- `summary.json` is written only after the run completes. Incomplete folders
  remain available for diagnosis and are excluded from the notebook display.

The small number of validation sounds limits biological conclusions. Training
here validates the integration and provides examples for the internship report.

## Current results

The run shown in the notebook and the report uses sites 5, 14, 19, 25 and 28
(809 ROIs, one site per animal):

```powershell
.venv/Scripts/python.exe scripts/train_audio_models.py --sites 5 14 19 25 28 --epochs 200 --patience 20 --seed 42 --split-seed 42 --linear-init baseline --linear-normalization fixed-training --learning-rate 0.0003 --context-bins 4 --weight-decay 1000 --weight-decay-scope strf
```

- 4 context bins (125 ms), weight decay 1000 only on the STRF filters, so the
  per-ROI training mean in the readout is not shrunk. With 32 mel bands and
  25 spectrogram columns per frame, each neuron has 32 x 100 + 1 = 3,201 parameters.
- Validation: MSE 0.0061058 versus 0.0063356 for the constant baseline
  (3.63 % improvement), median ROI correlation 0.167, best epoch 73 of 93.
- Test (evaluated once with the validation-selected checkpoint): 2.50 %
  improvement, median ROI correlation 0.126.
- Four splits (split seeds 42-45, otherwise identical): test improvement
  2.4 +/- 0.7 % (1.8-3.3 %), validation 2.9 +/- 0.6 %. No test set contains a
  navigation call.

These are small improvements on few sounds. Settings were chosen on the
validation sounds of split-seed 42, so its validation score is optimistic.
