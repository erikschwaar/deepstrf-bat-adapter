"""Linear validation of single-site and merged deepSTRF datasets."""
import numpy as np
import torch
from pathlib import Path
import time
import json
from deepSTRF.models.audio import Linear


class InitialUpdateMonitor:
    """Record step 0 and the first updates without changing training state.

    evaluate() returns JSON-compatible metrics on fixed train/validation data.
    Pass every evaluation loader so its generator state can be restored too.
    """
    def __init__(self, model, optimizer, evaluate, path, *, loaders=(), steps=5):
        self.model, self.evaluate, self.path = model, evaluate, Path(path)
        self.loaders, self.steps = loaders, steps
        self.rows = []
        self.record(0)
        self.handle = optimizer.register_step_post_hook(self.after_step)

    def record(self, step):
        modes = [(module, module.training) for module in self.model.modules()]
        generators = [(loader.generator, loader.generator.get_state())
                      for loader in self.loaders if getattr(loader, "generator", None) is not None]
        buffers = [(buffer, buffer.clone()) for buffer in self.model.buffers()]
        try:
            with torch.random.fork_rng(), torch.no_grad():
                self.model.eval()
                row = dict(optimizer_step=step, **self.evaluate())
                encoded = json.dumps(self.rows + [row], indent=2, allow_nan=False)
        finally:
            for module, mode in modes:
                module.training = mode
            for generator, state in generators:
                generator.set_state(state)
            with torch.no_grad():
                for buffer, original in buffers:
                    buffer.copy_(original)
        self.rows.append(row)
        self.path.write_text(encoded + "\n", encoding="utf-8")
        print("Initial updates", row, flush=True)

    def after_step(self, optimizer, args, kwargs):
        self.record(len(self.rows))
        if len(self.rows) > self.steps:
            self.close()

    def close(self):
        self.handle.remove()


class CheckpointPath(type(Path())):
    """Retry transient Windows locks during atomic checkpoint replacement."""
    def replace(self, target):
        for attempt in range(6):
            try:
                return super().replace(target)
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.1 * 2**attempt)


def split_stimuli(identities, seed=42, categories=None):
    """Keep legacy test sounds; optionally diversify validation categories.

    Prefer one validation sound per category with at least two remaining sounds,
    preserving training representation. Fill remaining slots in seeded order.
    This is category coverage, not proportional stratification.
    """
    if len(identities) != len(set(identities)) or len(identities) < 7:
        raise ValueError("Need at least seven distinct sound identities")
    order = np.random.default_rng(seed).permutation(len(identities)).tolist()
    if categories is None:
        return dict(train=order[6:], validation=order[3:6], test=order[:3])
    if len(categories) != len(identities) or any(not c for c in categories):
        raise ValueError("Need one nonempty category per identity")
    remaining = order[3:]
    groups = {}
    for i in remaining:
        groups.setdefault(categories[i], []).append(i)
    validation = [ids[0] for ids in groups.values() if len(ids) >= 2][:3]
    for i in remaining:
        if len(validation) == 3:
            break
        if i not in validation:
            validation.append(i)
    return dict(train=[i for i in remaining if i not in validation],
                validation=validation, test=order[:3])


def leave_one_sound_out_splits(identities, reserved_test):
    """Hold out each development sound, keeping reserved tests out of fitting."""
    if len(identities) != len(set(identities)):
        raise ValueError("Sound identities must be unique")
    reserved = list(reserved_test)
    if (len(reserved) != len(set(reserved))
            or any(type(i) is not int or not 0 <= i < len(identities) for i in reserved)):
        raise ValueError("Invalid reserved test indices")
    available = [i for i in range(len(identities)) if i not in reserved]
    if len(available) < 3:
        raise ValueError("Need at least three development sounds")
    return [dict(train=[i for i in available if i != held], held_out=[held],
                 test=reserved.copy()) for held in available]


class FixedBatchNorm1d(torch.nn.BatchNorm1d):
    """Keep training-derived moments fixed in both train and evaluation modes.

    Affine parameters remain learnable. State keys match native BatchNorm so
    normalization mode must be restored from the run configuration.
    """
    def train(self, mode=True):
        return super().train(False)


def calibrate_linear_normalization(model, loader):
    """Measure pre-normalization activations on observed training targets only."""
    norm = model.readout.bn
    if not isinstance(norm, FixedBatchNorm1d):
        raise ValueError("Calibration requires fixed-training normalization")
    total = torch.zeros(norm.num_features, dtype=torch.float64)
    squares = torch.zeros_like(total)
    counts = torch.zeros_like(total)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            features = model.wav2spec(batch["stims"])
            values = model.readout.strf(features).squeeze(2).double()
            valid = torch.isfinite(batch["responses"]).any(dim=2)
            if values.shape != valid.shape or not torch.isfinite(values).all():
                raise ValueError("Invalid pre-normalization activations")
            observed = torch.where(valid, values, 0)
            total += observed.sum(dim=(0, 2))
            squares += observed.square().sum(dim=(0, 2))
            counts += valid.sum(dim=(0, 2))
    if (counts == 0).any():
        raise ValueError("Every ROI needs training observations for normalization")
    mean = total / counts
    variance = (squares / counts - mean.square()).clamp_min(0)
    norm.running_mean.copy_(mean.float())
    norm.running_var.copy_(variance.float())
    norm.num_batches_tracked.zero_()
    return dict(source="observed training sound/time bins before fitting",
                mean=mean.tolist(), variance=variance.tolist(), count=counts.long().tolist())


def initialize_linear_from_baseline(model, location, scale):
    """Start at the training-only constant with learnable sound-dependent weights."""
    norm = model.readout.bn
    if not isinstance(norm, FixedBatchNorm1d):
        raise ValueError("Baseline initialization requires fixed-training normalization")
    with torch.no_grad():
        for parameter in model.readout.strf.parameters():
            parameter.zero_()
        norm.weight.copy_(torch.as_tensor(scale, dtype=norm.weight.dtype))
        # Compensate for the fixed centering so zero filters predict location.
        offset = norm.weight * norm.running_mean / torch.sqrt(norm.running_var + norm.eps)
        norm.bias.copy_(torch.as_tensor(location, dtype=norm.bias.dtype) + offset)


def build_model(name, dataset, *, normalization="running", temporal_window_size=16):
    """Build Linear; context size is in response bins, kernels use spec frames.

    Evaluate the fine-grid STRF at response-bin right edges, before BatchNorm.
    This preserves the measured targets and does not average away 1-ms features.
    """
    if isinstance(temporal_window_size, bool) or not isinstance(temporal_window_size, int) or temporal_window_size < 1:
        raise ValueError("temporal_window_size must be a positive integer")
    common = dict(n_frequency_bands=dataset.F, out_neurons=dataset.N_neurons,
                  output_activation=torch.nn.Identity())
    if name != "linear":
        raise ValueError(f"Only the linear model is supported, got: {name}")
    ratio = getattr(dataset, "spectrogram_frames_per_response", 1)
    context_frames = temporal_window_size * ratio
    model = Linear(**common, temporal_window_size=context_frames)
    # With stride r and left padding T-r, output j ends at spec frame
    # (j+1)*r-1, exactly the right boundary of calcium response bin j.
    model.readout.strf.pad = torch.nn.ZeroPad2d((context_frames - ratio, 0, 0, 0))
    model.readout.strf.kernel.stride = (1, ratio)
    if normalization == "fixed-training":
        model.readout.bn = FixedBatchNorm1d(dataset.N_neurons)
        model.readout.bn.eval()
    elif normalization != "running":
        raise ValueError(f"Unknown normalization mode: {normalization}")
    model.wav2spec = (dataset.make_wav2spec() if getattr(dataset, "return_waveform", True)
                      else torch.nn.Identity())
    model.validate()
    return model


def training_response_statistics(dataset, indices):
    """Per-ROI moments of observed training repeat means; equal weight per bin.

    Each ROI may have different repeat counts and missing sound recordings.
    Read one ROI at a time to avoid padding the entire dataset in memory.
    """
    total = np.zeros(dataset.N_neurons, dtype=np.float64)
    total_squared = np.zeros_like(total)
    count = np.zeros(dataset.N_neurons, dtype=np.int64)
    for index in indices:
        for roi, response in enumerate(dataset.responses[index]):
            values = response.numpy()
            if np.isnan(values).all():
                continue
            if not np.isfinite(values).all():
                raise ValueError("Recorded responses must be finite")
            mean = values.mean(axis=0)
            total[roi] += mean.sum()
            total_squared[roi] += np.square(mean).sum()
            count[roi] += mean.size
    if np.any(count == 0):
        missing = np.flatnonzero(count == 0).tolist()
        raise ValueError(f"No training observations for ROI indices {missing[:20]}")
    location = total / count
    variance = np.maximum(total_squared / count - location ** 2, 0)
    return location, np.maximum(np.sqrt(variance), 1e-6), count


def per_roi_scores(prediction, target):
    """Score observed bins only; unobserved ROIs and undefined correlations are null.

    Overall MSE is the equal-weight mean over ROIs with observations, matching
    the library's neuron reduction. Nonfinite predictions always fail.
    """
    if prediction.shape != target.shape or target.ndim != 3:
        raise ValueError("Expected matching (sounds, neurons, time) arrays")
    x = prediction.transpose(1, 0, 2).reshape(target.shape[1], -1).astype(np.float64)
    y = target.transpose(1, 0, 2).reshape(target.shape[1], -1).astype(np.float64)
    if not np.isfinite(x).all() or np.isinf(y).any():
        raise ValueError("Predictions must be finite; targets may only use NaN for missing data")
    valid = np.isfinite(y)
    count = valid.sum(axis=1)
    present = count > 0
    if not present.any():
        raise ValueError("No observed targets in evaluation subset")
    safe_count = np.maximum(count, 1)
    residual = np.where(valid, x - y, 0)
    mse = np.square(residual).sum(axis=1) / safe_count
    xmean = np.where(valid, x, 0).sum(axis=1) / safe_count
    ymean = np.where(valid, y, 0).sum(axis=1) / safe_count
    xc = np.where(valid, x - xmean[:, None], 0)
    yc = np.where(valid, y - ymean[:, None], 0)
    denom = np.sqrt(np.square(xc).sum(axis=1) * np.square(yc).sum(axis=1))
    xrange = np.max(np.where(valid, x, -np.inf), axis=1) - np.min(np.where(valid, x, np.inf), axis=1)
    yrange = np.max(np.where(valid, y, -np.inf), axis=1) - np.min(np.where(valid, y, np.inf), axis=1)
    corr = np.divide((xc * yc).sum(axis=1), denom,
                     out=np.full(len(mse), np.nan),
                     where=(count > 1) & (denom > 0) & (xrange > 0) & (yrange > 0))
    return dict(mean_mse=float(mse[present].mean()),
                mse_per_roi=[float(v) if ok else None for v, ok in zip(mse, present)],
                correlation_per_roi=[float(v) if np.isfinite(v) else None for v in corr],
                observed_bins_per_roi=count.tolist(), rois_evaluated=int(present.sum()))


def comparison_scores(prediction, target, baseline):
    """Compare model and training-only baseline on exactly the same observed bins."""
    model = per_roi_scores(prediction, target)
    constant = per_roi_scores(baseline, target)
    correlations = [v for v in model['correlation_per_roi'] if v is not None]
    return dict(model=model, constant_baseline=constant,
                relative_mse_improvement=(1-model['mean_mse']/constant['mean_mse']
                                          if constant['mean_mse'] > 0 else None),
                median_roi_correlation=float(np.median(correlations)) if correlations else None,
                rois_beating_baseline=sum(a < b for a, b in
                    zip(model['mse_per_roi'], constant['mse_per_roi']) if a is not None))
