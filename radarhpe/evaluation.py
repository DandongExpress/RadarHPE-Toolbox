"""Run a model over a dataset, recording by recording, and compute all metrics."""
import numpy as np
import torch

from radarhpe.metrics.pose_metrics import akv, mpjpe, mpjve, pa_mpjpe


def _recordings(dataset):
    """Lists of dataset positions, one per recording and in time order. Without recordings: all samples in one list."""
    if not hasattr(dataset, 'recording_of'):
        return [np.arange(len(dataset))]
    recording = dataset.recording_of(np.arange(len(dataset)))
    return [np.flatnonzero(recording == r) for r in np.unique(recording)]


def load_batch(dataset, positions, k_frames=1):
    """Radar data and poses of some samples. The radar data still have to go through :func:`to_rad`."""
    if hasattr(dataset, 'load'):
        return dataset.load(positions, k_frames)
    samples = [dataset[int(i)] for i in positions]
    return torch.stack([s['rad'] for s in samples]), torch.stack([s['pose'] for s in samples])


def to_rad(dataset, radar, model=None):
    """Last processing step, done on the device of ``radar`` because it is much faster on a GPU.

    It belongs to the dataset, unless the model has its own ``to_rad``. Data that are stored as RAD tensors need none.
    """
    if not hasattr(dataset, 'to_rad'):
        return radar
    return (model if hasattr(model, 'to_rad') else dataset).to_rad(radar)


@torch.no_grad()
def predict(model, dataset, device=None, batch_size=64):
    """-> list of (predicted, true) poses ``[T, joints, 3]`` in mm, one pair per recording."""
    device = torch.device(device or next(model.parameters()).device)
    model = model.to(device)
    was_training = model.training
    model.eval()
    results = []
    for positions in _recordings(dataset):
        parts = [load_batch(dataset, positions[i:i + 256]) for i in range(0, len(positions), 256)]
        rad = torch.cat([to_rad(dataset, radar.to(device), model) for radar, _ in parts])
        results.append((model.predict_sequence(rad, batch_size).float().cpu(), torch.cat([pose for _, pose in parts])))
    model.train(was_training)
    return results


def evaluate(model, dataset, device=None, batch_size=64, results=None):
    """All metrics over the dataset: MPJPE and PA-MPJPE in mm, MPJVE and AKV in mm per frame.

    Every frame counts the same; velocities are only taken inside a recording. ``results`` can be the output of
    :func:`predict`, if it is already there.
    """
    results = predict(model, dataset, device, batch_size) if results is None else results
    frames = np.array([len(true) for _, true in results], dtype=float)
    steps = np.maximum(frames - 1, 0)

    def mean(metric, weights):
        values = [float(metric(*pair)) if w else 0.0 for pair, w in zip(results, weights)]
        return float(np.dot(values, weights) / max(weights.sum(), 1))

    return {
        'MPJPE': mean(mpjpe, frames),
        'PA-MPJPE': mean(pa_mpjpe, frames),
        'MPJVE': mean(mpjve, steps),
        'AKV': mean(lambda pred, true: akv(pred), steps),
        'AKV of the true motion': mean(lambda pred, true: akv(true), steps),
        'frames': int(frames.sum()),
    }
