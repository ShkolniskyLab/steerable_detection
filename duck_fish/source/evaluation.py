import numpy as np


def _points(value, name):
    points = np.asarray(value)
    if points.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError(f'{name} must be a finite N by 2 coordinate array')
    return points


def evaluate_reports(locations: np.ndarray, truth: dict, delta=20):
    """Strict infinity distance < delta/2; distinct recovery; FDP = 0 if R = 0."""
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError('Positive finite localization parameter required')
    points = _points(locations, 'locations')
    anchors = _points(truth['anchors'], 'truth anchors')
    labels = np.asarray(truth['labels'])
    if labels.ndim != 1 or len(labels) != len(anchors):
        raise ValueError('One template label is required for every truth anchor')
    if not np.isin(labels, [0, 1]).all():
        raise ValueError('Duck/fish truth labels must be 0 or 1')
    distances = np.max(abs(points[:, None] - anchors[None]), axis=2)
    matching = distances < delta / 2
    correct = matching.any(axis=1)
    recovered = matching.any(axis=0)
    if len(anchors):
        nearest_object = distances.argmin(axis=1)
        nearest_distance = distances[np.arange(len(points)), nearest_object]
    else:
        nearest_object = np.full(len(points), -1, dtype=np.int64)
        nearest_distance = np.full(len(points), np.inf, dtype=float)
    R = len(points)
    V = int((~correct).sum())
    metrics = {
        'R': R, 'V': V, 'recovered': int(recovered.sum()),
        'power': float(recovered.mean()) if len(recovered) else 0.,
        'FDP': V / max(R, 1), 'FWER_indicator': int(V > 0),
    }
    diagnostics = {
        'correct': correct, 'recovered': recovered,
        'nearest_distance': nearest_distance,
    }
    return metrics, diagnostics
