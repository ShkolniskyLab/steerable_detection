from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates

try:
    from .simulation_helpers import correlated_gaussian
except ImportError:
    from simulation_helpers import correlated_gaussian


class PlacementFailure(RuntimeError):

    def __init__(self, metadata):
        self.metadata = metadata
        super().__init__(f"Could place only {metadata['placed']}/{metadata['required']} objects.")


def _settings(config):
    values = {k: config.get(k, default) for k, default in
              dict(B=72, L=1024, observation_side=1096, N=80, delta=20,
                   placement_low=36, placement_high=988,
                   placement_max_sweeps=20000).items()}
    expected = dict(B=72, L=1024, observation_side=1096, N=80, delta=20,
                    placement_low=36, placement_high=988,
                    placement_max_sweeps=values['placement_max_sweeps'])
    if not isinstance(values['placement_max_sweeps'], int) or values['placement_max_sweeps'] < 20000:
        raise ValueError('Placement budget must be a fixed integer of at least 20000 sweeps')
    if values != expected:
        raise ValueError(f'This generator requires {expected}; got {values}')
    if config.get('noise_model', 'exp_radial') != 'exp_radial':
        raise ValueError('The covariance model must be exp_radial')
    if config.get('amplitude_distribution') != 'direct_uniform' or config.get('amplitude_uniform_bounds') != [.8,1.2]:
        raise ValueError('Amplitudes must be sampled directly from Uniform(0.8,1.2)')
    return values


def place(rng: np.random.Generator, config: dict) -> tuple[np.ndarray, dict]:
    cfg = _settings(config)
    n, low, high = cfg['N'], cfg['placement_low'], cfg['placement_high']
    separation = cfg['B'] + 1.5 * cfg['delta']
    positions = np.empty((n, 2), dtype=np.int64)
    count = 0
    insertions = relocations = accepted_moves = rejected_boundary = 0
    milestones = []
    for sweep in range(cfg['placement_max_sweeps']):
        for _ in range(25):
            insertions += 1
            q = rng.integers(low, high + 1, size=2)
            if count and np.any(np.max(abs(positions[:count] - q), axis=1) <= separation):
                continue
            positions[count] = q
            count += 1
            milestones.append(dict(count=count, sweep=sweep, insertion_proposals=insertions,
                                   relocation_proposals=relocations))
            if count == n:
                return positions, dict(sweeps=sweep + 1, insertion_proposals=insertions,
                                       relocation_proposals=relocations,
                                       accepted_relocations=accepted_moves,
                                       out_of_domain_relocation_proposals=rejected_boundary,
                                       milestones=milestones, complete=True)
        for _ in range(100):
            if not count:
                break
            relocations += 1
            index = int(rng.integers(count))
            if rng.random() < .8:
                q = positions[index] + rng.integers(-20, 21, size=2)
            else:
                q = rng.integers(low, high + 1, size=2)
            if np.any(q < low) or np.any(q > high):
                rejected_boundary += 1
                continue
            distances = np.max(abs(positions[:count] - q), axis=1)
            distances[index] = 100000
            if np.all(distances > separation):
                positions[index] = q
                accepted_moves += 1
    raise PlacementFailure(dict(complete=False, placed=count, required=n,
                                sweeps=cfg['placement_max_sweeps'],
                                insertion_proposals=insertions,
                                relocation_proposals=relocations,
                                accepted_relocations=accepted_moves,
                                out_of_domain_relocation_proposals=rejected_boundary))


def render_scene(templates, origins, anchors, labels, angles, amplitudes, config):
    cfg = _settings(config)
    b, side, n = cfg['B'], cfg['observation_side'], cfg['N']
    templates, origins = np.asarray(templates), np.asarray(origins)
    if templates.shape != (2, 64, 64) or origins.shape != (2, 2):
        raise ValueError('Expected two 64x64 source templates with centre-of-mass origins')
    anchors, labels, angles, amplitudes = map(np.asarray, (anchors, labels, angles, amplitudes))
    if anchors.shape != (n, 2) or any(a.shape != (n,) for a in (labels, angles, amplitudes)):
        raise ValueError('Inconsistent instance arrays')
    if not np.all(np.isfinite(amplitudes)) or np.any(amplitudes <= 0):
        raise ValueError('Amplitudes must be finite and positive')
    yy, xx = np.mgrid[:b, :b] - (b - 1) / 2
    radii = np.hypot(yy, xx)
    outside = radii >= b / 2
    clean_variable = np.zeros((side, side), dtype=np.float64)
    support = np.zeros_like(clean_variable, dtype=bool)
    raw_norms, norms, support_radii = [], [], []
    for anchor, label, angle, amplitude in zip(anchors, labels, angles, amplitudes):
        c, s = np.cos(angle), np.sin(angle)
        origin = origins[label]
        image = map_coordinates(templates[label],
                                [origin[0] + c * yy + s * xx,
                                 origin[1] - s * yy + c * xx],
                                order=1, mode='constant', cval=0, prefilter=False)
        if np.any(image[outside]):
            raise AssertionError('Rotated support reaches outside the B/2 disk')
        raw_norm = float(np.linalg.norm(image))
        if not (raw_norm > 0 and np.isfinite(raw_norm)):
            raise AssertionError('Nonpositive or nonfinite rotated norm')
        image /= raw_norm
        raw_norms.append(raw_norm)
        norms.append(float(np.linalg.norm(image)))
        support_radii.append(float(radii[image != 0].max()))
        row, col = map(int, anchor)
        region = np.s_[row:row + b, col:col + b]
        if np.any(support[region] & (image != 0)):
            raise AssertionError('Object supports overlap')
        clean_variable[region] += amplitude * image
        support[region] |= image != 0
    np.testing.assert_allclose(norms, 1., rtol=0, atol=2e-15)
    np.testing.assert_allclose(np.sum(clean_variable ** 2), np.sum(amplitudes ** 2), rtol=0, atol=1e-12)
    if np.any(clean_variable[~support]):
        raise AssertionError('Nonzero clean background')
    return dict(clean_variable=clean_variable,
                raw_rotated_norms=np.asarray(raw_norms), normalized_norms=np.asarray(norms),
                rotated_support_radii=np.asarray(support_radii))


def generate_scene(config: dict, seed_row: dict, templates_path: str | Path) -> dict[str, Any]:
    cfg = _settings(config)
    for name in ('replicate', 'position_seed', 'label_seed', 'angle_seed',
                 'amplitude_seed', 'noise_seed'):
        if name not in seed_row:
            raise KeyError(name)
    with np.load(templates_path, allow_pickle=False) as source:
        templates, origins = source['templates'].copy(), source['origins'].copy()
    anchors, metadata = place(np.random.default_rng(seed_row['position_seed']), config)
    labels = np.arange(cfg['N'], dtype=np.int64) % 2
    np.random.default_rng(seed_row['label_seed']).shuffle(labels)
    angles = np.random.default_rng(seed_row['angle_seed']).uniform(0, 2 * np.pi, cfg['N'])
    amplitudes = np.random.default_rng(seed_row['amplitude_seed']).uniform(.8, 1.2, cfg['N'])
    result = render_scene(templates, origins, anchors, labels, angles, amplitudes, config)
    distances = np.max(abs(anchors[:, None] - anchors[None]), axis=2).astype(float)
    np.fill_diagonal(distances, np.inf)
    minimum = float(distances.min())
    if minimum <= cfg['B'] + 1.5 * cfg['delta']:
        raise AssertionError('Strict separation failed')
    if not np.all((anchors >= cfg['placement_low']) & (anchors <= cfg['placement_high'])):
        raise AssertionError('Anchor margin failed')
    if np.bincount(labels).tolist() != [40, 40]:
        raise AssertionError('Template count changed')
    side = cfg['observation_side']
    # Cov(t,s) = 10**(-3*||t-s||_2).
    unit_noise = correlated_gaussian((side, side), 1,
                                    np.random.default_rng(seed_row['noise_seed']),
                                    model='exp_radial')[0]
    result.update(unit_noise=unit_noise, anchors=anchors, labels=labels, angles=angles,
                  amplitudes_variable=amplitudes,
                  placement_metadata=metadata, minimum_separation=minimum)
    return result
