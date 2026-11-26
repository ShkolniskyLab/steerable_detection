from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

@dataclass(frozen=True)
class Template:
    name: str
    image: np.ndarray


@dataclass
class Representation:
    basis: np.ndarray
    candidate_dimensions: list[int]
    component_order: list[str]


def orthonormalize(matrix: np.ndarray, previous: np.ndarray | None = None) -> np.ndarray:
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.ndim != 2 or not np.all(np.isfinite(mat)):
        raise ValueError('Basis input must be a finite matrix')
    if previous is not None and previous.size:
        mat = mat - previous @ (previous.T @ mat)
        mat = mat - previous @ (previous.T @ mat)
    if mat.shape[1] == 0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    q, r = np.linalg.qr(mat, mode='reduced')
    diag = np.abs(np.diag(r))
    tolerance = 1e-10 * max(1.0, float(diag.max(initial=0.0)))
    if len(diag) == mat.shape[1] and np.all(diag > tolerance):
        return q
    # Unpivoted QR diagonal pruning can lose span, e.g. [e1,e1,e2].
    u, singular, _ = np.linalg.svd(mat, full_matrices=False)
    tolerance = 1e-10 * max(1.0, float(singular.max(initial=0.0)))
    return u[:, singular > tolerance]


def build_representation_from_blocks(
    templates: list[Template], blocks: list[np.ndarray], names: list[str],
    complete_blocks: list[bool], ordering: str = 'maximin',
) -> Representation:
    """Prefixes span complete angular blocks; individual QR increments need not."""
    if ordering != 'maximin':
        raise ValueError(f'Unknown ordering: {ordering}')
    if not templates or not blocks or not (len(blocks) == len(names) == len(complete_blocks)):
        raise ValueError('Nonempty aligned templates, blocks and metadata required')
    if len(set(names)) != len(names):
        raise ValueError('Component names must be unique for deterministic ties')
    if not all(complete_blocks):
        raise ValueError('Only complete angular components may enter the candidate family')
    size = int(templates[0].image.shape[0])
    if any(t.image.shape != (size, size) or not np.all(np.isfinite(t.image)) for t in templates):
        raise ValueError('Templates must be finite square arrays of equal size')
    template_matrix = np.column_stack([t.image.reshape(-1) for t in templates])
    original_blocks = []
    for name, raw in zip(names, blocks):
        raw = np.asarray(raw, dtype=np.float64)
        if raw.ndim != 2 or raw.shape[0] != size * size or raw.shape[1] == 0:
            raise ValueError(f'Invalid angular component {name}')
        q = orthonormalize(raw)
        if q.shape[1] != raw.shape[1]:
            raise ValueError(f'Rank deficient angular component {name}')
        original_blocks.append(q)
    selected_basis = np.empty((size * size, 0), dtype=np.float64)
    current = np.zeros(len(templates), dtype=np.float64)
    remaining = list(range(len(original_blocks)))
    order, increments = [], []
    while remaining:
        options = sorted(remaining, key=lambda i: names[i])
        proposals = []
        for i in options:
            increment = orthonormalize(original_blocks[i], selected_basis)
            if increment.shape[1] != original_blocks[i].shape[1]:
                raise ValueError(f'Angular component {names[i]} loses rank against selected components')
            updated = current + np.sum((increment.T @ template_matrix) ** 2, axis=0)
            objective = float(np.min(updated))
            proposals.append((i, increment, updated, objective))
        # Stable component-name ordering; exact ties choose the first option.
        chosen_pos = int(np.argmax([item[3] for item in proposals]))
        chosen, winning_increment, updated, _ = proposals[chosen_pos]
        selected_basis = np.column_stack([selected_basis, winning_increment])
        current = updated
        order.append(chosen)
        increments.append(winning_increment)
        remaining.remove(chosen)
    gram_error = float(np.max(np.abs(selected_basis.T @ selected_basis - np.eye(selected_basis.shape[1]))))
    if not np.isfinite(gram_error) or gram_error > 1e-8:
        raise ValueError(f'Final component basis is not orthonormal: {gram_error}')
    ordered_names = [names[i] for i in order]
    dimensions = np.cumsum([q.shape[1] for q in increments]).astype(int).tolist()
    return Representation(
        basis=selected_basis.T.reshape(-1, size, size), candidate_dimensions=dimensions,
        component_order=ordered_names,
    )


@lru_cache(maxsize=4)
def _cached_sqrt_spectrum(shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    rows, cols = np.arange(2*h, dtype=float), np.arange(2*w, dtype=float)
    dr = np.minimum(rows, 2*h-rows)[:, None]
    dc = np.minimum(cols, 2*w-cols)[None, :]
    # Cov(Z(t), Z(s)) = 10^(-3 ||t-s||_2).
    t1 = -math.log(1e-15)/5.0
    cov = np.exp(-t1*np.sqrt(dr**2+dc**2))
    eig = np.fft.fft2(cov).real
    if not np.all(np.isfinite(eig)) or eig.min() < -1e-8:
        raise ValueError(f'Embedded covariance is not positive semidefinite: {eig.min()}')
    result = np.sqrt(np.maximum(eig, 0.0))
    result.flags.writeable = False
    return result


def sqrt_spectrum(shape: tuple[int, int], model: str = 'exp_radial') -> np.ndarray:
    shape = tuple(map(int, shape))
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError('Positive 2D shape required')
    if model != 'exp_radial':
        raise ValueError(f'Unknown covariance model: {model}')
    return _cached_sqrt_spectrum(shape)


def correlated_gaussian(shape: tuple[int, int], n: int,
                        rng: np.random.Generator, model: str = 'exp_radial') -> np.ndarray:
    h, w = map(int, shape)
    if n < 1:
        raise ValueError('At least one Gaussian sample is required')
    spec = sqrt_spectrum((h, w), model)
    white = rng.standard_normal((int(n), 2*h, 2*w))
    field = np.fft.ifft2(np.fft.fft2(white, axes=(-2,-1))*spec, axes=(-2,-1)).real


    return np.array(field[:, :h, :w], dtype=np.float64, copy=True)


def _correlation_chunks(image: np.ndarray, basis: np.ndarray, chunk: int = 4):
    image = np.asarray(image, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.float64)
    if image.ndim == 2:
        image = image[None]
    if image.ndim != 3 or basis.ndim != 3 or basis.shape[1] != basis.shape[2]:
        raise ValueError('Expected image[n,h,w] and square basis[k,B,B]')
    if chunk < 1 or not np.all(np.isfinite(image)) or not np.all(np.isfinite(basis)):
        raise ValueError('Inputs must be finite and chunk positive')
    _, h, w = image.shape; k, b, _ = basis.shape
    if k == 0 or min(h,w) < b:
        raise ValueError('Nonempty basis and image at least as large as basis required')
    out_h, out_w = h-b+1, w-b+1
    fft_shape = (h+b-1,w+b-1)
    image_fft = np.fft.rfft2(image,s=fft_shape,axes=(-2,-1))
    for start in range(0,k,int(chunk)):
        atoms = basis[start:start+int(chunk),::-1,::-1]
        atom_fft = np.fft.rfft2(atoms,s=fft_shape,axes=(-2,-1))
        conv = np.fft.irfft2(image_fft[:,None]*atom_fft[None],s=fft_shape,axes=(-2,-1))
        yield start, conv[:,:,b-1:b-1+out_h,b-1:b-1+out_w]


def fft_correlations(image: np.ndarray, basis: np.ndarray, chunk: int = 4) -> np.ndarray:
    a = np.asarray(image); n = 1 if a.ndim == 2 else a.shape[0]
    count = n*len(basis)*(a.shape[-2]-basis.shape[1]+1)*(a.shape[-1]-basis.shape[2]+1)
    if count*8 > 512*1024**2:
        raise MemoryError('Full response tensor exceeds 512 MiB; use candidate_maxima')
    return np.concatenate([values.copy() for _,values in _correlation_chunks(image,basis,chunk)],axis=1)


def candidate_maxima(images: np.ndarray, representation: Representation,
                     max_dim: int | None = None, *, batch_size: int = 8, chunk: int = 4) -> np.ndarray:
    images = np.asarray(images,dtype=np.float64)
    if images.ndim == 2:
        images = images[None]
    if images.ndim != 3 or batch_size < 1:
        raise ValueError('Expected images[n,h,w] and positive batch size')
    maximum = representation.basis.shape[0] if max_dim is None else int(max_dim)
    if maximum < 1 or maximum > representation.basis.shape[0]:
        raise ValueError('Invalid maximum basis dimension')
    dims = [d for d in representation.candidate_dimensions if d <= maximum]
    if not dims:
        raise ValueError('No complete candidate within requested dimension')
    output = np.empty((len(images),len(dims)),dtype=np.float64)
    wanted = {d:j for j,d in enumerate(dims)}
    for begin in range(0,len(images),batch_size):
        batch = images[begin:begin+batch_size]
        b = representation.basis.shape[1]
        score = np.zeros((len(batch),batch.shape[1]-b+1,batch.shape[2]-b+1))
        for start,values in _correlation_chunks(batch,representation.basis[:dims[-1]],chunk):
            for j in range(values.shape[1]):
                response = values[:,j];score += response*response
                d = start+j+1
                if d in wanted:
                    output[begin:begin+len(batch),wanted[d]] = score.max(axis=(-2,-1))
    return output
