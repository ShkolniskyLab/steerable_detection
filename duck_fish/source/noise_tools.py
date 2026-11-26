import numpy as np
from scipy import fft
import simulation_helpers as h

def fields(seed, indices):

    spectrum = h.sqrt_spectrum((153,153), model='exp_radial')
    white = np.stack([np.random.default_rng(np.random.SeedSequence([seed,int(i)])).
                      standard_normal((306,306)) for i in indices])
    z = fft.irfft2(fft.rfft2(white,workers=1)*spectrum[None,:,:154],
                  s=(306,306),workers=1)
    return np.array(z[:,:154,:154], copy=True)


class Maxima:
    def __init__(self, basis, dimensions, points=83):
        self.basis, self.dimensions, self.points = basis, list(dimensions), points
        raw = 72+points-1
        # Circular aliasing affects indices 0..70; valid correlations at
        # indices 71..raw-1 are unchanged.
        self.side = fft.next_fast_len(raw)
        self.kernels = fft.rfft2(basis[:,::-1,::-1],s=(self.side,)*2,workers=1)

    def calculate(self, z):
        raw = 72+self.points-1
        xf = fft.rfft2(z[:,:raw,:raw],s=(self.side,)*2,workers=1)
        score = np.zeros((len(z),self.points,self.points))
        full = []
        for j,kf in enumerate(self.kernels):
            response = fft.irfft2(xf*kf,s=(self.side,)*2,workers=1)[:,71:raw,71:raw]
            score += response**2
            if j+1 in self.dimensions:
                full.append(score.max(axis=(1,2)))
        return np.stack(full,axis=1)

