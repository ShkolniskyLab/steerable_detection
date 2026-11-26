"""q_y = q_clean + 2*sigma*sum(mu_j*nu_j) + sigma**2*q_noise."""
import hashlib
import numpy as np
from scipy import fft
from detector import Geometry


class PairedScorer:
    """Project the clean scene and noise; return scores[SNR, row, column]."""

    def __init__(self,basis,dimensions,geometry=Geometry(),device='cpu'):
        self.geometry=geometry
        self.basis=np.array(basis,dtype=np.float64,order='C',copy=True)
        self.dimensions=tuple(int(d) for d in dimensions)
        self.device=str(device)
        if (self.basis.ndim!=3 or self.basis.shape[1:]!=(geometry.B,geometry.B)
                or not np.isfinite(self.basis).all()):
            raise ValueError('Finite fixed basis with declared BxB filters required')
        if (not self.dimensions or len(set(self.dimensions))!=len(self.dimensions)
                or not all(1<=d<=len(self.basis) for d in self.dimensions)):
            raise ValueError('Distinct nested dimensions required')
        if geometry.L<1 or geometry.observation_side<geometry.B+geometry.L-1:
            raise ValueError('Observation must contain every retained correlation window')
        self.basis_sha256=hashlib.sha256(self.basis.tobytes()).hexdigest()
        self.basis.flags.writeable=False
        self.side=fft.next_fast_len(geometry.observation_side+geometry.B-1)
        flipped=self.basis[:max(self.dimensions),::-1,::-1]
        if self.device=='cpu':
            self.kernels=fft.rfft2(flipped,s=(self.side,self.side),workers=1)
        else:
            import torch
            self.torch=torch
            torch_device=torch.device(self.device)
            if torch_device.type!='cuda':raise ValueError('Supported devices are cpu and cuda')
            self.kernels=torch.fft.rfft2(
                torch.as_tensor(flipped.copy(),dtype=torch.float64,device=torch_device),
                s=(self.side,self.side))

    def check_basis(self):
        if hashlib.sha256(np.ascontiguousarray(self.basis).tobytes()).hexdigest()!=self.basis_sha256:
            raise RuntimeError('Score basis does not match the stored basis')
        return True

    def maps(self,clean_variable,unit_noise,sigmas):
        self.check_basis()
        g=self.geometry
        components=np.stack([np.asarray(a,dtype=np.float64) for a in
            (clean_variable,unit_noise)])
        scales=np.asarray(sigmas,dtype=np.float64)
        if components.shape!=(2,g.observation_side,g.observation_side) or not np.isfinite(components).all():
            raise ValueError('Two finite arrays on the declared observation domain required')
        if scales.ndim!=1 or not len(scales) or not np.isfinite(scales).all() or np.any(scales<0):
            raise ValueError('A nonempty vector of finite nonnegative sigmas is required')
        if self.device=='cpu':
            transformed=fft.rfft2(components,s=(self.side,self.side),workers=1)
            qclean=np.zeros((g.L,g.L),dtype=np.float64)
            qnoise=np.zeros((g.L,g.L),dtype=np.float64)
            cross=np.zeros((g.L,g.L),dtype=np.float64)
            sigma=scales[:,None,None]
        else:
            t=self.torch
            transformed=t.fft.rfft2(t.as_tensor(components,dtype=t.float64,device=self.device),s=(self.side,self.side))
            qclean=t.zeros((g.L,g.L),dtype=t.float64,device=self.device)
            qnoise=t.zeros((g.L,g.L),dtype=t.float64,device=self.device)
            cross=t.zeros((g.L,g.L),dtype=t.float64,device=self.device)
            sigma=t.as_tensor(scales,dtype=t.float64,device=self.device)[:,None,None]
        result={}
        for start in range(0,max(self.dimensions),4):
            kernels=self.kernels[start:min(start+4,max(self.dimensions))]
            if self.device=='cpu':
                response=fft.irfft2(transformed[:,None]*kernels[None],s=(self.side,self.side),workers=1)
            else:
                response=t.fft.irfft2(transformed[:,None]*kernels[None],s=(self.side,self.side))
            response=response[:,:,g.B-1:g.B-1+g.L,g.B-1:g.B-1+g.L]
            for j in range(response.shape[1]):
                mu=response[0,j]
                nu=response[1,j]
                qclean+=mu*mu
                qnoise+=nu*nu
                cross+=2*mu*nu
                dimension=start+j+1
                if dimension in self.dimensions:
                    score=qclean[None]+sigma*cross[None]+(sigma*sigma)*qnoise[None]
                    result[dimension]=score if self.device=='cpu' else score.detach().cpu().numpy()
        return result
