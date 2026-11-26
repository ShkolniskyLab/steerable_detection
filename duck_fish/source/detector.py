from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Geometry:
    B:int=72
    L:int=1024
    observation_side:int=1096
    deletion_half_side:float=82
    M_L:int=196
    alpha:float=.05

def partition_cells(L=1024,side=82):
    # Physical center = anchor-L/2; anchor indices are 0..L-1.
    low=-L/2;high=L-1-L/2
    first=int(np.floor(low/side));last=int(np.floor(high/side))
    return list(range(first,last+1))

def extract_candidates(score,half_side=82):
    work=np.asarray(score,dtype=np.float64).copy()
    if work.ndim!=2 or not np.isfinite(work).all():raise ValueError('Finite score matrix required')
    if not np.isfinite(half_side) or half_side <= 0:
        raise ValueError('Positive finite deletion half-side required')
    # |offset| < half_side permits integer offsets through ceil(half_side)-1.
    bound=int(np.ceil(half_side))
    points=[];values=[];remaining=work.size
    while remaining:
        # np.argmax ties use row-major lexicographic order.
        flat=int(np.argmax(work));r,c=np.unravel_index(flat,work.shape)
        points.append((r,c));values.append(work[r,c])
        block=work[max(0,r-bound+1):min(work.shape[0],r+bound),
                   max(0,c-bound+1):min(work.shape[1],c+bound)]
        removed=int(np.isfinite(block).sum())
        if not removed:raise RuntimeError('No candidate-extraction progress')
        block[:]=-np.inf;remaining-=removed
    return np.asarray(points,dtype=np.int64).reshape(-1,2),np.asarray(values)

def apply_tests(scores,calibration,sigma2,alpha=.05,M_L=196):
    values=np.asarray(scores,dtype=np.float64)
    bank=np.asarray(calibration,dtype=np.float64)
    if bank.ndim!=1 or not len(bank) or not np.isfinite(bank).all() or np.any(np.diff(bank)<0):
        raise ValueError('Finite sorted calibration bank required')
    if (values.ndim!=1 or not np.isfinite(values).all() or not np.isfinite(sigma2)
            or not sigma2>0 or not 0<alpha<1 or M_L<1 or len(values)>M_L):
        raise ValueError('Invalid scores, scale or partition bound')
    counts=len(bank)-np.searchsorted(sigma2*bank,values,side='left')
    p=(counts+1)/(len(bank)+1)
    order=np.argsort(p,kind='stable');passed=np.flatnonzero(p[order]<=alpha*np.arange(1,len(p)+1)/M_L)
    k=int(passed[-1]+1) if len(passed) else 0
    cut=float(p[order[k-1]]) if k else 0.
    masks={'BH':p<=cut if k else np.zeros(len(p),bool),'Bonferroni':p<=alpha/M_L}
    info={'BH':dict(k=k,p_cutoff=cut,step_threshold=alpha*k/M_L),
          'Bonferroni':dict(k=int(masks['Bonferroni'].sum()),p_cutoff=alpha/M_L,step_threshold=alpha/M_L)}
    return p,counts,masks,info
