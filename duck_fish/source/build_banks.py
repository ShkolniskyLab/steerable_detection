from pathlib import Path
import argparse,csv,hashlib,json,os,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from scipy import fft
import simulation_helpers as h
from noise_tools import fields,Maxima

ROOT=Path(__file__).resolve().parent.parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

class Engine:
    def __init__(self,basis,dims,device):
        self.dims=list(map(int,dims));self.device=device;self.raw=154;self.side=fft.next_fast_len(154)
        if device=='cpu':self.cpu=Maxima(basis[:max(dims)],self.dims,83)
        else:
            import torch
            self.t=torch;torch.set_num_threads(1)
            self.kernels=torch.fft.rfft2(torch.as_tensor(basis[:max(dims),::-1,::-1].copy(),dtype=torch.float64,device=device),s=(self.side,self.side))
    def calculate(self,z):
        if self.device=='cpu':return self.cpu.calculate(z)
        t=self.t;transformed=t.fft.rfft2(t.as_tensor(z,dtype=t.float64,device=self.device),s=(self.side,self.side))
        score=t.zeros((len(z),83,83),dtype=t.float64,device=self.device);full=[]
        for start in range(0,len(self.kernels),4):
            response=t.fft.irfft2(transformed[:,None]*self.kernels[None,start:start+4],s=(self.side,self.side))[:,:,71:154,71:154]
            for j in range(response.shape[1]):
                score+=response[:,j]**2
                if start+j+1 in self.dims:
                    full.append(score.amax(dim=(1,2)).cpu().numpy())
        return np.stack(full,axis=1)


def load_inputs(inputs):
    rep=np.load(inputs/'representation.npz');basis=rep['basis'];dims=rep['dimensions'].tolist()
    screen=json.loads((inputs/'localization.json').read_text())
    assert basis.shape==(123,72,72) and dims[-1]==123 and len(dims)==18
    assert np.isfinite(basis).all() and np.all(np.diff(dims)>0)
    assert screen['B']==72 and screen['delta']==20 and screen['separation']==102
    assert [r['dimension'] for r in screen['candidates']]==dims
    eligible=[r['dimension'] for r in screen['candidates'] if r['numerical_pass']]
    assert eligible and eligible==screen['eligible_dimensions']
    return rep,basis,dims,screen,sorted(set(eligible+[len(basis)]))

def validate(inputs,device):
    _,basis,dims,_,_=load_inputs(inputs);ix=[0,1,31,4999]
    z=fields(2026112323,ix);full=Engine(basis,dims,device).calculate(z)
    representation=h.Representation(basis,dims,[])
    reference=h.candidate_maxima(z,representation,batch_size=1)
    errors=dict(full_linear_max_error=float(np.max(abs(full-reference))))
    field=h.correlated_gaussian((153,153),1,np.random.default_rng(np.random.SeedSequence([2026112323,0])),model='exp_radial')[0]
    errors['field153_max_error']=float(np.max(abs(z[0,:153,:153]-field)))
    responses=h.fft_correlations(z[:1],basis);direct_error=0.
    witnesses=[[0,0],[0,82],[41,41],[82,0],[82,82],[17,53]]
    for row,col in witnesses:
        direct=np.sum(basis*z[0,row:row+72,col:col+72],axis=(1,2))
        direct_error=max(direct_error,float(np.max(abs(direct-responses[0,:,row,col]))))
    errors['direct_response_max_error']=direct_error
    assert max(errors.values())<1e-9 and direct_error<1e-12 and errors['field153_max_error']<1e-12
    assert int(np.floor((1023-512)/82))-int(np.floor(-512/82))+1==14
    return dict(device=device,errors=errors,sample_indices=ix,
                selection_seed=2026112323,reporting_seed=2026112325,
                comparison_side=82,comparison_points=83,raw_crop_side=154,embedding_side=306,M_L=196)

def selection_table(inputs,bankpath,output):
    rep,basis,dims,screen,_=load_inputs(inputs);bank=np.load(bankpath)
    assert bank['maxima'].shape==(5000,len(dims)) and int(bank['seed'])==2026112323
    assert bank['dimensions'].tolist()==dims and int(bank['comparison_points_per_axis'])==83
    assert np.isfinite(bank['maxima']).all() and bool(bank['unit_variance'])
    coefficients=np.cumsum((basis.reshape(123,-1)@rep['templates'].reshape(2,-1).T)**2,axis=0)
    eta=bank['maxima'].mean(0);energy=np.min(coefficients[np.asarray(dims)-1],axis=1);psnr=energy/eta
    eligible=[i for i,r in enumerate(screen['candidates']) if r['numerical_pass']]
    winner=eligible[int(np.argmax(psnr[eligible]))];rows=[]
    for i,(dimension,loc) in enumerate(zip(dims,screen['candidates'])):
        rows.append(dict(candidate_index=i,dimension=dimension,identifier=f'nested_{i:02d}_dim{dimension}',
            angular_frequencies=','.join(map(str,rep['order'][:i+1])),
            duck_projection_energy=float(coefficients[dimension-1,0]),fish_projection_energy=float(coefficients[dimension-1,1]),
            minimum_projection_energy=float(energy[i]),localization_U=loc['U'],localization_margin=loc['margin'],
            stability_change=loc['stability_change'],stability_tolerance=loc['stability_tolerance'],
            numerical_localization_pass=loc['numerical_pass'],selection_samples=5000,selection_seed=2026112323,
            selection_points=83,eta_peak=float(eta[i]),eta_MC_SE=float(bank['maxima'][:,i].std(ddof=1)/np.sqrt(5000)),
            pSNR=float(psnr[i]),selected=i==winner))
    table=output/'inputs/numerical_selection.csv';table.parent.mkdir(parents=True,exist_ok=True)
    with table.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(selected_dimension=dims[winner],eligible_dimensions=[dims[i] for i in eligible],
        evaluation_dimensions=sorted(set([dims[i] for i in eligible]+[123])),parent_dimension=123,
        parent_passes_localization=screen['candidates'][-1]['numerical_pass'],
        selection_samples=5000,selection_seed=2026112323,comparison_points=83,
        eta_peak=float(eta[winner]),minimum_projection_energy=float(energy[winner]),pSNR=float(psnr[winner]),
        selection_bank_sha256=sha(bankpath))
    write_json(output/'selection/selection.json',result)
    return result

def run(inputs,output,action,device,batch):
    _,basis,dims,_,reporting=load_inputs(inputs);selection=action=='selection';dims=dims if selection else reporting
    seed,count=(2026112323,5000) if selection else (2026112325,50000)
    path=output/('selection/selection_maxima.npz' if selection else 'calibration/final_null_maxima.npz')
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    engine=Engine(basis,dims,device);columns=[];started=time.monotonic()
    for start in range(0,count,batch):
        end=min(count,start+batch);maxima=engine.calculate(fields(seed,range(start,end)))
        assert maxima.shape==(end-start,len(dims)) and np.isfinite(maxima).all()
        assert np.all(np.diff(maxima,axis=1)>=-1e-9)
        columns.append(maxima)
        if start==0 or end//1024!=start//1024 or end==count:
            print(json.dumps(dict(action=action,completed=end,total=count,seconds=time.monotonic()-started)),flush=True)
    maxima=np.concatenate(columns)
    temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,maxima=maxima,dimensions=dims,seed=seed,samples=count,
        sample_indices=np.arange(count),unit_variance=True,comparison_points_per_axis=83,comparison_geometric_side=82,
        raw_crop_side=154,embedding_side=306,delta=20,B=72,basis_sha256=sha(inputs/'representation.npz'));temp.replace(path)
    result=dict(action=action,samples=count,dimensions=dims,seed=seed,device=device,
                output=str(path),mean_maxima=maxima.mean(0).tolist(),seconds=time.monotonic()-started)
    if selection:result['selection']=selection_table(inputs,path,output)
    write_json(output/f'{action}_summary.json',result)
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['validate','selection','reporting','table'])
    ap.add_argument('--inputs',type=Path,default=ROOT/'inputs')
    ap.add_argument('--output-directory',type=Path,required=True)
    ap.add_argument('--bank',type=Path,help='Selection bank for the table command')
    ap.add_argument('--device',default='cpu');ap.add_argument('--batch',type=int,default=128)
    args=ap.parse_args();inputs=args.inputs.resolve();output=args.output_directory.resolve()
    if args.batch<1:raise ValueError('Positive batch required')
    if output==ROOT or output==inputs or inputs in output.parents:
        raise ValueError('Use a generated output directory outside the supplied inputs')
    if args.action=='table':
        if args.bank is None:ap.error('--bank is required for table')
        result=selection_table(inputs,args.bank.resolve(),output)
    else:
        result=validate(inputs,args.device)
        write_json(output/'bank_validation.json',result)
        if args.action!='validate':result=run(inputs,output,args.action,args.device,args.batch)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
