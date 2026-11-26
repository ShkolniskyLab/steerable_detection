from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
from detector import Geometry,extract_candidates,apply_tests,partition_cells
from evaluation import evaluate_reports
from generation import generate_scene
from fast_scores import PairedScorer


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ahash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(temp,path)
def write_npz(path,arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('wb') as stream:np.savez_compressed(stream,**arrays)
    os.replace(temp,path)
def tag(d,s):return f'variable_d{d}_s{s:g}'.replace('.','p')


def check_candidates(locations,values,g):
    assert 0<len(locations)<=g.M_L and np.all((locations>=0)&(locations<g.L))
    assert np.isfinite(values).all() and np.all(values>=0) and np.all(np.diff(values)<=0)
    distances=np.max(abs(locations[:,None]-locations[None]),axis=2).astype(float)
    np.fill_diagonal(distances,np.inf);minimum=float(distances.min())
    assert minimum>=g.deletion_half_side
    bound=int(np.ceil(g.deletion_half_side));remaining=np.ones((g.L,g.L),bool)
    for row,col in locations:
        remaining[max(0,row-bound+1):min(g.L,row+bound),max(0,col-bound+1):min(g.L,col+bound)]=False
    assert not remaining.any()
    return dict(candidate_count=len(locations),minimum_separation=minimum,uncovered_pixels=0)


def load():
    cfg=json.loads((ROOT/'config.json').read_text())
    seeds=json.loads((ROOT/'seed_map.json').read_text())['replicates']
    assert cfg['replicates']==500 and cfg['delta']==20 and cfg['B']==72 and cfg['scenarios']==['variable']
    assert cfg['amplitude_distribution']=='direct_uniform' and cfg['amplitude_uniform_bounds']==[.8,1.2]
    assert cfg['snr_values']==[.01,.015,.02,.05,.075,.1,.2]
    assert cfg['selected_dimension'] in cfg['dimensions']
    bank=np.load(ROOT/'calibration/final_null_maxima.npz')
    assert int(bank['comparison_points_per_axis'])==83 and int(bank['raw_crop_side'])==154
    assert bank['dimensions'].tolist()==cfg['dimensions'] and bank['maxima'].shape==(50000,len(cfg['dimensions']))
    assert bool(bank['unit_variance']) and int(bank['seed'])==cfg['calibration_seed']
    assert str(bank['basis_sha256'])==sha(ROOT/'inputs/representation.npz')
    banks={d:np.sort(bank['maxima'][:,j]) for j,d in enumerate(cfg['dimensions'])}
    g=Geometry(B=cfg['B'],L=cfg['L'],observation_side=cfg['observation_side'],
        deletion_half_side=cfg['candidate_separation'],M_L=cfg['M_L'],alpha=cfg['alpha'])
    assert len(partition_cells(g.L,82))**2==cfg['M_L']==196
    basis=np.load(ROOT/'inputs/representation.npz')['basis']
    assert basis.shape==(cfg['ambient_dimension'],cfg['B'],cfg['B']) and np.isfinite(basis).all()
    assert len(seeds)==cfg['replicates'] and [s['replicate'] for s in seeds]==list(range(cfg['replicates']))
    fp=dict(config_sha256=sha(ROOT/'config.json'),seed_map_sha256=sha(ROOT/'seed_map.json'),
            basis_sha256=sha(ROOT/'inputs/representation.npz'),
            calibration_sha256=sha(ROOT/'calibration/final_null_maxima.npz'))
    return cfg,seeds,g,basis,banks,fp


def completed(rep,fp,cfg):
    folder=ROOT/'evaluation/checkpoints'/f'rep{rep:04d}'
    if not folder.exists():return None
    done=json.loads((folder/'DONE.json').read_text())
    for key,value in fp.items():assert done[key]==value
    for name,key in [('data.npz','data_sha256'),('metadata.json','metadata_sha256')]:
        assert sha(folder/name)==done[key]
    meta=json.loads((folder/'metadata.json').read_text())
    assert len(meta['rows'])==2*len(cfg['dimensions'])*len(cfg['snr_values'])
    if rep==0:
        assert done['example_sha256']==meta['example_sha256']==sha(ROOT/'evaluation/example_rep0000_compact.npz')
    return meta


def compute(cfg,seed,engine,banks,fp,device):
    started=time.monotonic();rep=int(seed['replicate'])
    scene=generate_scene(cfg,seed,ROOT/'inputs/original_templates.npz')
    generated=time.monotonic();sigmas=1/(cfg['B']*np.sqrt(cfg['snr_values']))

    maps=engine.maps(scene['clean_variable'],scene['unit_noise'],sigmas)
    scored=time.monotonic()
    arrays={k:scene[k] for k in ['anchors','labels','angles','amplitudes_variable',
        'raw_rotated_norms','normalized_norms','rotated_support_radii']}
    arrays.update(snr_values=np.asarray(cfg['snr_values']),sigmas=sigmas,scenario_names=np.asarray(cfg['scenarios']),
        replicate=np.int64(rep),**{k:np.uint64(v) for k,v in seed.items() if k!='replicate'})
    rows=[];checks=[];observation_hashes={}
    for j,(snr,sigma) in enumerate(zip(cfg['snr_values'],sigmas)):
        observation_hashes[f'variable_{snr:g}']=ahash(scene['clean_variable']+sigma*scene['unit_noise'])
        for dim in cfg['dimensions']:
            noisy=maps[dim][j]
            locations,values=extract_candidates(noisy,engine.geometry.deletion_half_side)
            context=dict(replicate=rep,scenario='variable',SNR=snr,sigma=float(sigma),dimension=dim)
            checks.append(dict(context,**check_candidates(locations,values,engine.geometry)))
            p,counts,masks,thresholds=apply_tests(values,banks[dim],float(sigma*sigma),cfg['alpha'],cfg['M_L'])
            prefix=tag(dim,snr)
            arrays.update({prefix+'_locations':locations,prefix+'_scores':values,
                           prefix+'_p_values':p,prefix+'_tail_counts':counts})
            for rule,mask in masks.items():
                reports=locations[mask]
                metrics,diag=evaluate_reports(reports,dict(anchors=scene['anchors'],labels=scene['labels']),delta=20)
                assert metrics['R']==int(mask.sum())==len(reports)
                arrays[prefix+'_'+rule+'_mask']=mask
                arrays[prefix+'_'+rule+'_reported_locations']=reports
                for key in ['correct','recovered','nearest_distance']:
                    arrays[prefix+'_'+rule+'_'+key]=diag[key]
                rows.append(dict(context,rule=rule,candidate_count=len(locations),**thresholds[rule],**metrics,**fp))
    expected=2*len(cfg['snr_values'])*len(cfg['dimensions'])
    assert len(rows)==expected
    evaluated=time.monotonic()
    parent=ROOT/'evaluation/checkpoints';temp=parent/f'.rep{rep:04d}.{os.getpid()}.tmp';temp.mkdir(parents=True,exist_ok=True)
    meta=dict(replicate=rep,seeds=seed,rows=rows,candidate_checks=checks,placement=scene['placement_metadata'],
        minimum_object_separation=float(scene['minimum_separation']),
        clean_array_sha256={'variable':ahash(scene['clean_variable'])},noise_array_sha256=ahash(scene['unit_noise']),
        observation_array_sha256=observation_hashes,source_device=device,
        seconds=dict(generation=generated-started,scoring=scored-generated,evaluation=evaluated-scored),**fp)
    if rep==0:
        example=dict(arrays,clean_variable=scene['clean_variable'],unit_noise=scene['unit_noise'])
        write_npz(ROOT/'evaluation/example_rep0000_compact.npz',example)
        meta['example_sha256']=sha(ROOT/'evaluation/example_rep0000_compact.npz')
    write_npz(temp/'data.npz',arrays);write_json(temp/'metadata.json',meta)
    done=dict(replicate=rep,data_sha256=sha(temp/'data.npz'),metadata_sha256=sha(temp/'metadata.json'),
        rows=len(rows),**fp)
    if rep==0:
        done.update(example_sha256=meta['example_sha256'])
    write_json(temp/'DONE.json',done);os.replace(temp,parent/f'rep{rep:04d}')
    return meta


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--worker-index',type=int,default=0)
    ap.add_argument('--workers',type=int,default=1);ap.add_argument('--device',default='cpu')
    ap.add_argument('--replicates',help='Comma-separated replicate IDs from seed_map.json; default: all')
    args=ap.parse_args();assert 0<=args.worker_index<args.workers
    cfg,seeds,g,basis,banks,fp=load();engine=PairedScorer(basis,cfg['dimensions'],g,device=args.device)
    schedule=list(range(args.worker_index,500,args.workers)) if not args.replicates else list(map(int,args.replicates.split(',')))
    assert len(set(schedule))==len(schedule) and all(0<=v<500 for v in schedule)
    progress=ROOT/'logs'/f'worker{args.worker_index}_status.json';finished=[]
    for rep in schedule:
        try:
            meta=completed(rep,fp,cfg);resumed=meta is not None
            if meta is None:meta=compute(cfg,seeds[rep],engine,banks,fp,args.device)
            finished.append(rep);event=dict(worker=args.worker_index,replicate=rep,resumed=resumed,
                completed=len(finished),scheduled=len(schedule),seconds=meta['seconds'])
            write_json(progress,dict(state='running',**event));print(json.dumps(event),flush=True)
        except Exception as exc:
            failure=dict(worker=args.worker_index,replicate=rep,seeds=seeds[rep],error=repr(exc),traceback=traceback.format_exc(),**fp)
            write_json(ROOT/'logs'/f'failure_rep{rep:04d}.json',failure)
            write_json(progress,dict(state='failed',**failure));raise
    write_json(progress,dict(state='complete',worker=args.worker_index,completed=len(finished),replicate_ids=finished,**fp))


if __name__=='__main__':main()
