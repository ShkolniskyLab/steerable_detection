from pathlib import Path
import argparse,json,time
import numpy as np
from scipy import fft,ndimage
from build_fourier_bessel import radial_values
ROOT=Path(__file__).resolve().parent.parent

def bounds(envelope,dr,cell,B,separation,radius):
    tail=np.maximum.accumulate(np.asarray(envelope)[::-1])[::-1]
    def E(x):
        x=np.asarray(x);idx=np.floor((x-radius)/dr+1e-10).astype(int)
        return np.where(x<=B,tail[np.clip(idx,0,len(tail)-1)],-np.inf)
    lo=np.arange(separation-B,B,cell);hi=np.minimum(lo+cell,B)
    u1=float(max(envelope));u2=float(np.max(E(lo)+E(separation-hi)))
    u3=float(np.max(E(lo)[:,None]+E(np.hypot((separation-hi)[:,None],lo[None,:]))+
                   E(np.hypot((separation-hi)[:,None],(separation-hi)[None,:]))))
    left_other=E(np.hypot(lo[:,None],(separation-hi)[None,:]))
    right_other=E(np.hypot((separation-hi)[:,None],(separation-hi)[None,:]));u4=-np.inf
    for a0,a1 in zip(lo,hi):
        left=np.max(E(np.hypot(a0,lo))[None,:]+left_other,axis=1)
        right=np.max(E(np.hypot(separation-a1,lo))[None,:]+right_other,axis=1)
        u4=max(u4,float(np.max(left+right)))
    return {'k1':u1,'k2':u2,'k3':u3,'k4':u4,'U':max(u1,u2,u3,u4)}

def integrate(inputs,out,delta):
    began=time.monotonic();cfg=json.loads((inputs/'construction_parameters.json').read_text())
    cfg['delta']=delta
    rep=np.load(inputs/'representation.npz');original=np.load(inputs/'original_templates.npz')
    B=cfg['B'];R=B/2;separation=B+1.5*cfg['delta']
    radius=cfg['delta']/2; radii=np.arange(radius,B+.125,.25);angles=np.arange(256)*2*np.pi/256
    xq=radii[:,None]*np.cos(angles);yq=radii[:,None]*np.sin(angles);levels=[]
    for step in cfg['localization_integration_steps']:
        n=round(B/step);q=(np.arange(n)+.5)*step-R;y,x=np.meshgrid(q,q,indexing='ij')
        rho=np.hypot(y,x);theta=np.arctan2(y,x);pad=fft.next_fast_len(2*n)
        f=np.stack([ndimage.map_coordinates(t,[y+o[0],x+o[1]],order=1,mode='constant',cval=0,prefilter=False)
                    for t,o in zip(original['templates'],original['origins'])])
        assert not np.any(f[:,rho>=R]!=0)
        ft=fft.rfft2(f,s=(pad,pad),workers=4);coords=np.array([pad//2+yq/step,pad//2+xq/step])
        cumulative=np.zeros((2,len(radii),len(angles)));denom=np.zeros(2);rows=[];gram_worst=0
        for i,m in enumerate(rep['order']):
            values=np.moveaxis(radial_values(int(m),rep[f'zeros_{m}'],rho,R),-1,0);values[:,rho>=R]=0
            if m==0:values/=np.sqrt(2*np.pi)
            else:values=np.concatenate([values*np.cos(m*theta)/np.sqrt(np.pi),values*np.sin(m*theta)/np.sqrt(np.pi)])
            gram=values.reshape(len(values),-1)@values.reshape(len(values),-1).T*step**2
            gram_worst=max(gram_worst,float(np.max(np.abs(gram-np.eye(len(values))))))
            vf=fft.rfft2(values,s=(pad,pad),workers=4)
            for t in range(2):
                for k in range(len(values)):
                    corr=np.fft.fftshift(fft.irfft2(vf[k].conj()*ft[t],s=(pad,pad),workers=4))*step**2
                    denom[t]+=corr[pad//2,pad//2]**2
                    cumulative[t]+=ndimage.map_coordinates(corr,coords,order=3,mode='constant',cval=0,prefilter=True)**2
            ratios=np.sqrt(cumulative/denom[:,None,None]);ratios[:,-1,:]=0
            env=ratios.max(axis=(0,2));coarse=ratios[:,::2,::2].max(axis=(0,2))
            t,j,k=np.unravel_index(ratios.argmax(),ratios.shape)
            rows.append({'candidate_index':i,'dimension':int(rep['dimensions'][i]),'denominators':denom.tolist(),
                         'envelope':env.tolist(),'coarse_envelope':coarse.tolist(),
                         'single_witness':{'template':int(t),'radius':float(radii[j]),'theta':float(angles[k]),'ratio':float(ratios[t,j,k])}})
            if i%6==0:print('envelope',step,int(rep['dimensions'][i]),float(env.max()),'seconds',time.monotonic()-began,flush=True)
        level={'integration_h':step,'maximum_component_Gram_error':gram_worst,'candidates':rows};levels.append(level)
        (out/f'localization_h{step}.json').write_text(json.dumps(level,indent=2)+'\n')
    return summarize(levels,B,delta)

def summarize(levels,B,delta):
    separation=B+1.5*delta;radius=delta/2
    assert [level['integration_h'] for level in levels]==[.5,.25]
    assert len(levels[0]['candidates'])==len(levels[1]['candidates'])==18
    radial_count=len(np.arange(radius,B+.125,.25))
    decisions=[]
    for a,b in zip(levels[0]['candidates'],levels[1]['candidates']):
        assert a['dimension']==b['dimension'] and a['candidate_index']==b['candidate_index']
        assert len(a['envelope'])==len(b['envelope'])==radial_count
        assert len(b['coarse_envelope'])==len(range(0,radial_count,2))
        fine=bounds(b['envelope'],.25,.25,B,separation,radius);coarse=bounds(a['envelope'],.25,.5,B,separation,radius)
        geometry=bounds(b['envelope'],.25,.5,B,separation,radius)
        sampling=bounds(b['coarse_envelope'],.5,.5,B,separation,radius)
        change=max(abs(fine['U']-coarse['U']),abs(fine['U']-geometry['U']),abs(fine['U']-sampling['U']),
                   float(np.max(abs(np.asarray(a['envelope'])-b['envelope']))),
                   float(np.max(abs(np.asarray(b['envelope'])[::2]-b['coarse_envelope']))),levels[1]['maximum_component_Gram_error'])
        U=fine['U'];tolerance=min(.005,.1*abs(1-U));passed=bool(U<1 and change<tolerance)
        decisions.append({'candidate_index':b['candidate_index'],'dimension':b['dimension'],'U':U,'bounds_by_cardinality':fine,
                          'stability_change':change,'stability_tolerance':tolerance,'numerical_pass':passed})
    for row in decisions:
        row.update(margin=1-row['U'])
    result={'B':B,'delta':delta,'separation':separation,'method':'Sampled envelope and quadrant packing bound.',
            'template_lift':'Bilinear rotation of the original 64x64 template about its intensity centroid.',
            'radial_functions':'Bessel functions evaluated analytically.',
            'candidates':decisions,'eligible_indices':[r['candidate_index'] for r in decisions if r['numerical_pass']],
            'settings':{'integration_h':[.5,.25],'radial_steps':[.25,.5],'direction_counts':[256,128],'coordinate_cell_widths':[.25,.5]}}
    result['eligible_dimensions']=[r['dimension'] for r in decisions if r['numerical_pass']]
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--inputs',type=Path,default=ROOT/'inputs')
    ap.add_argument('--output-directory',type=Path,required=True)
    ap.add_argument('--delta',type=int,choices=[20],default=20)
    ap.add_argument('--envelopes',type=Path,help='Recompute decisions from saved integration levels')
    args=ap.parse_args();out=args.output_directory.resolve();out.mkdir(parents=True,exist_ok=False)
    if args.envelopes:
        levels=[json.loads((args.envelopes/f'localization_h{step}.json').read_text()) for step in [.5,.25]]
        cfg=json.loads((args.inputs/'construction_parameters.json').read_text())
        result=summarize(levels,cfg['B'],args.delta)
    else:result=integrate(args.inputs.resolve(),out,args.delta)
    (out/'localization.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'eligible_dimensions':result['eligible_dimensions']}),flush=True)

if __name__=='__main__':main()
