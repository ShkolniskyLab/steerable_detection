from pathlib import Path
import argparse,csv,hashlib,json,time
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import jn_zeros,jv
import simulation_helpers as h

ROOT=Path(__file__).resolve().parent.parent


def write_csv(out,name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def rotations(original,B,n):
    yy,xx=np.mgrid[:B,:B]-(B-1)/2
    angles=np.arange(n)*360/n;groups=[]
    for image,origin in zip(original['templates'],original['origins']):
        columns=[]
        for degree in angles:
            theta=np.deg2rad(degree);c,s=np.cos(theta),np.sin(theta)
            a=map_coordinates(image,[origin[0]+c*yy+s*xx,origin[1]-s*yy+c*xx],order=1,mode='constant',cval=0,prefilter=False)
            assert np.all(a[np.hypot(xx,yy)>=B/2]==0)
            columns.append((a/np.linalg.norm(a)).ravel())
        groups.append(np.column_stack(columns))
    return np.column_stack(groups),angles


def radial_values(m,zeros,rho,R):
    zeros=np.asarray(zeros)
    return np.sqrt(2)/(R*np.abs(jv(m+1,zeros))) * jv(m,rho[...,None]*zeros/R)


def atom_block(m,zeros,B):
    yy,xx=np.mgrid[:B,:B]-(B-1)/2;rho=np.hypot(xx,yy);theta=np.arctan2(yy,xx)
    radial=radial_values(m,zeros,rho,B/2);radial[rho>=B/2]=0
    if m==0:values=radial/np.sqrt(2*np.pi)
    else:values=np.concatenate([radial*np.cos(m*theta)[...,None],radial*np.sin(m*theta)[...,None]],axis=-1)/np.sqrt(np.pi)
    return values.reshape(B*B,-1)


def build(inputs,out):
    out.mkdir(parents=True,exist_ok=False)
    began=time.monotonic();cfg=json.loads((inputs/'construction_parameters.json').read_text())
    orig=np.load(inputs/'original_templates.npz');B=cfg['B'];target=1-cfg['minimum_retained_squared_norm']
    coarse,coarse_angles=rotations(orig,B,cfg['coarse_rotation_count']);coarse_n=len(coarse_angles)
    dense=None;energy=np.zeros(coarse.shape[1]);dense_energy=None
    modes=[]
    for m in range(cfg['maximum_angular_frequency_to_enumerate']+1):
        zeros=jn_zeros(m,cfg['radial_zeros_per_angular_frequency_to_enumerate'])
        for j,z in enumerate(zeros,1):
            if z<=cfg['maximum_bessel_zero']:modes.append((float(z),m,j))
    modes.sort();q=np.empty((B*B,0));chosen=[];coarse_rows=[];dense_coeff=None
    coarse_first_dimension=None
    for z,m,j in modes:
        increment=h.orthonormalize(atom_block(m,[z],B),q)
        assert increment.shape[1]==(1 if m==0 else 2)
        q=np.column_stack([q,increment]);energy+=np.sum((increment.T@coarse)**2,axis=0)
        err=(1-energy).reshape(2,coarse_n)
        row={'bessel_zero_cutoff':z,'added_angular_frequency':m,'added_radial_order':j,'dimension':q.shape[1],
             'duck_max_squared_error_36':float(err[0].max()),'fish_max_squared_error_36':float(err[1].max())}
        coarse_rows.append(row);chosen.append((z,m,j))
        if len(chosen)%25==0:print(json.dumps(row),flush=True)
        if dense is None and err.max()<=target:
            coarse_first_dimension=q.shape[1]
            dense,dense_angles=rotations(orig,B,cfg['dense_rotation_count'])
            dense_coeff=q.T@dense;dense_energy=np.sum(dense_coeff**2,axis=0)
            print('DENSE CHECK START',q.shape[1],flush=True)
        elif dense is not None:
            c=increment.T@dense;dense_coeff=np.vstack([dense_coeff,c]);dense_energy+=np.sum(c*c,axis=0)
        if dense is not None:
            dense_err=(1-dense_energy).reshape(2,len(dense_angles))
            print('DENSE',q.shape[1],dense_err.max(axis=1).tolist(),flush=True)
            if dense_err.max()<=target:break
    else:raise RuntimeError('90% target not reached below the Nyquist cap.')
    gram_error=float(np.max(abs(q.T@q-np.eye(q.shape[1]))));assert gram_error<1e-10
    cumulative=np.cumsum(dense_coeff*dense_coeff,axis=0);curve=[]
    for row in coarse_rows:
        e=(1-cumulative[row['dimension']-1]).reshape(2,-1)
        for index,name in enumerate(['duck','fish']):
            curve.append({'family':'fourier_bessel_spectral_cutoff','dimension':row['dimension'],
                          'bessel_zero_cutoff':row['bessel_zero_cutoff'],'template':name,
                          'rotation_count':len(dense_angles),'max_relative_squared_error':float(e[index].max()),
                          'min_retained_squared_norm':float(1-e[index].max()),
                          'mean_relative_squared_error':float(e[index].mean()),
                          'worst_angle_degrees':float(dense_angles[e[index].argmax()])})
    by_m={m:[z for z,k,j in chosen if k==m] for m in sorted({m for z,m,j in chosen})}
    originals=[h.Template(name,coarse[:,i*coarse_n].reshape(B,B))
               for i,name in enumerate(['duck','fish'])]
    blocks=[atom_block(m,zeros,B) for m,zeros in by_m.items()]
    rep=h.build_representation_from_blocks(originals,blocks,[f'ell{m:03d}' for m in by_m],[True]*len(by_m),ordering='maximin')
    order=[int(name[3:]) for name in rep.component_order];basis=rep.basis.reshape(len(rep.basis),-1).T
    coeff=basis.T@dense;retained=np.sum(coeff*coeff,axis=0);errors=(1-retained).reshape(2,-1)
    span_error=float(np.max(abs(retained-dense_energy)));assert span_error<1e-11 and errors.max()<=target
    np.savez_compressed(out/'representation.npz',basis=rep.basis,dimensions=rep.candidate_dimensions,order=order,
                        templates=np.stack([t.image for t in originals]),origins=orig['origins'],
                        **{f'zeros_{m}':zeros for m,zeros in by_m.items()})

    raw=np.column_stack(blocks);witnesses=[0,len(dense_angles)]
    for t in range(2):witnesses.extend((t*len(dense_angles)+np.argsort(errors[t])[-3:]).tolist())
    u=dense[:,witnesses];lstsq=np.linalg.lstsq(raw,u,rcond=None)[0]
    ls_error=float(np.max(abs(raw@lstsq-basis@(basis.T@u))));assert ls_error<1e-11
    direct=[];summary=[];detail=[]
    for i,name in enumerate(['duck','fish']):
        n=len(dense_angles);j=int(errors[i].argmax());u=dense[:,i*n+j]
        residual=float(np.sum((u-basis@(basis.T@u))**2));direct.append(abs(residual-errors[i,j]))
        summary.append({'template':name,'dimension':len(rep.basis),'maximum_relative_squared_error':float(errors[i,j]),
                        'minimum_retained_squared_norm':float(1-errors[i,j]),'worst_angle_degrees':float(dense_angles[j]),
                        'direct_residual_at_worst_angle':residual,'rotation_count':n})
        for angle,e in zip(dense_angles,errors[i]):detail.append({'template':name,'angle_degrees':float(angle),
                  'relative_squared_error':float(e),'retained_squared_norm':float(1-e)})
    assert max(direct)<1e-12
    mode_rows=[{'angular_frequency':m,'radial_order':j,'bessel_zero':z,'real_dimension':1 if m==0 else 2} for z,m,j in chosen]
    candidate_rows=[]
    for i,dim in enumerate(rep.candidate_dimensions):
        proj=np.sum((basis[:,:dim].T@np.column_stack([t.image.ravel() for t in originals]))**2,axis=0)
        candidate_rows.append({'candidate_index':i,'dimension':dim,'angular_frequencies':','.join(map(str,order[:i+1])),
                'duck_projection_squared_norm':float(proj[0]),'fish_projection_squared_norm':float(proj[1]),
                'minimum_projection_squared_norm':float(proj.min())})
    write_csv(out,'construction_path.csv',coarse_rows);write_csv(out,'approximation_vs_dimension.csv',curve)
    write_csv(out,'fourier_bessel_modes.csv',mode_rows);write_csv(out,'dense_rotation_approximation.csv',detail)
    write_csv(out,'candidate_subspaces.csv',candidate_rows);write_csv(out,'template_approximation_summary.csv',summary)
    report={'ambient_dimension':len(rep.basis),'maximum_angular_frequency':max(by_m),'bessel_zero_cutoff':chosen[-1][0],
            'spatial_frequency_cutoff_cycles_per_pixel':chosen[-1][0]/(2*np.pi*(B/2)),
            'radial_counts_by_angular_frequency':{str(m):len(z) for m,z in by_m.items()},
            'coarse_first_passing_dimension':coarse_first_dimension,'dense_first_passing_dimension':len(rep.basis),
            'first_passing_scope':'First cutoff in the increasing-Bessel-zero family.',
            'candidate_order':order,'candidate_dimensions':rep.candidate_dimensions,'summary':summary,
            'orthonormality_error':gram_error,'span_energy_difference':span_error,
            'least_squares_projection_error':ls_error,'dense_direct_residual_max_discrepancy':max(direct),
            'seconds':time.monotonic()-began,
            'representation_sha256':hashlib.sha256((out/'representation.npz').read_bytes()).hexdigest()}
    (out/'construction_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--inputs',type=Path,default=ROOT/'inputs')
    ap.add_argument('--output-directory',type=Path,required=True)
    args=ap.parse_args()
    build(args.inputs.resolve(),args.output_directory.resolve())

if __name__=='__main__':main()
