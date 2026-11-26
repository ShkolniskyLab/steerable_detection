from pathlib import Path
from _common import paths, require_inputs, DATA_ROOT, DEFAULT_OUTPUT
import hashlib,json
HERE=DEFAULT_OUTPUT
ROOT=DATA_ROOT
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ahash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def save(fig,stem):
    for ext in ['pdf','png']:
        fig.savefig(HERE/f'{stem}.{ext}',dpi=600,facecolor='white',transparent=False,bbox_inches=None,
                    metadata={'CreationDate':None,'ModDate':None} if ext=='pdf' else None)
    plt.close(fig)
    print('\n'.join(f'{stem}.{ext}' for ext in ['pdf','png']))
def axes_for(size_mm,margin_mm):
    fig=plt.figure(figsize=(size_mm/25.4,size_mm/25.4))
    ax=fig.add_axes([margin_mm/size_mm,margin_mm/size_mm,(size_mm-2*margin_mm)/size_mm,(size_mm-2*margin_mm)/size_mm])
    return fig,ax

def main():
    global ROOT, HERE
    ROOT, HERE = paths(__doc__)
    require_inputs(ROOT, ['config.json', 'seed_map.json', 'inputs/representation.npz', 'inputs/original_templates.npz', 'inputs/construction_parameters.json', 'evaluation/example_rep0000_compact.npz', 'evaluation/checkpoints/rep0000/metadata.json', 'evaluation/checkpoints/rep0000/DONE.json'])
    cfg=json.loads((ROOT/'config.json').read_text())
    assert cfg['B']==72 and cfg['delta']==20 and cfg['replicates']==500
    assert cfg['amplitude_distribution']=='direct_uniform' and cfg['amplitude_uniform_bounds']==[.8,1.2]
    input_names=['config.json','seed_map.json','inputs/representation.npz','inputs/original_templates.npz',
        'inputs/construction_parameters.json','evaluation/example_rep0000_compact.npz',
        'evaluation/checkpoints/rep0000/metadata.json','evaluation/checkpoints/rep0000/DONE.json']
    input_hashes={name:sha(ROOT/name) for name in input_names}
    construction=json.loads((ROOT/'inputs/construction_parameters.json').read_text())
    assert construction['B']==72 and construction['minimum_retained_squared_norm']==.9
    with np.load(ROOT/'inputs/representation.npz',allow_pickle=False) as a:
        templates=a['templates'].copy();origins=a['origins'].copy();assert a['basis'].shape==(123,72,72)
    with np.load(ROOT/'inputs/original_templates.npz',allow_pickle=False) as a:np.testing.assert_array_equal(origins,a['origins'])
    assert templates.shape==(2,72,72) and templates.dtype==np.float64
    norms=np.linalg.norm(templates.reshape(2,-1),axis=1);np.testing.assert_allclose(norms,1,rtol=0,atol=2e-15)
    offset=np.array([35.5,35.5]);mapped=origins-origins+offset
    np.testing.assert_array_equal(origins+(mapped-offset),origins)
    assert templates.min()>=0 and templates.max()<=.05
    plt.rcParams.update({'figure.facecolor':'white','savefig.facecolor':'white','image.interpolation':'none',
                         'pdf.fonttype':42,'ps.fonttype':42})
    for i,name in enumerate(['duck','fish']):
        fig,ax=axes_for(40.,1.)
        ax.imshow(templates[i],cmap='gray',norm=Normalize(0.,.05,clip=False),origin='upper',
            extent=(-.5,71.5,71.5,-.5),interpolation='none',resample=False,aspect='equal',rasterized=False)
        row,col=mapped[i]
        ax.plot(col,row,marker='+',color='white',linestyle='none',markersize=6.5,markeredgewidth=2.6,zorder=3,rasterized=False)
        ax.plot(col,row,marker='+',color='#0066CC',linestyle='none',markersize=6.5,markeredgewidth=1.2,zorder=4,rasterized=False)
        ax.set_xlim(-.5,71.5);ax.set_ylim(71.5,-.5);ax.set_axis_off();fig.canvas.draw()
        np.testing.assert_array_equal(ax.images[0].get_array(),templates[i])
        assert len(ax.lines)==2 and not ax.patches and not ax.texts and not fig.texts
        save(fig,f'{name}_template_center')
    source=ROOT/'evaluation/example_rep0000_compact.npz';folder=ROOT/'evaluation/checkpoints/rep0000'
    meta=json.loads((folder/'metadata.json').read_text());done=json.loads((folder/'DONE.json').read_text())
    seeds=json.loads((ROOT/'seed_map.json').read_text())
    assert meta['replicate']==0 and meta['seeds']==seeds['replicates'][0]
    assert sha(source)==meta['example_sha256']==done['example_sha256']
    assert sha(folder/'metadata.json')==done['metadata_sha256']
    with np.load(source,allow_pickle=False) as a:
        clean=a['clean_variable'].copy();anchors=a['anchors'].copy();labels=a['labels'].copy()
        amplitudes=a['amplitudes_variable'].copy()
        unit_noise=a['unit_noise'].copy()
        sigma01=float(a['sigmas'][list(a['snr_values']).index(.1)])
    assert clean.shape==(1096,1096) and clean.dtype==np.float64
    assert ahash(clean)==meta['clean_array_sha256']['variable']
    assert np.isfinite(clean).all() and clean.min()==0 and np.bincount(labels).tolist()==[40,40]
    assert np.all((amplitudes>=.8)&(amplitudes<1.2))
    separation=np.max(abs(anchors[:,None]-anchors[None]),axis=2).astype(float);np.fill_diagonal(separation,np.inf)
    assert separation.min()>102 and np.all((anchors>=36)&(anchors<=988))
    limits=[0.,float(np.ceil(clean.max()*1000)/1000)]
    fig,ax=axes_for(90.,1.);extent=[-.5,1095.5,1095.5,-.5]
    ax.imshow(clean,cmap='gray',norm=Normalize(*limits,clip=False),origin='upper',extent=extent,
        aspect='equal',interpolation='none',resample=False,rasterized=False)
    ax.set_xlim(-.5,1095.5);ax.set_ylim(1095.5,-.5);ax.set_axis_off();fig.canvas.draw()
    np.testing.assert_array_equal(ax.images[0].get_array(),clean)
    assert not ax.lines and not ax.collections and not ax.patches and not ax.texts and not fig.texts
    save(fig,'duck_fish_clean_scene_delta20')
    assert ahash(unit_noise)==meta['noise_array_sha256']
    observed01=clean+sigma01*unit_noise
    assert ahash(observed01)==meta['observation_array_sha256']['variable_0.1']
    bound01=float(np.ceil(np.max(abs(observed01))*100)/100);limits01=[-bound01,bound01]
    assert not np.any((observed01<limits01[0])|(observed01>limits01[1]))
    fig,ax=axes_for(90.,1.)
    ax.imshow(observed01,cmap='gray',norm=Normalize(*limits01,clip=False),origin='upper',extent=extent,
        aspect='equal',interpolation='none',resample=False,rasterized=False)
    ax.set_xlim(-.5,1095.5);ax.set_ylim(1095.5,-.5);ax.set_axis_off();fig.canvas.draw()
    np.testing.assert_array_equal(ax.images[0].get_array(),observed01)
    assert not ax.lines and not ax.collections and not ax.patches and not ax.texts and not fig.texts
    save(fig,'duck_fish_noisy_scene_snr_0p1')
    assert all(sha(ROOT/name)==digest for name,digest in input_hashes.items())
if __name__=='__main__':main()
