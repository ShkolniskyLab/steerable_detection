from pathlib import Path
from _common import paths, require_inputs, DATA_ROOT
import hashlib,json,sys
import numpy as np

sys.path.insert(0,str(DATA_ROOT/'source'))
import figure_style as style
style.apply()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

NAME='scene_variable_detections_all_snr'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ahash(array):return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
def tag(scenario,dimension,snr):return f'{scenario}_d{dimension}_s{snr:g}'.replace('.','p')

def main():
    source,out=paths(__doc__)
    inputs=['config.json','evaluation/example_rep0000_compact.npz',
            'evaluation/checkpoints/rep0000/metadata.json']
    require_inputs(source,inputs)
    cfg=json.loads((source/'config.json').read_text())
    assert cfg['B']==72 and cfg['delta']==20
    assert cfg['selected_dimension']==7 and cfg['ambient_dimension']==123
    path=source/'evaluation/example_rep0000_compact.npz'
    meta=json.loads((source/'evaluation/checkpoints/rep0000/metadata.json').read_text())
    assert sha(path)==meta['example_sha256']
    with np.load(path,allow_pickle=False) as archive:
        a={key:archive[key] for key in archive.files}
    scenario='variable';snrs=cfg['snr_values']
    assert int(a['replicate'])==0 and a['scenario_names'].tolist()==['variable']
    assert a['snr_values'].tolist()==snrs==[.01,.015,.02,.05,.075,.1,.2]
    clean=a['clean_variable'];noise=a['unit_noise']
    assert clean.shape==noise.shape==(1096,1096)
    assert ahash(clean)==meta['clean_array_sha256']['variable']
    assert ahash(noise)==meta['noise_array_sha256']
    observed=np.stack([clean+sigma*noise for sigma in a['sigmas']])
    for j,snr in enumerate(snrs):
        assert ahash(observed[j])==meta['observation_array_sha256'][f'variable_{snr:g}']
    clean_limits=[0.,float(np.ceil(clean.max()*1000)/1000)];noisy_limits=[-.8,.8]
    palette={True:'#20b65c',False:'#f0444d'}
    width=style.WIDTH_MM;left=8.5;right=1.5;gap=1.;top=9.;bottom=8.;ncols=len(snrs)
    panel=(width-left-right-(ncols-1)*gap)/ncols;height=top+3*panel+2*gap+bottom
    fig=plt.figure(figsize=(width/25.4,height/25.4))
    for row in range(3):
        for col,snr in enumerate(snrs):
            j=cfg['snr_values'].index(snr);x=(left+col*(panel+gap))/width;y=(height-top-(row+1)*panel-row*gap)/height
            ax=fig.add_axes([x,y,panel/width,panel/height]);image=observed[j] if row==0 else clean
            limits=noisy_limits if row==0 else clean_limits;extent=[-.5,1095.5,1095.5,-.5]
            if row==0:assert ahash(image)==meta['observation_array_sha256'][f'{scenario}_{snr:g}']
            ax.imshow(image,cmap='gray',vmin=limits[0],vmax=limits[1],origin='upper',extent=extent,interpolation='none',aspect='equal')
            ax.set_xlim(extent[:2]);ax.set_ylim(extent[2:]);ax.set_axis_off()
            if row:
                dimension=cfg['selected_dimension'] if row==1 else cfg['ambient_dimension'];stem=tag(scenario,dimension,snr)+'_BH'
                locations=a[stem+'_reported_locations'];correct=a[stem+'_correct'];assert len(locations)==len(correct)
                np.testing.assert_array_equal(correct,a[stem+'_nearest_distance']<cfg['delta']/2)
                for (r,c),ok in zip(locations,correct):
                    ax.add_patch(Circle((c+35.5,r+35.5),36,fill=False,ec=palette[bool(ok)],lw=.45))
                expected=next(r for r in meta['rows'] if r['scenario']==scenario and r['SNR']==snr and r['dimension']==dimension and r['rule']=='BH')
                assert len(ax.patches)==expected['R']==len(locations)
                assert all(circle.radius==36 for circle in ax.patches)
                np.testing.assert_array_equal(np.asarray([circle.center for circle in ax.patches]).reshape(-1,2),locations[:,::-1]+35.5)
            if row==0:fig.text(x+panel/width/2,(height-6.2)/height,f'{snr:g}',ha='center',va='center',fontsize=9)
        fig.text(3.6/width,(height-top-row*(panel+gap)-panel/2)/height,[r'$y$',r'$S^\star$',r'$S$'][row],ha='center',va='center',fontsize=10)
    fig.text((left+ncols*panel/2+(ncols-1)*gap/2)/width,(height-1.7)/height,'SNR',ha='center',va='center',fontsize=9)
    handles=[Line2D([],[],marker='o',ls='',mfc='none',mec=color,mew=.6,ms=4.5,label=label)
             for color,label in [(palette[True],'True report'),(palette[False],'False report')]]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.001),ncol=2,frameon=False,handletextpad=.35,columnspacing=1.7,fontsize=8)
    for ext in ['pdf','png']:
        fig.savefig(out/f'{NAME}.{ext}',dpi=900,facecolor='white')
    plt.close(fig)
    print('\n'.join(f'{NAME}.{ext}' for ext in ['pdf','png']))

if __name__=='__main__':main()
