from _common import paths, require_inputs
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize



def main():
    source, out = paths(__doc__)
    require_inputs(source, ['config.json', 'inputs/representation.npz'])
    out.mkdir(parents=True, exist_ok=True)
    basis_path = source / 'inputs/representation.npz'
    cfg = json.loads((source / 'config.json').read_text())
    assert cfg['B'] == 72 and cfg['delta'] == 20
    assert cfg['selected_dimension'] == 7 and cfg['ambient_dimension'] == 123
    with np.load(basis_path, allow_pickle=False) as data:
        originals = data['templates'].copy()
        basis = data['basis']
    assert originals.shape == (2, 72, 72) and basis.shape == (123, 72, 72)
    np.testing.assert_allclose(np.linalg.norm(originals.reshape(2, -1), axis=1), 1, atol=2e-15, rtol=0)
    images = np.empty((2, 3, 72, 72)); images[:, 0] = originals
    for i, template in enumerate(originals):
        for j, dimension in enumerate([7, 123], 1):
            coefficients = np.einsum('jrc,rc->j', basis[:dimension], template)
            images[i, j] = np.einsum('j,jrc->rc', coefficients, basis[:dimension])
    limits = [min(-.007, float(images.min())), max(.05, float(images.max()))]
    norm = Normalize(*limits, clip=False)
    plt.rcParams.update({'figure.facecolor': 'white', 'savefig.facecolor': 'white',
                         'image.interpolation': 'none', 'pdf.fonttype': 42})
    outputs = []
    page_mm, margin_mm = 40., 1.
    for i, template in enumerate(['duck', 'fish']):
        for j, space in enumerate(['selected', 'ambient'], 1):
            image = images[i, j]
            stem = f'{template}_projection_{space}'
            fig = plt.figure(figsize=(page_mm / 25.4, page_mm / 25.4))
            ax = fig.add_axes([margin_mm / page_mm, margin_mm / page_mm,
                               1 - 2 * margin_mm / page_mm, 1 - 2 * margin_mm / page_mm])
            ax.imshow(image, cmap='gray', norm=norm, origin='upper',
                      extent=(-.5, 71.5, 71.5, -.5), interpolation='none',
                      resample=False, aspect='equal')
            ax.set_xlim(-.5, 71.5)
            ax.set_ylim(71.5, -.5)
            ax.set_axis_off()
            np.testing.assert_array_equal(ax.images[0].get_array(), image)
            assert not ax.texts and not ax.lines and not ax.patches
            fig.savefig(out / f'{stem}.pdf', dpi=600, facecolor='white',
                        bbox_inches=None, metadata={'CreationDate': None, 'ModDate': None})
            fig.savefig(out / f'{stem}.png', dpi=600, facecolor='white', bbox_inches=None)
            plt.close(fig)
            outputs.extend(f'{stem}.{ext}' for ext in ['pdf', 'png'])
    print('\n'.join(outputs))


if __name__ == '__main__':
    main()
