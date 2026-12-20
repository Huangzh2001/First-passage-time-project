from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT if (ROOT / 'Jacobi_data.npz').exists() else ROOT / 'results_random_boundary_ou_jac_birthdeath'
COLORS = {4.: '#9467bd', 8.: '#1f77b4', 16.: '#ff7f0e'}
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
fig, axes = plt.subplots(3, 2, figsize=(9.5, 8.3), sharex=True, sharey='col', layout='constrained')
for name, (left, right) in zip(('Jacobi', 'OU', 'Birth–death'), axes):
    with np.load(OUTPUT / f'{name}_data.npz') as data:
        t, h, hits = data['times'], data['ssa_H'], data['hits']
        left.bar(t[:-1], h[:-1], width=np.diff(t), align='edge', color='#bdbdbd', edgecolor='none')
        edges = np.linspace(t[0], t[-1], 401)
        counts = np.histogram(hits, bins=edges)[0]
        right.bar(edges[:-1], counts/(len(hits)*np.diff(edges)), width=np.diff(edges), align='edge', color='#bdbdbd', edgecolor='none')
        for key in sorted((k for k in data.files if k.startswith('converged_')), key=lambda k: float(k.split('_')[1])):
            if not bool(data[key]):
                continue
            label = key.removeprefix('converged_')
            gamma, L, K, N = label.split('_')
            for ax, y in ((left, data[f'H_{label}']), (right, data[f'FPT_{label}'])):
                ax.plot(t, y, color=COLORS[float(gamma)], lw=1.3, label=rf'$\gamma={gamma}$, $({L},{K},{N})$')
        left.set(ylabel=name, ylim=(0, 1.02), xlim=(t[0], t[-1]))
        right.set_ylim(0, 0.4)
        right.legend(loc='upper right', fontsize=7, frameon=False)
axes[0, 0].set_title('Survival probability $H(t)$')
axes[0, 1].set_title('FPT density')
for ax in axes[-1]:
    ax.set_xlabel('Time')
fig.legend(handles=[Patch(facecolor='#bdbdbd', label='SSA (continuous: dt=0.01; discrete: Gillespie)')], loc='outside lower center', frameon=False, fontsize=9)
for ext in ('pdf', 'svg', 'png'):
    fig.savefig(OUTPUT / f'random_boundary_grid_redrawn.{ext}', dpi=300)
plt.close(fig)
