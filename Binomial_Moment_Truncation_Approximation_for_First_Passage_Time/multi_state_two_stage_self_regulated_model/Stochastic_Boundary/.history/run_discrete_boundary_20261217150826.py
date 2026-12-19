"""与现有 binomial_moments.py、ssa.py、model_definitions.py 放在同一目录运行。"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from model_definitions import network
from random_boundary import RandomBoundary
from random_solvers import sample_hits, solve_moments
from random_boundary import PoissonBoundary, BirthDeathBoundary
from random_solvers import sample_hits_discrete, solve_moments_discrete

import os

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
# def hit_rule(m, n, x):
#     # 在这里改首达判据。比如 return m + n - (1 + x**2)。
#     return n - x

def hit_rule(m, n, x):
    return n - x

BOUNDARIES = (
    PoissonBoundary(
        rate=0.9, x0=6, criterion=hit_rule
    ),
    BirthDeathBoundary(
        birth=lambda x: 0.8,
        death=lambda x: 0.4 * x,
        x0=6, criterion=hit_rule
    ),
)
MODEL = 0
PATHS = 64_000

CASES = (
    (4., 24, 32, 28),
    (8., 24, 32, 28),
    (16., 24, 32, 28),
)

TIMES = np.linspace(0., 8., 101)

DT_VALUES = (.02, .01)
# 每行为 (gamma, L, K, N)，分别比较边界基数、分子矩阶数和软参数。
QUADRATURE = 96
RESULTS = Path(__file__).resolve().parent / 'results_discrete_boundary'

def run_boundary(boundary):
    folder = RESULTS / boundary.kind
    folder.mkdir(parents=True, exist_ok=True)
    model = network(MODEL)
    fig, (ax_h, ax_fpt) = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    for dt in DT_VALUES:
        hits = sample_hits_discrete(
            model, boundary, TIMES[-1], PATHS, 6188
        )
        h = 1 - np.searchsorted(hits, TIMES, side='right') / PATHS
        label = f'SSA, dt={dt:g}'
        ax_h.step(TIMES, h, where='post', label=label)
        edges = TIMES
        ax_fpt.stairs(-np.diff(h) / np.diff(edges), edges, label=label)
        np.savetxt(folder / f'hits_dt_{dt:g}.csv', hits, delimiter=',', header='hit', comments='')
        np.savetxt(folder / f'ssa_dt_{dt:g}.csv', np.column_stack((TIMES, h)),
                   delimiter=',', header='time,H', comments='')
    for gamma, L, K, N in CASES:
        print(f'Start: gamma={gamma}, L={L}, K={K}, N={N}', flush=True)
        h, fpt, valid = solve_moments_discrete(
            model, boundary, TIMES, gamma, L, K, N
        )
        label = f'gamma={gamma:g}, L={L}, K={K}, N={N}'
        print(f'{label}: valid={valid}', flush=True)
        np.savetxt(folder / f'gamma_{gamma:g}_L{L}_K{K}_N{N}.csv',
                   np.column_stack((TIMES, h, fpt)), delimiter=',', header='time,H,FPT', comments='')
        if valid:
            ax_h.plot(TIMES, h, label=label)
            ax_fpt.plot(TIMES, fpt, label=label)
    for axis, title in ((ax_h, 'Survival H(t)'), (ax_fpt, 'FPT density')):
        axis.set(title=title, xlabel='Time')
        axis.legend(fontsize=7)
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(folder / f'comparison.{extension}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    for boundary in BOUNDARIES:
        print(boundary.kind, flush=True)
        run_boundary(boundary)
