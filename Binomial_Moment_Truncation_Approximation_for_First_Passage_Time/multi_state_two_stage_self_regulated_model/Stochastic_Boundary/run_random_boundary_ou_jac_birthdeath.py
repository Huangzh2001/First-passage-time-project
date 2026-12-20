"""三种随机边界的首达时间比较；与最新版核心模块放在同一目录。"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model_definitions import network
from random_boundary import JacobiBoundary, OUBoundary, BirthDeathBoundary
from random_solvers import (sample_hits, solve_moments,
                            sample_hits_discrete, solve_moments_discrete)

PATHS, SEED, QUADRATURE = 64_000, 6188, 96
DT_VALUES = (.01, .02)
TIMES = np.linspace(0., 6., 301)
GAMMAS = (4., 8., 16.)

TOL_H = 1e-3
TOL_FPT = 1e-3

INITIAL_ORDERS = (4, 4, 8)
ORDER_STEPS = (1, 1, 2)
MAX_ORDERS = (24, 24, 32)
OUTPUT = Path(__file__).resolve().parent / 'results_random_boundary_ou_jac_birthdeath'
COLORS = {4.: '#9467bd', 8.: '#1f77b4', 16.: '#ff7f0e'}


def hit_rule(m, n, x):
    return m + n - x


def criterion(t, m, n, x):
    return hit_rule(m, n, x)


def solve_adaptive(model, boundary, gamma):
    discrete = isinstance(boundary, BirthDeathBoundary)
    solver = solve_moments_discrete if discrete else solve_moments
    extra = () if discrete else (QUADRATURE,)

    orders = np.array(INITIAL_ORDERS)
    steps = np.array(ORDER_STEPS)
    limits = np.array(MAX_ORDERS)
    previous = None
    stable = 0

    while np.all(orders <= limits):
        L, K, N = map(int, orders)

        print(f'Start: gamma={gamma:g}, L={L}, K={K}, N={N}',
              flush=True)

        h, fpt, valid = solver(
            model, boundary, TIMES, gamma, L, K, N,
            *extra, criterion=criterion
        )

        if valid and previous is not None:
            error_H = np.max(np.abs(h - previous[0]))
            error_f = np.max(np.abs(fpt - previous[1]))

            print(f'error_H={error_H:.3e}, '
                  f'error_FPT={error_f:.3e}', flush=True)

            if error_H < TOL_H and error_f < TOL_FPT:
                stable += 1
            else:
                stable = 0

            if stable >= 2:
                return L, K, N, h, fpt, True

        else:
            stable = 0

        previous = (h, fpt) if valid else None
        orders += steps

    return L, K, N, h, fpt, False

def boundaries():
    return (
        ('Jacobi', JacobiBoundary(2.5, 10.5, .33, 1.1, .19, hit_rule)),
        ('OU', OUBoundary(8.66, .62, 1.45, hit_rule)),
        ('Birth–death', BirthDeathBoundary(lambda x: .8, lambda x: .4*x,
                                           x0=6, criterion=hit_rule)),
    )


def run_boundary(name, boundary, left, right):
    model = network(0)
    discrete = isinstance(boundary, BirthDeathBoundary)

    print(f'{name}: Starting SSA...', flush=True)
    if discrete:
        hits = sample_hits_discrete(model, boundary, TIMES[-1], PATHS, SEED)
    else:
        hits, coarse = [sample_hits(model, boundary, TIMES[-1], PATHS, dt, SEED)
                        for dt in DT_VALUES]
        gap = np.max(np.abs(survival(hits) - survival(coarse)))
        print(f'{name}: SSA step gap={gap:.4g}', flush=True)
    print(f'{name}: SSA finished.', flush=True)
    h = survival(hits)
    left.step(TIMES, h, where='post', color='#808080', lw=1.2)
    edges = np.linspace(TIMES[0], TIMES[-1], 401)
    counts = np.histogram(hits, bins=edges)[0]
    right.bar(edges[:-1], counts/(PATHS*np.diff(edges)), width=np.diff(edges),
              align='edge', color='#bdbdbd', edgecolor='none')
    data = {'times': TIMES, 'hits': hits, 'ssa_H': h}
    if not discrete:
        data['hits_coarse'] = coarse
    # for case in DISCRETE_CASES if discrete else CASES:
    #     gamma, L, K, N = case
    #     solver = solve_moments_discrete if discrete else solve_moments
    #     extra = () if discrete else (QUADRATURE,)
    #     h, fpt, valid = solver(model, boundary, TIMES, *case, *extra,
    #                            criterion=criterion)
    #     label = f'{gamma:g}_{L}_{K}_{N}'
    #     data.update({f'H_{label}': h, f'FPT_{label}': fpt, f'valid_{label}': valid})
    #     print(f'{name}: {case}, valid={valid}', flush=True)
    #     if valid:
    #         style = { (4.,8,8,4): ':', (4.,8,8,8): '--' }.get(case, '-')
    #         for ax, y in ((left, h), (right, fpt)):
    #             ax.plot(TIMES, y, color=COLORS[gamma], ls=style, lw=1.3,
    #                     label=rf'$\gamma={gamma:g}$, $({L},{K},{N})$')

    for gamma in GAMMAS:
        L, K, N, h, fpt, converged = solve_adaptive(
            model, boundary, gamma
        )

        label = f'{gamma:g}_{L}_{K}_{N}'
        data.update({
            f'H_{label}': h,
            f'FPT_{label}': fpt,
            f'converged_{label}': converged
        })

        print(f'{name}: gamma={gamma:g}, '
            f'orders=({L},{K},{N}), '
            f'converged={converged}', flush=True)

        if converged:
            for ax, y in ((left, h), (right, fpt)):
                ax.plot(TIMES, y, color=COLORS[gamma], lw=1.3,
                        label=rf'$\gamma={gamma:g}$, $({L},{K},{N})$')

        np.savez(OUTPUT / f'{name}_data.npz', **data)
    np.savez(OUTPUT / f'{name}_data.npz', **data)
    left.set_ylabel(name)
    right.legend(loc='upper right', fontsize=7, frameon=False)


def survival(hits):
    return 1 - np.searchsorted(np.sort(hits), TIMES, side='right')/PATHS


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif':
                         ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(3, 2, figsize=(9.5, 8.3), sharex=True,
                             sharey='col', layout='constrained')
    for (name, boundary), (left, right) in zip(boundaries(), axes):
        run_boundary(name, boundary, left, right)
        left.set(ylim=(0, 1.02), xlim=(TIMES[0], TIMES[-1]))
        right.set_ylim(bottom=0)
    axes[0, 0].set_title('Survival probability $H(t)$')
    axes[0, 1].set_title('FPT density')
    for ax in axes[-1]:
        ax.set_xlabel('Time')
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor='#bdbdbd', label='SSA (continuous: dt=0.01; discrete: Gillespie)')],
               loc='outside lower center', frameon=False, fontsize=9)
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(OUTPUT / f'random_boundary_grid.{ext}', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
