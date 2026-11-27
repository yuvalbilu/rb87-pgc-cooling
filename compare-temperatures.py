"""Run five single trajectories and the 96-atom ensemble reproducibly.

Uses the setup in the existing scripts without changing them. Results are
checkpointed so an interrupted comparison can resume without rerunning atoms.
"""
import os

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/pgc-matplotlib')
os.environ['MPLBACKEND'] = 'Agg'

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import time

import lmfit
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'comparison-results'
SEED = 20261116


def setup(kind):
    filename = 'na-simulating-1-particle.py' if kind == 'single' else 'na-simulating-many.py'
    source = (ROOT / filename).read_text()
    marker = 'obe.set_initial_position(' if kind == 'single' else "if hasattr(obe, 'sol'):"
    ns = {}
    exec(compile(source.split(marker)[0], filename, 'exec'), ns)
    return ns


def simulate(kind, index):
    path = OUT / f'{kind}-{index:03d}.npz'
    if path.exists():
        return kind, index, 'cached'
    ns = setup(kind)
    obe, tmax = ns['obe'], ns['tmax']
    seed = SEED + (index if kind == 'single' else 1000 + index)
    np.random.seed(seed)
    if kind == 'single':
        # Preserve the original grid while also recording the ensemble's grid
        # over the first 10,000 units for a comparison at equal times.
        times = np.unique(np.r_[np.linspace(0, tmax, 501), np.linspace(0, 1e4, 5001)])
    else:
        times = np.linspace(0, tmax, 5001)
    obe.set_initial_position(np.zeros(3))
    obe.set_initial_velocity(np.zeros(3))
    obe.set_initial_rho_equally()
    start = time.perf_counter()
    obe.evolve_motion(
        [0, tmax], t_eval=times, random_recoil=True, events=[],
        rng=np.random.default_rng(seed),
        max_scatter_probability=0.5, record_force=True,
        freeze_axis=[True, True, False],
    )
    np.savez_compressed(path, t=obe.sol.t, v=obe.sol.v, r=obe.sol.r,
                        seed=seed, tmax=tmax)
    return kind, index, round(time.perf_counter() - start, 1)


def load_samples(kind, index, window):
    with np.load(OUT / f'{kind}-{index:03d}.npz') as data:
        if window == 'long':
            target = np.linspace(0, float(data['tmax']), 501)[100:]
        else:
            target = np.linspace(0, 1e4, 5001)[1000::250]
        positions = np.searchsorted(data['t'], target)
        assert np.allclose(data['t'][positions], target)
        return data['v'][2, positions]


def analyze():
    ns = setup('single')
    scale = ns['mass'] * ns['cts'].hbar * ns['atom'].state[2].gamma / ns['cts'].k * 1e6
    bins = np.arange(-0.1, 0.1, 0.005)
    centers = bins[:-1] + np.diff(bins)/2

    def fit(values):
        counts = np.histogram(values, bins=bins)[0]
        model = lmfit.models.GaussianModel(prefix='A_')
        params = model.make_params()
        params['A_sigma'].value = 0.05
        ok = counts > 0
        result = model.fit(counts[ok], params, x=centers[ok], weights=1/np.sqrt(counts[ok]))
        return dict(n=len(values), fitted_temperature_uK=float(result.best_values['A_sigma']**2*scale),
                    variance_temperature_uK=float(np.var(values, ddof=1)*scale),
                    mean_velocity=float(np.mean(values)),
                    outside_histogram=int(np.sum((values < bins[0]) | (values > bins[-1]))),
                    fit_success=bool(result.success)), result

    long = [load_samples('single', i, 'long') for i in range(5)]
    short = [load_samples('single', i, 'short') for i in range(5)]
    many = [load_samples('many', i, 'short') for i in range(96)]
    report = dict(seed=SEED, single_tmax=ns['tmax'], many_tmax=1e4,
                  single_runs=[fit(v)[0] for v in long],
                  matched_short_runs=[fit(v)[0] for v in short],
                  pooled_single=fit(np.concatenate(long))[0],
                  pooled_single_matched=fit(np.concatenate(short))[0],
                  many=fit(np.concatenate(many))[0])
    temperatures = [r['fitted_temperature_uK'] for r in report['single_runs']]
    report['single_mean_temperature_uK'] = float(np.mean(temperatures))
    report['single_sd_temperature_uK'] = float(np.std(temperatures, ddof=1))
    # Resample whole trajectories, preserving correlations within each atom.
    rng = np.random.default_rng(SEED)
    ensemble = np.asarray(many)
    bootstrap = [fit(ensemble[rng.integers(0, 96, 96)].ravel())[0]['fitted_temperature_uK']
                 for _ in range(500)]
    report['many_trajectory_bootstrap_95pct_uK'] = np.percentile(bootstrap, [2.5, 97.5]).tolist()
    (OUT / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, samples, title in zip(axes, [long, short],
                                 ['Single: t = 20,000–100,000', 'Single: t = 2,000–10,000']):
        for i, values in enumerate(samples):
            ax.hist(values, bins=bins, density=True, histtype='step', alpha=0.55, label=f'Run {i+1}')
        pooled = np.concatenate(many)
        ax.hist(pooled, bins=bins, density=True, histtype='step', color='black', linewidth=2,
                label='96 atoms: t = 2,000–10,000')
        ax.set(title=title, xlabel=r'$v_z/(\Gamma/k)$', xlim=(-0.1, 0.1))
    axes[0].set_ylabel('Probability density')
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'velocity-comparison.svg')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(1, 6), temperatures, 'o-', label='Single, long window')
    # Seventeen samples per short run give unstable Gaussian fits, including
    # a failed fit. Keep those diagnostics in JSON rather than plotting them
    # as meaningful temperature estimates.
    ax.axhline(report['pooled_single']['fitted_temperature_uK'], color='C0',
               linestyle='--', label='Five long runs pooled')
    ax.axhline(report['many']['fitted_temperature_uK'], color='black', label='96 atoms')
    lower, upper = report['many_trajectory_bootstrap_95pct_uK']
    ax.axhspan(lower, upper, color='black', alpha=0.12, label='96 atoms: bootstrap 95% interval')
    ax.set(xlabel='Single-particle run', ylabel='Gaussian fitted temperature (µK)', xticks=range(1, 6))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'temperature-comparison.svg')
    plt.close(fig)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    tasks = [('single', i) for i in range(5)] + [('many', i) for i in range(96)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(simulate, *task) for task in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            print(f'{done}/101: {future.result()}', flush=True)
    analyze()
