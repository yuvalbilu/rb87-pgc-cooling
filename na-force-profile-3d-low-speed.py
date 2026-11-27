"""Low-speed sodium molasses forces for two periodic paths in the 3D field."""

import argparse
import importlib.util
import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import matplotlib.pyplot as plt
import numpy as np


SOURCE = Path(__file__).with_name('na-force-profile-3d.py')
SPEC = importlib.util.spec_from_file_location('force_profile_3d', SOURCE)
BASE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BASE)

DIRECTION_LABELS = ('[100] on-axis', '[430] off-axis')
PATHS = np.array([[1., 0., 0.], [4., 3., 0.]])
DEFAULT_SPEEDS = (0., 0.0001, 0.0003, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)


def calculate_profiles(speeds=DEFAULT_SPEEDS, *, position=(0., 0., 0.),
                       det=-2.73, s=1.25, rtol=1e-8, atol=1e-10,
                       force_atol=1e-8, force_rtol=1e-6, density_atol=1e-8,
                       max_cycles=32, progress=True):
    """Return Cartesian and longitudinal forces for [100] and [430].

    Speeds are in Gamma/k and forces in hbar*k*Gamma. At exactly zero the
    stationary force is evaluated at position and projected onto each direction.
    At positive speeds the average covers the entire closed trajectory.
    """
    speeds = np.asarray(speeds, dtype=float)
    position = np.asarray(position, dtype=float)
    if (speeds.ndim != 1 or not speeds.size or not np.all(np.isfinite(speeds))
            or np.any(speeds < 0.) or np.any(np.diff(speeds) <= 0.)):
        raise ValueError('Speeds must be finite, nonnegative and strictly increasing.')
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        raise ValueError('Position must be a finite three-component vector.')
    tolerances = (rtol, atol, force_atol, force_rtol, density_atol)
    if (not all(np.isfinite(x) and x > 0. for x in tolerances)
            or not isinstance(max_cycles, (int, np.integer)) or max_cycles < 2):
        raise ValueError('Use positive finite tolerances and at least two cycles.')

    model = BASE.PeriodicForce(det, s, position)
    directions = PATHS / np.linalg.norm(PATHS, axis=1, keepdims=True)
    shape = (len(directions), speeds.size)
    forces = np.empty((*shape, 3))
    periods = np.full(shape, np.nan)
    cycles = np.zeros(shape, dtype=int)
    statuses = np.empty(shape, dtype='U24')
    density_change = np.full(shape, np.nan)
    force_change = np.full((*shape, 3), np.nan)
    quadrature_change = np.full((*shape, 3), np.nan)
    static_force = model.force(position, 0., model.stationary)
    for di, path in enumerate(PATHS):
        for vi, speed in enumerate(speeds):
            if speed == 0.:
                forces[di, vi], statuses[di, vi] = static_force, 'stationary'
            else:
                (forces[di, vi], statuses[di, vi], periods[di, vi], cycles[di, vi],
                 density_change[di, vi], force_change[di, vi],
                 quadrature_change[di, vi]) = model.moving_force(
                    path, speed, rtol=rtol, atol=atol, force_atol=force_atol,
                    force_rtol=force_rtol, density_atol=density_atol,
                    max_cycles=max_cycles)
            if progress:
                parallel = forces[di, vi] @ directions[di]
                print(f'{DIRECTION_LABELS[di]:16s}  v={speed:8g}  '
                      f'F_parallel={parallel:+.8g}  {statuses[di, vi]}', flush=True)

    return dict(speeds=speeds, directions=directions, labels=DIRECTION_LABELS,
                force_vectors=forces,
                force_parallel=np.einsum('dvi,di->dv', forces, directions),
                status=statuses, converged=np.isin(statuses, ('converged', 'stationary')),
                field_period=periods, cycles=cycles, density_change=density_change,
                force_change=force_change, quadrature_change=quadrature_change,
                position=position, static_force=static_force,
                stationary_residual=model.stationary_residual,
                det=det, s=s, rtol=rtol, atol=atol, force_atol=force_atol,
                force_rtol=force_rtol, density_atol=density_atol, max_cycles=max_cycles)


def plot_results(data):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    speeds = data['speeds']
    moving = speeds > 0.
    for ax, label, force, ok in zip(axes, data['labels'], data['force_parallel'],
                                    data['converged']):
        ax.axhline(0, color='0.7', linewidth=0.8)
        if np.any(moving):
            ax.plot(speeds[moving], np.where(ok[moving], force[moving], np.nan), 'o-')
            ax.set_xscale('log')
            if np.any(~ok):
                ax.plot(speeds[~ok], force[~ok], 'rx', label='Convergence check failed')
                ax.legend()
            if not moving[0]:
                label += f'\nStatic at initial position: {force[0]:+.5g}'
        else:
            ax.plot(speeds, force, 'ko', mfc='none')
            ax.set_xticks([0.])
        ax.set_title(label)
        ax.set_xlabel(r'Speed ($\Gamma/k$)')
        ax.set_ylabel(r'$F_\parallel$ ($\hbar k\Gamma$)')
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speeds', type=float, nargs='+', default=DEFAULT_SPEEDS)
    parser.add_argument('--rtol', type=float, default=1e-8)
    parser.add_argument('--atol', type=float, default=1e-10)
    parser.add_argument('--max-cycles', type=int, default=32)
    parser.add_argument('--output-dir', type=Path,
                        default=SOURCE.parent / 'force-profile-3d-low-speed-results')
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    data = calculate_profiles(args.speeds, rtol=args.rtol, atol=args.atol,
                              max_cycles=args.max_cycles)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / 'low-speed.npz', **data)
    fig = plot_results(data)
    fig.savefig(args.output_dir / 'low-speed.svg')
    print(f'Saved force data and SVG figure to {args.output_dir}')
    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()
