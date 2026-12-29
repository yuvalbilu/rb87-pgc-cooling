"""Start rubidium-87 optical molasses at a configurable gas temperature."""

import argparse
import importlib.util
import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator
from scipy.constants import k
from molasses_mot import mot_options, save_figure

from molasses_units import RB87, add_rb87_laser_arguments, d2_parameters


ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    'rb87_many_3d', ROOT / 'rb87-simulating-many-3d.py')
RB87_MANY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RB87_MANY)
DEFAULT_TEMPERATURE_MK = 7.0


def simulate_many(*, temperature_mK=DEFAULT_TEMPERATURE_MK, samples=5001, **options):
    """Run the rubidium ensemble with a Maxwell–Boltzmann velocity distribution."""
    if samples < 3:
        raise ValueError('Use at least 3 samples to cover all three time windows.')
    return RB87_MANY.simulate_many(
        initial_temperature_K=temperature_mK * 1e-3, samples=samples, **options)


def plot_results(sols, *, output_dir=None):
    """Plot the central 95% of velocities in three equal-duration windows."""
    times = sols[0].t
    edges = np.linspace(times[0], times[-1], 4)
    split_indices = np.searchsorted(times, edges[1:-1])
    mass, wave_number, gamma = d2_parameters(RB87)
    edges_ms = edges / gamma * 1e3
    velocities = np.stack([sol.v for sol in sols]) * (gamma / wave_number)
    windows = np.split(velocities, split_indices, axis=2)

    fig, axes = plt.subplots(
        3, 3, figsize=(11, 8), sharey='row', layout='constrained')
    fig.suptitle('Rubidium-87 velocity distributions by time window\n'
                 '95% of samples closest to zero')
    fig.supylabel('Count')

    for row, (label, window) in enumerate(zip(
            ('First third', 'Middle third', 'Final third'), windows)):
        time_range = f'{edges_ms[row]:.3g}–{edges_ms[row + 1]:.3g} ms'
        axes[row, 0].set_ylabel(f'{label}\n{time_range}')
        temperatures_mK = None
        if len(sols) > 1:
            # Remove bulk motion at each time before averaging the variances.
            temperatures_mK = np.var(window, axis=0, ddof=1).mean(axis=1) * mass / k * 1e3
            print(f'{label} ({time_range}) — mean temperature {temperatures_mK.mean():.3g} mK')
        for component, axis in enumerate('xyz'):
            ax = axes[row, component]
            values = window[:, component, :].ravel()
            magnitudes = np.abs(values)
            # Round up to the nearest sample and keep ties at the cutoff.
            cutoff_index = values.size - values.size // 20 - 1
            cutoff = np.partition(magnitudes, cutoff_index)[cutoff_index]
            included = values[magnitudes <= cutoff]
            excluded = values.size - included.size
            limit = cutoff if cutoff > 0 else 0.001
            bins = np.linspace(-limit, limit, 41)
            ax.hist(included, bins=bins, color=f'C{row}', alpha=0.75)
            ax.set(xlim=(bins[0], bins[-1]), xlabel='Velocity (m/s)')
            title = rf'$v_{axis}$'
            if temperatures_mK is not None:
                title += f'   {temperatures_mK[component]:.3g} mK'
            exclusion = f'{excluded:,} of {values.size:,} excluded'
            ax.set_title(f'{title}\n{exclusion}')
            print(f'{label} v_{axis} — {exclusion}')

    if output_dir is not None:
        save_figure(fig, output_dir / 'velocity-histograms.svg')
    RB87_MANY.BASE.plot_trajectories(sols, output_dir=output_dir)
    if len(sols) > 1:
        plot_temperature_vs_time(times, velocities, mass, gamma, output_dir=output_dir)


def fit_exponential_cooling(times_ms, temperatures):
    """Return the amplitude and time constant from a log-space fit to four points."""
    first_temperatures = temperatures[:4]
    if first_temperatures.size < 4 or np.any(first_temperatures <= 0):
        return None
    log_temperatures = np.log(first_temperatures)
    slope, intercept = np.polyfit(times_ms[:4], log_temperatures, 1)
    if slope >= 0 or np.ptp(log_temperatures) == 0:
        return None
    return np.exp(intercept), -1 / slope


def plot_temperature_vs_time(times, velocities, mass, gamma, *, output_dir=None):
    """Plot mean kinetic temperature in tenths of the run."""
    edges = np.linspace(times[0], times[-1], 11)
    edges_ms = edges / gamma * 1e3
    midpoints_ms = (edges_ms[:-1] + edges_ms[1:]) / 2
    windows = np.split(velocities, np.searchsorted(times, edges[1:-1]), axis=2)
    temperature_scale = mass / k * 1e3
    point_times_ms, temperatures, errors = [], [], []
    for midpoint_ms, window in zip(midpoints_ms, windows):
        if window.shape[2] == 0:
            continue
        temperatures.append(np.var(window, axis=0, ddof=1).mean() * temperature_scale)
        relative_velocities = window - window.mean(axis=0)
        squared_speeds = np.sum(relative_velocities**2, axis=1)
        errors.append(squared_speeds.std(ddof=1) / squared_speeds.size * temperature_scale / 3)
        point_times_ms.append(midpoint_ms)
    point_times_ms = np.asarray(point_times_ms)
    temperatures = np.asarray(temperatures)
    errors = np.asarray(errors)

    fig, ax = plt.subplots(figsize=(8, 4.6), layout='constrained')
    ax.errorbar(point_times_ms, temperatures, yerr=errors, fmt='o', linestyle='none',
                color='#1e5680', ecolor='#3e6888', capsize=4.5, zorder=3)
    fit = fit_exponential_cooling(point_times_ms, temperatures)
    if fit is not None:
        amplitude, tau_ms = fit
        fit_times_ms = np.linspace(edges_ms[0], edges_ms[-1], 400)
        ax.plot(fit_times_ms, amplitude * np.exp(-fit_times_ms / tau_ms),
                color='#b35329', label='Exponential fit (first 4 points)')
        ax.legend(loc='upper right', frameon=False)

    if np.all(temperatures > errors):
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 3)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
    ax.set(xlim=(edges_ms[0], edges_ms[-1]), xlabel='Time (ms)',
           ylabel='Mean kinetic temperature (mK)')
    ax.set_title('Rubidium-87 cooling over time', loc='left', pad=12)
    ax.grid(axis='both', which='major', color='#dce2e8', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[['right', 'top']].set_visible(False)
    if output_dir is not None:
        save_figure(fig, output_dir / 'temperature-vs-time.svg')
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_rb87_laser_arguments(parser)
    parser.add_argument('--temperature-mk', type=float, default=DEFAULT_TEMPERATURE_MK,
                        help='Initial gas temperature in mK. Default: %(default)g mK.')
    parser.add_argument('--atoms', type=int, default=96)
    parser.add_argument('--tmax', type=float, default=1e4, help='Run duration in 1/Gamma.')
    parser.add_argument('--samples', type=int, default=5001, help='Time samples per atom (at least 3).')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--no-show', action='store_true')
    args = RB87_MANY.parse_ensemble_args(parser, __file__)

    print(f'Initial gas temperature set to {args.temperature_mk:g} mK')
    sols = simulate_many(
        temperature_mK=args.temperature_mk, Natoms=args.atoms, tmax=args.tmax,
        samples=args.samples, workers=args.workers, seed=args.seed,
        detuning_nm=args.detuning_nm, intensity_w_m2=args.intensity_w_m2,
        y_beam_angle_deg=args.y_beam_angle, **mot_options(args))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_results(sols, output_dir=args.output_dir)
    RB87_MANY.save_run_parameters(args)
    print(f'Saved rubidium-87 ensemble figures to {args.output_dir}')
    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()
