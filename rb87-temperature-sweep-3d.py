"""Estimate Rb-87 equilibrium temperatures and cooling times in 3D optical molasses."""

import argparse
import csv
import importlib.util
import os
from itertools import product, zip_longest
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter
import numpy as np
from scipy.constants import k
from scipy.optimize import curve_fit
from molasses_mot import mot_options, save_figure

from molasses_units import (
    RB87, RB87_DEFAULT_DETUNING_NM, d2_parameters, rb87_laser_settings,
)


ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    'rb87_many_3d', ROOT / 'rb87-simulating-many-3d.py')
RB87_MANY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RB87_MANY)
DEFAULT_INTENSITIES_W_M2 = (20, 40, 60, 80, 100)
COLD_TMAX = 1e4
FIT_SUMMARY_FIELDS = ('cooling_time_ms', 'fit_r_squared', 'fit_status', 'hot_fit_asymptote_mk')
DETUNING_FIELD = 'detuning_nm'
INTENSITY_FIELD = 'intensity_w_m2_per_beam'
SUMMARY_FIELDS = (
    DETUNING_FIELD, INTENSITY_FIELD, 'duration_ms', 'equilibrium_window_start_ms',
    'equilibrium_temperature_mk', *FIT_SUMMARY_FIELDS[:3], 'cold_duration_ms',
    FIT_SUMMARY_FIELDS[-1],
)


def temperature_trace(sols):
    """Convert the ensemble velocity variance to a temperature in mK."""
    mass, wave_number, gamma = d2_parameters(RB87)
    times_ms = sols[0].t / gamma * 1e3
    velocities = np.stack([sol.v for sol in sols]) * (gamma / wave_number)
    # Variance across atoms removes the center-of-mass motion at each time.
    temperature_mk = np.var(velocities, axis=0, ddof=1).mean(axis=0) * mass / k * 1e3
    return times_ms, temperature_mk


def fit_cooling(times_ms, hot_mk):
    """Fit the zero-asymptote decay before the first sample below half the start."""
    def model(t, amplitude_mk, tau_ms):
        return amplitude_mk * np.exp(-t / tau_ms)

    below_half = np.flatnonzero(hot_mk < hot_mk[0] / 2)
    fit_stop = below_half[0] if below_half.size else hot_mk.size
    if fit_stop < 3:
        return None, None, None, 'fewer than 3 samples before half temperature'

    fit_times_ms = times_ms[:fit_stop]
    fit_hot_mk = hot_mk[:fit_stop]
    total_variation = np.sum((fit_hot_mk - fit_hot_mk.mean())**2)
    if total_variation == 0:
        return None, None, None, 'no resolved cooling'

    amplitude_guess = max(fit_hot_mk[0], np.ptp(fit_hot_mk) / 2)
    try:
        parameters, _ = curve_fit(
            model, fit_times_ms, fit_hot_mk, p0=(amplitude_guess, fit_times_ms[-1] / 4),
            bounds=(0, np.inf),
            gtol=1e-12,
        )
    except RuntimeError:
        return None, None, None, 'fit did not converge'

    fitted_mk = model(fit_times_ms, *parameters)
    r_squared = 1 - np.sum((fit_hot_mk - fitted_mk)**2) / total_variation
    _, tau_ms = parameters
    if r_squared <= 0:
        return None, None, None, 'no resolved cooling'
    if tau_ms > times_ms[-1]:
        status = 'time constant exceeds run duration'
    elif tau_ms < times_ms[1] - times_ms[0]:
        status = 'time constant below sample spacing'
    else:
        status = 'fit converged'
    return tau_ms, fitted_mk, r_squared, status


def write_csv(path, fields, rows):
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def make_temperature_figure(count):
    columns = min(3, count)
    rows = (count + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(5 * columns, 3.2 * rows), squeeze=False,
        sharex=True, layout='constrained',
    )
    fig.supxlabel('Time (ms)')
    fig.supylabel('Kinetic temperature (mK)')
    for ax in list(axes.flat)[count:]:
        ax.set_visible(False)
    return fig, axes.flat


def plot_hot_trace(ax, setting, times_ms, hot_mk, fitted_mk, tau_ms):
    detuning_nm, intensity_w_m2 = setting
    ax.set_title(f'{intensity_w_m2:g} W/m² per beam, Δλ = {detuning_nm:+.6g} nm')
    ax.set_axisbelow(True)
    ax.grid(color='0.88', linewidth=0.7)
    ax.plot(times_ms, hot_mk, label='7 mK start')
    if fitted_mk is not None:
        ax.plot(times_ms[:len(fitted_mk)], fitted_mk, '--',
                label=rf'Fit $\tau$ = {tau_ms:.3g} ms')
    ax.legend(fontsize='small')


def save_sweep_summary_plot(rows, output_dir, x_field, title_detail, filename):
    rows = sorted(rows, key=lambda row: float(row[x_field]))
    x_values = np.array([float(row[x_field]) for row in rows])
    if x_field == DETUNING_FIELD:
        x_values *= 1e3
        x_label = 'Wavelength detuning Δλ (pm)'
    else:
        x_label = 'Intensity per beam (W/m²)'
    temperatures_uk = np.array([float(row['equilibrium_temperature_mk']) * 1e3 for row in rows])
    has_cooling_time = 'cooling_time_ms' in rows[0]
    cooling_times_ms = np.array([float(row.get('cooling_time_ms') or 'nan') for row in rows])

    temperature_color = '#17688c'
    time_color = '#a84d16'
    fig, temperature_axis = plt.subplots(figsize=(7.6, 4.8), layout='constrained')
    temperature_line, = temperature_axis.plot(
        x_values, temperatures_uk, 'o' if x_field == INTENSITY_FIELD else 'o-',
        color=temperature_color, linewidth=1.8,
        label='Cold-run equilibrium temperature',
    )
    legend_handles = [temperature_line]
    if x_field == INTENSITY_FIELD:
        measured = np.isfinite(temperatures_uk)
        fit_intensities = x_values[measured]
        if np.unique(fit_intensities).size >= 2:
            slope, intercept = np.polyfit(fit_intensities, temperatures_uk[measured], 1)
            fit_range = fit_intensities[[0, -1]]
            fit_line, = temperature_axis.plot(
                fit_range, slope * fit_range + intercept, '--', color=temperature_color,
                linewidth=1.5, label=rf'Linear fit $T = {slope:.3g} I {intercept:+.3g}$',
            )
            legend_handles.append(fit_line)
    title = 'Rb-87 equilibrium temperature and cooling time' if has_cooling_time else 'Rb-87 equilibrium temperature'
    temperature_axis.set_title(f'{title}\n{title_detail}')
    temperature_axis.set_xlabel(x_label)
    temperature_axis.set_xticks(np.unique(x_values))
    temperature_axis.xaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
    temperature_axis.set_ylabel('Equilibrium temperature (µK)', color=temperature_color)
    temperature_axis.tick_params(axis='y', colors=temperature_color)
    temperature_axis.set_ylim(bottom=0)
    temperature_axis.set_axisbelow(True)
    temperature_axis.grid(color='0.88', linewidth=0.7)

    valid_times = np.isfinite(cooling_times_ms) & (cooling_times_ms > 0)
    if valid_times.any():
        time_axis = temperature_axis.twinx()
        time_line, = time_axis.plot(
            x_values, np.where(valid_times, cooling_times_ms, np.nan), 's--',
            color=time_color, linewidth=1.8, label='Hot-run cooling time',
        )
        time_axis.set_yscale('log')
        time_axis.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        time_axis.yaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
        time_axis.yaxis.set_minor_formatter(NullFormatter())
        time_axis.set_ylabel('Cooling time τ (ms, log scale)', color=time_color)
        time_axis.tick_params(axis='y', colors=time_color)
        time_axis.legend(handles=[*legend_handles, time_line], loc='center right', fontsize=9)
    else:
        temperature_axis.legend(handles=legend_handles, loc='best', fontsize=9)

    with plt.rc_context({'svg.fonttype': 'none'}):
        save_figure(fig, output_dir / f'{filename}.svg')
    return fig


def save_sweep_summary_plots(rows, output_dir):
    intensities = {float(row[INTENSITY_FIELD]) for row in rows}
    detunings = {}
    for row in rows:
        detunings.setdefault(float(row[DETUNING_FIELD]), []).append(row)

    if len(intensities) == 1 and len(detunings) > 1:
        intensity, = intensities
        return [save_sweep_summary_plot(
            rows, output_dir, DETUNING_FIELD, f'{intensity:g} W/m² per beam',
            'cold-temperature-vs-detuning',
        )]
    if len(intensities) < 2:
        return []

    figures = []
    for detuning, group in sorted(detunings.items()):
        filename = 'cold-temperature-vs-intensity'
        if len(detunings) > 1:
            filename += f'-{detuning!r}-nm'
        figures.append(save_sweep_summary_plot(
            group, output_dir, INTENSITY_FIELD, f'Δλ = {detuning:+.6g} nm', filename,
        ))
    return figures


def save_temperature_figures(fig, summary, args):
    save_figure(fig, args.output_dir / 'temperature-vs-time.svg')
    summary_figures = save_sweep_summary_plots(summary, args.output_dir)
    if not args.no_show:
        plt.show()
    plt.close(fig)
    for summary_figure in summary_figures:
        plt.close(summary_figure)


def redraw_saved_temperatures(args):
    traces_path = args.output_dir / 'temperature-traces.csv'
    summary_path = args.output_dir / 'summary.csv'
    with traces_path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        trace_rows = list(reader)
        trace_fields = reader.fieldnames
    with summary_path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        summary_rows = list(reader)
        summary_fields = list(dict.fromkeys([*(reader.fieldnames or []), *FIT_SUMMARY_FIELDS]))

    hot_runs = []
    for row in trace_rows:
        if row['time_ms']:
            if float(row['time_ms']) == 0:
                hot_runs.append([])
            if not hot_runs:
                raise ValueError('The first saved hot run must start at time zero.')
            hot_runs[-1].append(row)
    if not hot_runs or len(hot_runs) != len(summary_rows):
        raise ValueError('The saved temperature traces and summary do not match.')

    fig, axes = make_temperature_figure(len(hot_runs))
    setting_fields = (DETUNING_FIELD, INTENSITY_FIELD)
    for ax, rows, summary in zip(axes, hot_runs, summary_rows):
        setting = tuple(float(rows[0][field]) for field in setting_fields)
        if setting != tuple(float(summary[field]) for field in setting_fields):
            raise ValueError('The saved temperature traces and summary settings do not match.')
        times_ms = np.array([float(row['time_ms']) for row in rows])
        hot_mk = np.array([float(row['hot_temperature_mk']) for row in rows])
        tau_ms, fitted_mk, r_squared, status = fit_cooling(times_ms, hot_mk)
        fit_values = (tau_ms, r_squared, status, 0.0)
        summary.update(zip(FIT_SUMMARY_FIELDS, fit_values))
        fit_samples = fitted_mk if fitted_mk is not None else ()
        for row, fitted in zip_longest(rows, fit_samples):
            row['hot_fit_mk'] = fitted
        plot_hot_trace(ax, setting, times_ms, hot_mk, fitted_mk, tau_ms)

    write_csv(traces_path, trace_fields, ([row[field] for field in trace_fields] for row in trace_rows))
    write_csv(summary_path, summary_fields,
              ([row[field] for field in summary_fields] for row in summary_rows))
    save_temperature_figures(fig, summary_rows, args)


def ensemble_options(args, setting):
    detuning_nm, intensity_w_m2 = setting
    return dict(Natoms=args.atoms, workers=args.workers, detuning_nm=detuning_nm,
                intensity_w_m2=intensity_w_m2, y_beam_angle_deg=args.y_beam_angle,
                **mot_options(args))


def run_cold_ensemble(args, seed, options, *, tmax=COLD_TMAX):
    """Simulate from zero velocity and estimate equilibrium from the trace tail."""
    times_ms, temperatures_mk = temperature_trace(RB87_MANY.simulate_many(
        initial_temperature_K=0., tmax=tmax, samples=args.cold_samples,
        seed=seed.generate_state(4), **options))
    tail_start_ms = (1 - args.equilibrium_fraction) * times_ms[-1]
    equilibrium_mk = temperatures_mk[times_ms >= tail_start_ms].mean()
    return times_ms, temperatures_mk, tail_start_ms, equilibrium_mk


def run_sweep(args, settings):
    fig, axes = make_temperature_figure(len(settings))
    summary = []
    seeds = iter(np.random.SeedSequence(args.seed).spawn(2 * len(settings)))

    with (args.output_dir / 'temperature-traces.csv').open('w', newline='') as stream:
        traces = csv.writer(stream)
        traces.writerow([
            'detuning_nm', 'intensity_w_m2_per_beam', 'time_ms',
            'cold_temperature_mk', 'hot_temperature_mk', 'hot_fit_mk', 'cold_time_ms',
        ])
        for ax, (detuning_nm, intensity_w_m2) in zip(axes, settings):
            print(f'Δλ = {detuning_nm:+.6g} nm, {intensity_w_m2:g} W/m² per beam',
                  flush=True)
            options = ensemble_options(args, (detuning_nm, intensity_w_m2))
            print('  Simulating the gas from 0 K', flush=True)
            cold_times_ms, cold_mk, tail_start_ms, equilibrium_mk = run_cold_ensemble(
                args, next(seeds), options)

            print('  Simulating the gas from 7 mK', flush=True)
            hot_times_ms, hot_mk = temperature_trace(RB87_MANY.simulate_many(
                initial_temperature_K=7e-3, tmax=args.tmax, samples=args.hot_samples,
                seed=next(seeds).generate_state(4), **options))
            tau_ms, fitted_mk, r_squared, status = fit_cooling(hot_times_ms, hot_mk)
            summary.append((
                detuning_nm, intensity_w_m2, hot_times_ms[-1], tail_start_ms,
                equilibrium_mk, tau_ms, r_squared, status, cold_times_ms[-1], 0.0,
            ))
            traces.writerows(
                (detuning_nm, intensity_w_m2, hot_time, cold, hot, fitted, cold_time)
                for hot_time, cold, hot, fitted, cold_time in zip_longest(
                    hot_times_ms, cold_mk, hot_mk, () if fitted_mk is None else fitted_mk,
                    cold_times_ms)
            )
            stream.flush()

            print(f'  Equilibrium estimate = {equilibrium_mk:.4g} mK', flush=True)
            plot_hot_trace(ax, (detuning_nm, intensity_w_m2), hot_times_ms, hot_mk,
                           fitted_mk, tau_ms)
            if fitted_mk is not None:
                print(f'  τ = {tau_ms:.4g} ms, R² = {r_squared:.3f} ({status})', flush=True)
            else:
                print(f'  Cooling time unavailable ({status})', flush=True)

    write_csv(args.output_dir / 'summary.csv', SUMMARY_FIELDS, summary)
    save_temperature_figures(fig, [dict(zip(SUMMARY_FIELDS, row)) for row in summary], args)


def add_sweep_arguments(parser):
    parser.add_argument('--detuning-nm', type=float, nargs='+', default=[RB87_DEFAULT_DETUNING_NM],
                        help="Laser minus D2 F=2 to F'=3 vacuum wavelength in nm. "
                             'Positive means red. Default: %(default)s.')
    parser.add_argument('--intensity-w-m2', type=float, nargs='+', default=DEFAULT_INTENSITIES_W_M2,
                        help='Intensities per beam in W/m², run at every listed detuning. '
                             'Default: 20 40 60 80 100.')
    parser.add_argument('--atoms', type=int, default=96, help='Atoms per ensemble (at least 2).')
    parser.add_argument('--cold-samples', type=int, default=101,
                        help='Time samples per atom in the 0 K run (at least 2). '
                             'Default: %(default)s.')
    parser.add_argument('--equilibrium-fraction', type=float, default=0.2,
                        help='Final fraction of the cold run to average. Default: %(default)s.')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--no-show', action='store_true')


def validated_sweep_settings(parser, args):
    if args.workers < 1:
        parser.error('Use at least 1 worker.')
    if args.cold_samples < 2:
        parser.error('Use at least 2 cold samples.')
    if not np.isfinite(args.tmax) or args.tmax <= 0:
        parser.error('--tmax must be finite and positive.')
    if not 0 < args.equilibrium_fraction <= 1:
        parser.error('--equilibrium-fraction must be in (0, 1].')
    if args.seed is not None and args.seed < 0:
        parser.error('--seed must be nonnegative.')
    settings = list(product(args.detuning_nm, args.intensity_w_m2))
    for setting in settings:
        try:
            rb87_laser_settings(*setting)
        except ValueError as exc:
            parser.error(str(exc))
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_sweep_arguments(parser)
    parser.add_argument('--tmax', type=float, default=1e5,
                        help='Duration of the 7 mK run in 1/Gamma. Default: %(default)g. '
                             f'The 0 K run is fixed at {COLD_TMAX:g}.')
    parser.add_argument('--hot-samples', type=int, default=1001,
                        help='Time samples per atom in the 7 mK run (at least 3). '
                             'Default: %(default)s.')
    parser.add_argument('--plot-only', action='store_true',
                        help='Refit saved hot-run data and refresh the CSV fit columns and figures.')
    args = RB87_MANY.parse_ensemble_args(parser, __file__)
    if args.atoms < 2:
        parser.error('Use at least 2 atoms.')
    if args.plot_only:
        try:
            redraw_saved_temperatures(args)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f'Redrew sweep figures in {args.output_dir}')
        return
    if args.hot_samples < 3:
        parser.error('Use at least 3 hot samples.')
    settings = validated_sweep_settings(parser, args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_sweep(args, settings)
    RB87_MANY.save_run_parameters(args)
    print(f'Saved sweep results to {args.output_dir}')


if __name__ == '__main__':
    main()
