"""Sweep the zero-initial-temperature equilibrium of Rb-87 in 3D."""

import argparse
import csv
import importlib.util
import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

from numpy.random import SeedSequence

SOURCE = Path(__file__).with_name('rb87-temperature-sweep-3d.py')
SPEC = importlib.util.spec_from_file_location('rb87_temperature_sweep', SOURCE)
SWEEP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SWEEP)
RB87_MANY = SWEEP.RB87_MANY

SETTING_FIELDS = (SWEEP.DETUNING_FIELD, SWEEP.INTENSITY_FIELD)
TRACE_FIELDS = (*SETTING_FIELDS, 'cold_time_ms', 'cold_temperature_mk')
SUMMARY_FIELDS = (*SETTING_FIELDS, 'cold_duration_ms', 'equilibrium_window_start_ms',
                  'equilibrium_temperature_mk')


def plot_cold_trace(ax, setting, times_ms, temperatures_mk, tail_start_ms, equilibrium_mk):
    detuning_nm, intensity_w_m2 = setting
    ax.set_title(f'{intensity_w_m2:g} W/m² per beam, Δλ = {detuning_nm:+.6g} nm')
    ax.set_axisbelow(True)
    ax.grid(color='0.88', linewidth=0.7)
    ax.axvspan(tail_start_ms, times_ms[-1], color='#17688c', alpha=0.1)
    ax.plot(times_ms, temperatures_mk, color='#17688c', label='0 K start')
    ax.axhline(equilibrium_mk, linestyle='--', color='#a84d16',
               label=f'Tail mean {1e3 * equilibrium_mk:.3g} µK')
    ax.legend(fontsize='small')


def run_sweep(args, settings):
    fig, axes = SWEEP.make_temperature_figure(len(settings))
    summary = []
    # Retain the cold seeds from the paired sweep at the same seed and grid.
    seeds = SeedSequence(args.seed).spawn(2 * len(settings))[::2]
    with (args.output_dir / 'temperature-traces.csv').open('w', newline='') as stream:
        traces = csv.writer(stream)
        traces.writerow(TRACE_FIELDS)
        for ax, setting, seed in zip(axes, settings, seeds):
            detuning_nm, intensity_w_m2 = setting
            print(f'Δλ = {detuning_nm:+.6g} nm, {intensity_w_m2:g} W/m² per beam', flush=True)
            times_ms, temperatures_mk, tail_start_ms, equilibrium_mk = SWEEP.run_cold_ensemble(
                args, seed, SWEEP.ensemble_options(args, setting), tmax=args.tmax)
            traces.writerows((*setting, time_ms, temperature_mk)
                            for time_ms, temperature_mk in zip(times_ms, temperatures_mk))
            stream.flush()
            summary.append((*setting, times_ms[-1], tail_start_ms, equilibrium_mk))
            print(f'  Equilibrium estimate = {equilibrium_mk:.4g} mK', flush=True)
            plot_cold_trace(ax, setting, times_ms, temperatures_mk, tail_start_ms, equilibrium_mk)

    SWEEP.write_csv(args.output_dir / 'summary.csv', SUMMARY_FIELDS, summary)
    SWEEP.save_temperature_figures(fig, [dict(zip(SUMMARY_FIELDS, row)) for row in summary], args)


def redraw_saved_temperatures(args):
    with (args.output_dir / 'summary.csv').open(newline='') as stream:
        summary = list(csv.DictReader(stream))
    runs = []
    with (args.output_dir / 'temperature-traces.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            time_ms = float(row['cold_time_ms'])
            if time_ms == 0:
                runs.append([])
            if not runs:
                raise ValueError('The first saved cold run must start at time zero.')
            runs[-1].append(row)
    if not runs or len(runs) != len(summary):
        raise ValueError('The saved cold traces and summary do not match.')

    fig, axes = SWEEP.make_temperature_figure(len(runs))
    for ax, rows, entry in zip(axes, runs, summary):
        setting = tuple(float(entry[field]) for field in SETTING_FIELDS)
        if any(tuple(float(row[field]) for field in SETTING_FIELDS) != setting for row in rows):
            raise ValueError('The saved cold trace and summary settings do not match.')
        times_ms = [float(row['cold_time_ms']) for row in rows]
        temperatures_mk = [float(row['cold_temperature_mk']) for row in rows]
        plot_cold_trace(ax, setting, times_ms, temperatures_mk,
                        float(entry['equilibrium_window_start_ms']),
                        float(entry['equilibrium_temperature_mk']))
    SWEEP.save_temperature_figures(fig, summary, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    SWEEP.add_sweep_arguments(parser)
    parser.add_argument('--tmax', type=float, default=SWEEP.COLD_TMAX,
                        help='Cold run duration in 1/Gamma. Default: %(default)g.')
    parser.add_argument('--plot-only', action='store_true',
                        help='Redraw the figures from saved cold-run data.')
    args = RB87_MANY.parse_ensemble_args(parser, __file__)
    if args.plot_only:
        try:
            redraw_saved_temperatures(args)
        except (OSError, KeyError, ValueError) as exc:
            parser.error(str(exc))
    else:
        if args.atoms < 2:
            parser.error('Use at least 2 atoms.')
        settings = SWEEP.validated_sweep_settings(parser, args)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        run_sweep(args, settings)
        RB87_MANY.save_run_parameters(args)
    print(f'Saved cold sweep figures to {args.output_dir}')


if __name__ == '__main__':
    main()
