"""Run the Rb-87 optical Bloch trajectory solver with an intensity profile CSV."""

import argparse
import csv
from functools import partial
import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import matplotlib.pyplot as plt
import numpy as np

from molasses_units import RB87, RB87_DEFAULT_DETUNING_NM, d2_parameters, rb87_laser_settings
from molasses_mot import mot_options, save_figure
from rb87_accelerated_solver import _load_project_module, solve_trajectory


SWEEP = _load_project_module('rb87_temperature_sweep', 'rb87-temperature-sweep-3d.py')
RB87_MANY = SWEEP.RB87_MANY


def read_profile(path, temperature_mk):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'time_ms', SWEEP.INTENSITY_FIELD}.issubset(reader.fieldnames or ()):
            raise ValueError('The profile must have time_ms and intensity_w_m2_per_beam columns.')
        rows = list(reader)

    if len(rows) < 2:
        raise ValueError('The profile must have at least two time samples.')
    times_ms = np.array([float(row['time_ms']) for row in rows])
    intensities = np.array([float(row[SWEEP.INTENSITY_FIELD]) for row in rows])
    if not np.all(np.isfinite(times_ms)) or times_ms[0] != 0 or np.any(np.diff(times_ms) <= 0):
        raise ValueError('Profile times must start at zero, be finite, and strictly increase.')
    if not np.all(np.isfinite(intensities) & (intensities >= 0)):
        raise ValueError('Profile intensities must be finite and nonnegative.')

    expected_mk = np.array([float(row.get('temperature_mk') or 'nan') for row in rows])
    if np.any(np.isinf(expected_mk) | (expected_mk < 0)):
        raise ValueError('Expected temperatures must be nonnegative and finite where provided.')
    if temperature_mk is None:
        if np.isnan(expected_mk[0]):
            raise ValueError('Supply --temperature-mk when the profile has no starting temperature.')
        temperature_mk = float(expected_mk[0])
    if not np.isfinite(temperature_mk) or temperature_mk < 0:
        raise ValueError('The initial temperature must be finite and nonnegative.')
    return times_ms, intensities, temperature_mk, expected_mk


def save_results(output_dir, profile_times_ms, intensities, times_ms, temperatures_mk, expected_mk):
    applied_intensities = np.interp(times_ms, profile_times_ms, intensities)
    SWEEP.write_csv(
        output_dir / 'temperature-traces.csv',
        ('time_ms', SWEEP.INTENSITY_FIELD, 'temperature_mk'),
        zip(times_ms, applied_intensities, temperatures_mk),
    )

    fig, (intensity_ax, temperature_ax) = plt.subplots(
        2, 1, sharex=True, figsize=(7.6, 5.5), layout='constrained',
    )
    intensity_ax.plot(profile_times_ms, intensities, color='#17688c')
    intensity_ax.set(ylabel='Intensity per beam (W/m²)', title='Rb-87 cooling under the intensity profile')
    temperature_ax.plot(times_ms, temperatures_mk, color='#a84d16', label='Trajectory simulation')
    has_expected = np.isfinite(expected_mk)
    if has_expected.any():
        temperature_ax.plot(profile_times_ms, expected_mk, '--', color='#17688c',
                            label='Expected temperature (profile model)')
        temperature_ax.legend()
    temperature_ax.set(xlabel='Time (ms)', ylabel='Kinetic temperature (mK)')
    if np.all(temperatures_mk > 0) and np.all(expected_mk[has_expected] > 0):
        temperature_ax.set_yscale('log')
    for axis in (intensity_ax, temperature_ax):
        axis.grid(color='0.88', linewidth=0.7)
        axis.set_axisbelow(True)
    with plt.rc_context({'svg.fonttype': 'none'}):
        save_figure(fig, output_dir / 'temperature-vs-time.svg')
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', help='CSV from rb87-cooling-profile.py.')
    parser.add_argument('--temperature-mk', type=float,
                        help='Initial temperature. Defaults to the first profile temperature.')
    parser.add_argument('--detuning-nm', type=float, default=RB87_DEFAULT_DETUNING_NM,
                        help='Laser wavelength minus resonance wavelength in nm. Default: %(default)g.')
    parser.add_argument('--atoms', type=int, default=96)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--samples', type=int, default=1001, help='Number of output time samples.')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--no-show', action='store_true')
    args = RB87_MANY.parse_ensemble_args(parser, __file__)
    if args.atoms < 2 or args.workers < 1 or args.samples < 2:
        parser.error('Use at least 2 atoms, 1 worker, and 2 output samples.')
    if args.seed is not None and args.seed < 0:
        parser.error('The seed must be nonnegative.')
    try:
        profile_path = Path(args.profile)
        if profile_path.resolve() == (args.output_dir / 'temperature-traces.csv').resolve():
            raise ValueError('Choose an output directory that will not overwrite the input profile.')
        profile_times_ms, intensities, args.temperature_mk, expected_mk = read_profile(
            profile_path, args.temperature_mk,
        )
        detuning, saturation_per_intensity = rb87_laser_settings(args.detuning_nm, 1.)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    _, _, gamma = d2_parameters(RB87)
    profile_times = profile_times_ms * (1e-3 * gamma)
    trajectory_solver = partial(
        solve_trajectory, saturation_profile=(profile_times, intensities * saturation_per_intensity),
    )
    solutions = RB87_MANY.BASE.simulate_many(
        Natoms=args.atoms, tmax=profile_times[-1], samples=args.samples, workers=args.workers,
        seed=args.seed, species=RB87, det=detuning, initial_temperature_K=args.temperature_mk * 1e-3,
        y_beam_angle_deg=args.y_beam_angle, trajectory_solver=trajectory_solver, **mot_options(args),
    )
    times_ms, temperatures_mk = SWEEP.temperature_trace(solutions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig = save_results(args.output_dir, profile_times_ms, intensities, times_ms, temperatures_mk,
                       expected_mk)
    RB87_MANY.save_run_parameters(args)
    print(f'Saved profile simulation to {args.output_dir}')
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    main()
