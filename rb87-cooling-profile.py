"""Generate an Rb-87 cooling intensity ramp from a sweep summary."""

import argparse
import csv
from itertools import chain
from math import exp, isfinite
from pathlib import Path
import sys

import numpy as np


INTENSITY_FIELD = 'intensity_w_m2_per_beam'
EQUILIBRIUM_FIELD = 'equilibrium_temperature_mk'
COOLING_TIME_FIELD = 'cooling_time_ms'
PROFILE_FIELDS = ('time_ms', INTENSITY_FIELD, 'temperature_mk',
                  EQUILIBRIUM_FIELD, COOLING_TIME_FIELD)


def load_sweep(path, detuning_nm):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        missing = {INTENSITY_FIELD, EQUILIBRIUM_FIELD, COOLING_TIME_FIELD} - set(
            reader.fieldnames or ()
        )
        if missing:
            raise ValueError(f'Missing summary columns: {", ".join(sorted(missing))}')
        rows = list(reader)

    if rows and 'detuning_nm' in rows[0]:
        detunings = {float(row['detuning_nm']) for row in rows}
        if detuning_nm is None and len(detunings) > 1:
            raise ValueError('The summary contains multiple detunings. Select one with --detuning-nm.')
        if detuning_nm is not None:
            rows = [row for row in rows if float(row['detuning_nm']) == detuning_nm]
    elif detuning_nm is not None:
        raise ValueError('--detuning-nm requires a detuning_nm column.')

    measurements = {}
    for row in rows:
        intensity = float(row[INTENSITY_FIELD])
        equilibrium = float(row[EQUILIBRIUM_FIELD])
        if not isfinite(intensity) or intensity < 0 or not isfinite(equilibrium) or equilibrium < 0:
            raise ValueError('Sweep intensities and equilibrium temperatures must be finite and nonnegative.')
        if intensity in measurements:
            raise ValueError(f'The sweep has more than one row at {intensity:g} W/m² per beam.')

        raw_time = row[COOLING_TIME_FIELD].strip()
        cooling_time = float(raw_time) if raw_time else np.nan
        if raw_time and (not isfinite(cooling_time) or cooling_time <= 0):
            raise ValueError(f'Cooling time must be positive and finite at {intensity:g} W/m² per beam.')
        measurements[intensity] = (equilibrium, cooling_time)

    if len(measurements) < 2:
        raise ValueError('The selected sweep must have at least two distinct intensities.')

    return np.array([
        (intensity, *measurements[intensity]) for intensity in sorted(measurements)
    ]).T


def cooling_profile(sweep, min_intensity, max_intensity, temperature, dt_ms):
    """Sample the highest intensity allowed by the half-temperature target."""
    intensities, equilibria, cooling_times = sweep
    known_times = np.isfinite(cooling_times)
    if not known_times.any():
        raise ValueError('The selected sweep has no cooling times.')
    time_intensities = intensities[known_times]
    measured_times = cooling_times[known_times]
    if min_intensity < time_intensities[0] or max_intensity > time_intensities[-1]:
        raise ValueError(
            f'Requested intensities must be within {time_intensities[0]:g} to '
            f'{time_intensities[-1]:g} W/m² per beam, the range with known cooling times.'
        )

    slope, intercept = np.polyfit(intensities, equilibria, 1)
    min_equilibrium = slope * min_intensity + intercept
    max_equilibrium = slope * max_intensity + intercept
    if not all(isfinite(value) and value > 0 for value in (min_equilibrium, max_equilibrium)):
        raise ValueError('The linear fit must predict a positive equilibrium at every profile intensity.')
    if min_intensity < max_intensity and slope <= 0:
        raise ValueError('The equilibrium fit must increase with intensity to generate a cooling ramp.')

    step = 0
    while True:
        target = temperature / 2
        if target <= min_equilibrium:
            intensity = min_intensity
        elif target >= max_equilibrium:
            intensity = max_intensity
        else:
            intensity = (target - intercept) / slope
        equilibrium = slope * intensity + intercept
        cooling_time = np.interp(intensity, time_intensities, measured_times)
        yield step * dt_ms, intensity, temperature, equilibrium, cooling_time
        if target < min_equilibrium:
            return
        cooled = max(equilibrium, temperature * exp(-dt_ms / cooling_time))
        if cooled >= temperature:
            raise ValueError('The timestep is too small to change the temperature at this intensity.')
        temperature = cooled
        step += 1


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='Each row samples the intensity ramp at one timestamp. The last row '
               'marks completion at less than twice the fitted equilibrium at minimum intensity.',
    )
    parser.add_argument('summary', type=Path, help='Path to the sweep summary CSV.')
    parser.add_argument('--initial-temperature-mk', type=float, required=True)
    parser.add_argument('--min-intensity-w-m2', type=float, required=True,
                        help='Minimum intensity per beam in W/m².')
    parser.add_argument('--max-intensity-w-m2', type=float, required=True,
                        help='Maximum intensity per beam in W/m².')
    parser.add_argument('--dt-ms', type=float, required=True, help='Time step in ms.')
    parser.add_argument('--detuning-nm', type=float, help='Select a detuning from a combined sweep.')
    parser.add_argument('--output', type=Path, help='Output CSV path. Defaults to standard output.')
    args = parser.parse_args()

    if not isfinite(args.initial_temperature_mk) or args.initial_temperature_mk < 0:
        parser.error('The initial temperature must be finite and nonnegative.')
    if not (isfinite(args.max_intensity_w_m2)
            and 0 <= args.min_intensity_w_m2 <= args.max_intensity_w_m2):
        parser.error('The intensities must satisfy 0 <= minimum <= maximum and be finite.')
    if not isfinite(args.dt_ms) or args.dt_ms <= 0:
        parser.error('The timestep must be positive and finite.')
    if args.output is not None and args.output.resolve() == args.summary.resolve():
        parser.error('The output path must differ from the input summary.')

    try:
        sweep = load_sweep(args.summary, args.detuning_nm)
        profile = cooling_profile(sweep, args.min_intensity_w_m2, args.max_intensity_w_m2,
                                  args.initial_temperature_mk, args.dt_ms)
        first_row = next(profile)
        profile = chain((first_row,), profile)
        if args.output is None:
            writer = csv.writer(sys.stdout)
            writer.writerow(PROFILE_FIELDS)
            writer.writerows(profile)
        else:
            with args.output.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(PROFILE_FIELDS)
                writer.writerows(profile)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
