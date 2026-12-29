"""3D optical molasses simulation for independent rubidium-87 atoms."""

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import matplotlib.pyplot as plt
import molasses_ensemble as BASE
from molasses_mot import add_mot_arguments, mot_options

from molasses_units import (
    RB87, RB87_DEFAULT_DETUNING_NM, RB87_DEFAULT_INTENSITY_W_M2,
    add_rb87_laser_arguments, rb87_laser_settings,
)


def simulate_many(*, detuning_nm=RB87_DEFAULT_DETUNING_NM,
                  intensity_w_m2=RB87_DEFAULT_INTENSITY_W_M2, **options):
    """Simulate rubidium-87 motion and recoil with SI laser settings."""
    delta, s = rb87_laser_settings(detuning_nm, intensity_w_m2)
    return BASE.simulate_many(det=delta, s=s, species=RB87, **options)


def plot_results(sols, **options):
    return BASE.plot_results(sols, species=RB87, **options)


def parse_ensemble_args(parser, script_file):
    add_mot_arguments(parser)
    parser.add_argument('--y-beam-angle', type=int, choices=(90, 60), default=90,
                        help='Angle in degrees from +x to the nominal y beam in the xy plane. '
                             'Default: %(default)s.')
    parser.add_argument('--output-dir', type=Path,
                        help='Results directory. The default includes -60deg for the 60° setup.')
    args = parser.parse_args()
    if args.output_dir is None:
        script = Path(script_file).resolve()
        suffix = '-60deg' if args.y_beam_angle == 60 else ''
        if any(args.mot_gradients_g_cm) or args.initial_radius_mm:
            suffix += '-mot'
        if args.beam_waist_mm is not None:
            suffix += '-gaussian'
        args.output_dir = script.with_name(f'{script.stem}{suffix}-results')
    return args


def save_run_parameters(args):
    """Record the command and parsed arguments, including defaults."""
    parameters = dict(vars(args), output_dir=str(args.output_dir))
    record = {
        'command': shlex.join([sys.executable, *sys.argv]),
        'parameters': parameters,
    }
    (args.output_dir / 'parameters.json').write_text(
        json.dumps(record, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_rb87_laser_arguments(parser)
    parser.add_argument('--atoms', type=int, default=96)
    parser.add_argument('--tmax', type=float, default=1e4, help='Run duration in 1/Gamma.')
    parser.add_argument('--samples', type=int, default=5001, help='Time samples per atom.')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--no-show', action='store_true')
    args = parse_ensemble_args(parser, __file__)

    sols = simulate_many(
        Natoms=args.atoms, tmax=args.tmax, samples=args.samples, workers=args.workers,
        seed=args.seed, detuning_nm=args.detuning_nm, intensity_w_m2=args.intensity_w_m2,
        y_beam_angle_deg=args.y_beam_angle, **mot_options(args))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_results(sols, output_dir=args.output_dir)
    save_run_parameters(args)
    print(f'Saved rubidium-87 ensemble figures to {args.output_dir}')
    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()
