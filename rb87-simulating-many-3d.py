"""3D optical molasses simulation for independent rubidium-87 atoms."""

import argparse
import importlib.util
import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import matplotlib.pyplot as plt

from molasses_units import (
    RB87, RB87_DEFAULT_DETUNING_NM, RB87_DEFAULT_INTENSITY_W_M2,
    add_rb87_laser_arguments, rb87_laser_settings,
)


ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('molasses_many_3d', ROOT / 'na-simulating-many-3d.py')
BASE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BASE)


def simulate_many(*, detuning_nm=RB87_DEFAULT_DETUNING_NM,
                  intensity_w_m2=RB87_DEFAULT_INTENSITY_W_M2, **options):
    """Simulate rubidium-87 motion and recoil with SI laser settings."""
    delta, s = rb87_laser_settings(detuning_nm, intensity_w_m2)
    return BASE.simulate_many(det=delta, s=s, species=RB87, **options)


def plot_results(sols, **options):
    return BASE.plot_results(sols, species=RB87, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_rb87_laser_arguments(parser)
    parser.add_argument('--atoms', type=int, default=96)
    parser.add_argument('--tmax', type=float, default=1e4, help='Run duration in 1/Gamma.')
    parser.add_argument('--samples', type=int, default=5001, help='Time samples per atom.')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'rb87-simulating-many-3d-results')
    args = parser.parse_args()

    sols = simulate_many(
        Natoms=args.atoms, tmax=args.tmax, samples=args.samples, workers=args.workers,
        seed=args.seed, detuning_nm=args.detuning_nm, intensity_w_m2=args.intensity_w_m2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_results(sols, output_dir=args.output_dir)
    print(f'Saved rubidium-87 ensemble SVG figures to {args.output_dir}')
    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()
