"""3D rubidium-87 D2 molasses force profile for the F=2 to F'=3 transition."""

import argparse
import importlib.util
import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import Boltzmann
from molasses_units import (
    RB87, RB87_DEFAULT_DETUNING_NM, RB87_DEFAULT_INTENSITY_W_M2,
    add_rb87_laser_arguments, d2_parameters, rb87_laser_settings,
)


ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('force_profile_3d', ROOT / 'na-force-profile-3d.py')
BASE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BASE)

REFERENCE_TEMPERATURE_MK = 7.


def calculate_profiles(*, detuning_nm=RB87_DEFAULT_DETUNING_NM,
                       intensity_w_m2=RB87_DEFAULT_INTENSITY_W_M2, **options):
    """Run the full 3D solver with rubidium-87 D2 parameters."""
    delta, s = rb87_laser_settings(detuning_nm, intensity_w_m2)
    # Radau damps the fast optical coherences along slow trajectories.
    options.setdefault('low_speed_integrator', 'Radau')
    data = BASE.calculate_profiles(species=RB87, det=delta, s=s, **options)
    mass, wave_number, gamma = d2_parameters(RB87)
    # Match the mean kinetic energy of a 3D thermal velocity distribution.
    temperature_k = REFERENCE_TEMPERATURE_MK * 1e-3
    speed_m_per_s = np.sqrt(3 * Boltzmann * temperature_k / mass)
    data.update(detuning_nm=detuning_nm, intensity_w_m2=intensity_w_m2,
                reference_temperature_mK=REFERENCE_TEMPERATURE_MK,
                reference_speed_m_per_s=speed_m_per_s,
                reference_speed=speed_m_per_s * wave_number / gamma)
    return data


def plot_results(data):
    average, angles = BASE.plot_results(data)
    speed = data['reference_speed']
    label = f"{data['reference_temperature_mK']:g} mK (3D RMS speed)"
    zoom = average.axes[1]
    for figure in (average, angles):
        for ax in figure.axes:
            left, right = ax.get_xlim()
            if ax is not zoom or left <= speed <= right:
                ax.axvline(speed, color='tab:orange', linestyle='--', label=label)
                ax.legend(fontsize=8)
        figure.suptitle(r"$^{87}$Rb D$_2$ molasses")
        figure.tight_layout()
    return average, angles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speeds', type=float, nargs='+', help='Speeds in Gamma/k.')
    add_rb87_laser_arguments(parser)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-average-time', type=float, default=2e5)
    parser.add_argument('--max-wall-time', type=float, default=60.)
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'rb87-force-profile-3d-results')
    args = parser.parse_args()

    output = args.output_dir
    archive = output / 'rb87-force-profile-3d.npz'
    data = calculate_profiles(
        speeds=args.speeds, detuning_nm=args.detuning_nm,
        intensity_w_m2=args.intensity_w_m2, workers=args.workers,
        max_average_time=args.max_average_time, max_wall_time=args.max_wall_time,
        resume_from=archive if args.retry_failed else None)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(archive, **data)
    average, angles = plot_results(data)
    average.savefig(output / 'rb87-force-profile-3d-average.svg')
    angles.savefig(output / 'rb87-force-profile-3d-angles.svg')
    print(f"7 mK reference: {data['reference_speed_m_per_s']:.4g} m/s "
          f"({data['reference_speed']:.4g} Gamma/k)")
    print(f'Saved rubidium-87 force data and SVG figures to {output}')
    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()
