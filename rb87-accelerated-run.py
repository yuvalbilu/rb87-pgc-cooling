"""Run the rubidium thermal ensemble or temperature sweep with the compiled solver."""

import argparse
import os
from pathlib import Path
import runpy
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

ROOT = Path(__file__).resolve().parent
SCRIPTS = ('rb87-simulating-many-3d-thermal.py', 'rb87-temperature-sweep-3d.py',
           'rb87-cold-temperature-sweep-3d.py')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('script', type=lambda value: Path(value).name, choices=SCRIPTS)
    parser.add_argument('options', nargs=argparse.REMAINDER, help='Options for the selected script.')
    args = parser.parse_args()

    launcher_argv = sys.argv
    script = ROOT / args.script
    entry = runpy.run_path(str(script))
    rubidium = entry['RB87_MANY']
    ensemble = rubidium.BASE
    simulate_many = ensemble.simulate_many
    save_run_parameters = rubidium.save_run_parameters

    def simulate_accelerated(*options, **settings):
        import numpy as np
        from rb87_accelerated_solver import solve_trajectory
        from molasses_mot import ZERO_GRADIENTS, validate_gradients

        print('Compiling the accelerated trajectory solver.', flush=True)
        gradients = validate_gradients(settings.get('mot_gradients_g_cm', ZERO_GRADIENTS))
        # Warm the compiled kernels before forking the first ensemble's workers.
        solve_trajectory((
            np.random.SeedSequence(0), 1., 2, settings['det'], settings['s'],
            settings['species'], np.zeros(3), settings.get('y_beam_angle_deg', 90),
            np.zeros(3), gradients, settings.get('beam_waist_mm'),
        ))
        ensemble.generate_random_solution = solve_trajectory
        ensemble.simulate_many = simulate_many
        return simulate_many(*options, **settings)

    def save_accelerated_run_parameters(parameters):
        parameters.solver = 'accelerated'
        script_argv = sys.argv
        try:
            sys.argv = launcher_argv
            save_run_parameters(parameters)
        finally:
            sys.argv = script_argv

    ensemble.simulate_many = simulate_accelerated
    rubidium.save_run_parameters = save_accelerated_run_parameters
    try:
        sys.argv = [str(script), *args.options]
        entry['main']()
    finally:
        sys.argv = launcher_argv


if __name__ == '__main__':
    main()
