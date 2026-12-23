"""Parallel 3D cooling of an ensemble of independent sodium atoms.

Uses six beams with explicit sigma+/sigma- pairs, as in the 3D one-atom file.
Like the original many-particle simulation, atoms do not interact with each other.
"""

import os

# These small matrix operations run faster without BLAS thread overhead.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import matplotlib.pyplot as plt
import pylcp
import scipy.constants as cts
import lmfit
import pathos
from pylcp.common import progressBar
from types import SimpleNamespace
from molasses_units import d2_parameters, normalized_mass


def return_hamiltonian(Fl, Delta, species='23Na'):
    Hg, Bgq = pylcp.hamiltonians.singleF(F=Fl, gF=0, muB=1)
    He, Beq = pylcp.hamiltonians.singleF(F=Fl + 1, gF=1 / (Fl + 1), muB=1)
    dijq = pylcp.hamiltonians.dqij_two_bare_hyperfine(Fl, Fl + 1)
    return pylcp.hamiltonian(
        Hg, -Delta * np.eye(He.shape[0]) + He, Bgq, Beq, dijq,
        mass=normalized_mass(species),
    )


def return_lasers(delta, s, *, y_beam_angle_deg=90.):
    """Make three sigma+/sigma- pairs with s per beam.

    The nominal y pair makes y_beam_angle_deg with +x in the xy plane.
    """
    beams = []
    basis = np.eye(3)
    for jj, axis in enumerate(basis):
        # A fixed right-handed transverse basis for BOTH beams in this pair.
        # These vectors follow pylcp's spherical-to-Cartesian convention;
        # for z they reproduce the original [0, 0, 1] and [1, 0, 0] vectors.
        u = basis[(jj + 1) % 3]
        v = basis[(jj + 2) % 3]
        if jj == 1 and y_beam_angle_deg != 90.:
            angle = np.deg2rad(y_beam_angle_deg)
            axis = np.array([np.cos(angle), np.sin(angle), 0.])
            v = np.cross(axis, u)
        sigma_plus = (-u + 1j * v) / np.sqrt(2)
        sigma_minus = (u + 1j * v) / np.sqrt(2)
        for direction, polarization in ((1, sigma_plus), (-1, sigma_minus)):
            beams.append({
                'kvec': direction * axis,
                'pol': polarization,
                'pol_coord': 'cartesian',
                'delta': delta,
                's': s,
            })
    return pylcp.laserBeams(beams, beam_type=pylcp.infinitePlaneWaveBeam)


def generate_random_solution(task):
    """Run one independent atom with its own recoil random generator."""
    seed, tmax, samples, det, s, species, initial_velocity, y_beam_angle_deg = task
    obe = pylcp.obe(
        return_lasers(0., s, y_beam_angle_deg=y_beam_angle_deg),
        pylcp.constantMagneticField(np.zeros(3)),
        return_hamiltonian(2, det, species),
        include_mag_forces=False,
    )
    obe.set_initial_position(np.zeros(3))
    obe.set_initial_velocity(initial_velocity)
    obe.set_initial_rho_equally()
    obe.evolve_motion(
        [0, tmax],
        t_eval=np.linspace(0, tmax, samples),
        events=[],
        random_recoil=True,
        rng=np.random.default_rng(seed),
        max_scatter_probability=0.5,
        freeze_axis=[False, False, False],
    )
    if not obe.sol.success:
        raise RuntimeError(f'Trajectory integration failed: {obe.sol.message}')
    # Keep motion only, avoiding density matrices and force histories per atom.
    return SimpleNamespace(t=obe.sol.t, r=obe.sol.r, v=obe.sol.v)


def simulate_many(Natoms=96, tmax=1e4, samples=5001, det=-2.73, s=1.25,
                  workers=4, seed=None, progress_bar=True, *, species='23Na',
                  initial_temperature_K=0., y_beam_angle_deg=90., trajectory_solver=None):
    """Simulate independent atoms with thermal velocities and recoil."""
    if Natoms < 1 or workers < 1:
        raise ValueError('Natoms and workers must be positive integers.')
    if tmax <= 0 or samples < 2:
        raise ValueError('tmax must be positive and samples must be at least 2.')
    if not np.isfinite(initial_temperature_K) or initial_temperature_K < 0:
        raise ValueError('Initial temperature must be finite and nonnegative.')
    seeds = np.random.SeedSequence(seed).spawn(Natoms)
    velocities = np.zeros((Natoms, 3))
    if initial_temperature_K > 0:
        mass, wave_number, gamma = d2_parameters(species)
        sigma = np.sqrt(cts.k * initial_temperature_K / mass) * wave_number / gamma
        for index, atom_seed in enumerate(seeds):
            thermal_rng = np.random.default_rng(atom_seed.spawn(1)[0])
            velocities[index] = thermal_rng.normal(scale=sigma, size=3)
    tasks = [(atom_seed, tmax, samples, det, s, species, velocity, y_beam_angle_deg)
             for atom_seed, velocity in zip(seeds, velocities)]
    sols = []
    progress = progressBar() if progress_bar else None
    if trajectory_solver is None:
        trajectory_solver = generate_random_solution

    def collect(results):
        for jj, sol in enumerate(results, start=1):
            sols.append(sol)
            if progress is not None:
                progress.update(jj / Natoms)

    if workers == 1:
        collect(map(trajectory_solver, tasks))
    else:
        # Keep one pool alive for the entire ensemble, including partial batches.
        pool = pathos.pools.ProcessPool(nodes=min(workers, Natoms))
        try:
            collect(pool.imap(trajectory_solver, tasks))
        except BaseException:
            pool.terminate()
            raise
        finally:
            pool.clear()
    return sols


def plot_results(sols, burn_in=0.2, sample_stride=250, *,
                 species='23Na', output_dir=None):
    """Pool velocity time samples across atoms after discarding the burn-in."""
    if not 0 <= burn_in < 1 or sample_stride < 1:
        raise ValueError('Use 0 <= burn_in < 1 and sample_stride >= 1.')
    t = sols[0].t
    keep = np.flatnonzero(t >= t[0] + burn_in * (t[-1] - t[0]))[::sample_stride]
    velocities = np.concatenate([sol.v[:, keep] for sol in sols], axis=1)
    mass, wave_number, gamma = d2_parameters(species)
    temperature_scale_uK = mass * (gamma/wave_number)**2 / cts.k * 1e6
    limit = max(0.1, 1.05 * np.max(np.abs(velocities)))
    bins = np.linspace(-limit, limit, 41)
    centers = (bins[:-1] + bins[1:]) / 2
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    temperatures = {}
    for jj, (label, ax) in enumerate(zip(('x', 'y', 'z'), axes)):
        counts, _, _ = ax.hist(velocities[jj], bins=bins, alpha=0.6)
        populated = counts > 0
        ax.set_title(label)
        if np.count_nonzero(populated) > 3:
            model = lmfit.models.GaussianModel(prefix='A_')
            params = model.guess(counts, x=centers)
            result = model.fit(
                counts[populated], params, x=centers[populated],
                weights=1 / np.sqrt(counts[populated]),
            )
            if result.success:
                x_fit = np.linspace(-limit, limit, 201)
                ax.plot(x_fit, result.eval(x=x_fit), label='Gaussian fit')
                temperature_uK = result.best_values['A_sigma']**2 * temperature_scale_uK
                temperatures[label] = temperature_uK
                print(f'Temperature {label}: {temperature_uK:.1f} uK')
                ax.set_title(f'{label}: {temperature_uK:.1f} uK')
                ax.legend()
            else:
                print(f'Temperature {label}: Gaussian fit did not converge.')
        else:
            print(f'Temperature {label}: too few populated velocity bins for a fit.')
        ax.set_xlabel(rf'$v_{label}/(\Gamma/k)$')
        ax.set_ylabel('Counts')
    if len(temperatures) == 3:
        print(f"Mean temperature: {np.mean(list(temperatures.values())):.1f} uK")
    fig.tight_layout()
    if output_dir is not None:
        fig.savefig(output_dir / 'velocity-histograms.svg')
    plot_trajectories(sols, output_dir=output_dir)
    return temperatures


def plot_trajectories(sols, *, output_dir=None):
    """Plot the ensemble trajectories and final positions in 3D."""
    fig_3d = plt.figure(figsize=(6, 5))
    ax_3d = fig_3d.add_subplot(111, projection='3d')
    for sol in sols:
        ax_3d.plot(*sol.r, linewidth=0.5, alpha=0.4)
    endpoints = np.array([sol.r[:, -1] for sol in sols])
    ax_3d.scatter(*endpoints.T, s=10, color='red', label='Final positions')
    ax_3d.set(xlabel=r'$k x$', ylabel=r'$k y$', zlabel=r'$k z$')
    ax_3d.legend()
    fig_3d.tight_layout()
    if output_dir is not None:
        fig_3d.savefig(output_dir / 'trajectories.svg')


if __name__ == '__main__':
    # Match the original many-particle run length, atom count, and sampling.
    Natoms = 96
    tmax = 1e4
    samples = 5001
    det = -2.73
    s = 1.25  # Saturation parameter per beam (six beams total).
    workers = 4
    sols = simulate_many(Natoms=Natoms, tmax=tmax, samples=samples,
                         det=det, s=s, workers=workers)
    plot_results(sols)
    plt.show()
