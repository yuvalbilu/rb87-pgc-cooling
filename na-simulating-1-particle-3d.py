"""One sodium atom in six-beam, three-dimensional polarization-gradient cooling.

Run with the same Python environment as na-simulating-1-particle.py.
Positions, velocities, and time use pylcp's dimensionless units.
"""

import os

# These small matrix operations run faster without BLAS thread overhead.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import matplotlib.pyplot as plt
import pylcp
import scipy.constants as cts
import lmfit


atom = pylcp.atom('23Na')
mass = (atom.state[2].gamma * atom.mass
        / (cts.hbar * (100 * 2 * np.pi * atom.transition[1].k)**2))


def return_hamiltonian(Fl, Delta):
    Hg, Bgq = pylcp.hamiltonians.singleF(F=Fl, gF=0, muB=1)
    He, Beq = pylcp.hamiltonians.singleF(F=Fl + 1, gF=1 / (Fl + 1), muB=1)
    dijq = pylcp.hamiltonians.dqij_two_bare_hyperfine(Fl, Fl + 1)
    return pylcp.hamiltonian(
        Hg, -Delta * np.eye(He.shape[0]) + He, Bgq, Beq, dijq, mass=mass
    )


def return_lasers(delta, s):
    """Make a sigma+/sigma- pair along each axis; s is per beam."""
    beams = []
    basis = np.eye(3)
    for jj, axis in enumerate(basis):
        # A fixed right-handed transverse basis for BOTH beams in this pair.
        # These vectors follow pylcp's spherical-to-Cartesian convention;
        # for z they reproduce the original [0, 0, 1] and [1, 0, 0] vectors.
        u = basis[(jj + 1) % 3]
        v = basis[(jj + 2) % 3]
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


def simulate(tmax=1e5, samples=501, det=-2.73, s=1.25, progress_bar=True):
    """Evolve one atom with recoil and no frozen axes or magnetic field."""
    laser_beams = return_lasers(0., s)
    hamiltonian = return_hamiltonian(2, det)
    magnetic_field = pylcp.constantMagneticField(np.zeros(3))
    obe = pylcp.obe(laser_beams, magnetic_field, hamiltonian,
                    include_mag_forces=False)
    obe.set_initial_position(np.zeros(3))
    obe.set_initial_velocity(np.zeros(3))
    obe.set_initial_rho_equally()
    obe.evolve_motion(
        [0, tmax],
        t_eval=np.linspace(0, tmax, samples),
        random_recoil=True,
        # pylcp's recoil solver needs this with newer SciPy versions.
        events=[],
        progress_bar=progress_bar,
        max_scatter_probability=0.5,
        record_force=True,
        freeze_axis=[False, False, False],
    )
    return obe


def plot_results(sol):
    """Plot motion and fit each velocity component after a 20% burn-in."""
    labels = ('x', 'y', 'z')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for jj, label in enumerate(labels):
        axes[0].plot(sol.t / 1e3, sol.v[jj], label=label, linewidth=0.75)
        axes[1].plot(sol.t / 1e3, sol.r[jj], label=label, linewidth=0.75)
    axes[0].set_ylabel(r'$v_i/(\Gamma/k)$')
    axes[1].set_ylabel(r'$k r_i$')
    for ax in axes:
        ax.set_xlabel(r'$\Gamma t / 10^3$')
        ax.legend()
    fig.tight_layout()

    fig_3d = plt.figure(figsize=(6, 5))
    ax_3d = fig_3d.add_subplot(111, projection='3d')
    ax_3d.plot(*sol.r, linewidth=0.75)
    ax_3d.scatter(*sol.r[:, 0], color='green', label='Start')
    ax_3d.scatter(*sol.r[:, -1], color='red', label='End')
    ax_3d.set(xlabel=r'$k x$', ylabel=r'$k y$', zlabel=r'$k z$')
    ax_3d.legend()
    fig_3d.tight_layout()

    # These are time samples of one trajectory, not an ensemble of atoms.
    velocities = sol.v[:, sol.t >= sol.t[0] + 0.2 * (sol.t[-1] - sol.t[0])]
    # Include every sample, including trajectories outside the original range.
    limit = max(0.1, 1.05 * np.max(np.abs(velocities)))
    bins = np.linspace(-limit, limit, 41)
    centers = (bins[:-1] + bins[1:]) / 2
    fig_hist, hist_axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for jj, (label, ax) in enumerate(zip(labels, hist_axes)):
        counts, _, _ = ax.hist(velocities[jj], bins=bins, alpha=0.6)
        populated = counts > 0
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
                # Each component obeys k_B T_i = m <(v_i - <v_i>)^2>.
                temperature_uK = (result.best_values['A_sigma']**2 * mass
                                  * cts.hbar * atom.state[2].gamma / cts.k * 1e6)
                print(f'Temperature {label}: {temperature_uK:.1f} uK')
                ax.set_title(f'{label}: {temperature_uK:.1f} uK')
                ax.legend()
            else:
                print(f'Temperature {label}: Gaussian fit did not converge.')
                ax.set_title(label)
        else:
            print(f'Temperature {label}: too few populated velocity bins for a fit.')
            ax.set_title(label)
        ax.set_xlabel(rf'$v_{label}/(\Gamma/k)$')
        ax.set_ylabel('Counts')
    fig_hist.tight_layout()


if __name__ == '__main__':
    obe = simulate()
    plot_results(obe.sol)
    plt.show()
