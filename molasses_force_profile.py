"""3D optical molasses force versus speed, averaged over positive-octant directions.

Uses the same explicit sigma+/sigma- beam pairs as the 3D motion simulations.
Negative F_parallel is cooling. The shaded band is angular variation, not an
error bar. Results include full Cartesian forces for further analysis.
"""

import os
import sys

# These small matrix operations run faster without BLAS thread overhead.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import matplotlib.pyplot as plt
import pylcp
import pathos
from pylcp.common import progressBar
from functools import lru_cache
from scipy.integrate import solve_ivp
from scipy.sparse import csc_matrix, vstack
from fractions import Fraction
from math import isqrt, lcm
from time import monotonic
from ast import literal_eval
from molasses_units import RB87, d2_parameters, normalized_mass
from molasses_mot import (ZERO_GRADIENTS, force_profile_position,
                          lande_factors, laser_collection, magnetic_field, mot_helicities,
                          normalized_beam_waist, validate_gradients)

try:
    from numba import njit
except ImportError:
    njit = None


def _density_rhs(r, rho, wavevectors, amplitudes, data, indices, indptr):
    """Evaluate the same sparse OBE operators and six plane-wave fields."""
    field = np.zeros(3, dtype=np.complex128)
    for beam in range(len(wavevectors)):
        phase = -(wavevectors[beam, 0]*r[0] + wavevectors[beam, 1]*r[1]
                  + wavevectors[beam, 2]*r[2])
        factor = np.exp(1j*phase)
        for component in range(3):
            field[component] += amplitudes[beam, component]*factor
    coefficients = np.zeros(7)
    coefficients[0] = 1.
    for ii in range(3):
        value = field[2-ii]
        if np.abs(value) > 1e-10:
            coefficients[1+2*ii] = value.real
            coefficients[2+2*ii] = value.imag
    size = len(rho)
    derivative = np.zeros_like(rho)
    for row in range(7*size):
        coefficient = coefficients[row // size]
        if coefficient != 0:
            value = 0.
            for entry in range(indptr[row], indptr[row+1]):
                value += data[entry]*rho[indices[entry]]
            derivative[row % size] += coefficient*value
    return derivative


if njit is not None:
    # Compile once per worker. Disk caches cannot reliably reload this script's
    # hyphenated/dynamic module name when it is launched from an IDE.
    _density_rhs = njit()(_density_rhs)


class CompiledMolassesOBE(pylcp.obe):
    """Fast RHS for this file's static plane waves and zero magnetic field.

    pylcp still handles integration and force evaluation.
    Set accelerate=False to compare with the original pylcp implementation.
    """

    def __init__(self, laser_beams, magnetic_field, hamiltonian, *, local_mot=False):
        super().__init__(laser_beams, magnetic_field, hamiltonian,
                         include_mag_forces=local_mot, transform_into_re_im=True)
        key, = self.laserBeams.keys()
        beams = self.laserBeams[key].beam_vector
        origin = np.zeros(3)
        self._wavevectors = np.array([beam.kvec(origin, 0.) for beam in beams])
        self._amplitudes = np.array([beam.electric_field(origin, 0.) for beam in beams])
        matrices = [self.ev_mat['decay'] + self.ev_mat['H0']]
        if local_mot:
            for field, operator in zip(magnetic_field.local_field, self.ev_mat['B']):
                matrices[0] = matrices[0] - field * operator
        for ii, q in enumerate((-1, 0, 1)):
            sign = -(-1.)**q
            matrices.extend((sign*self.ev_mat['reE'][key][ii],
                             sign*self.ev_mat['imE'][key][ii]))
        self._operators = vstack(matrices, format='csr')

    def _obe__drhodt(self, r, t, rho):
        operators = self._operators
        return _density_rhs(r, rho, self._wavevectors, self._amplitudes,
                            operators.data, operators.indices, operators.indptr)


def return_hamiltonian(Fl, Delta, species=RB87, *, mot_enabled=False):
    ground_g, excited_g = lande_factors(Fl, species, mot_enabled)
    Hg, Bgq = pylcp.hamiltonians.singleF(F=Fl, gF=ground_g, muB=1)
    He, Beq = pylcp.hamiltonians.singleF(F=Fl + 1, gF=excited_g, muB=1)
    dijq = pylcp.hamiltonians.dqij_two_bare_hyperfine(Fl, Fl + 1)
    return pylcp.hamiltonian(
        Hg, -Delta * np.eye(He.shape[0]) + He, Bgq, Beq, dijq,
        mass=normalized_mass(species),
    )


def return_lasers(delta, s, *, gradients=ZERO_GRADIENTS, beam_waist_mm=None,
                  species=RB87, local_position=None):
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
        if any(gradients) and mot_helicities(gradients, axis, jj) < 0:
            sigma_plus, sigma_minus = sigma_minus, sigma_plus
        for direction, polarization in ((1, sigma_plus), (-1, sigma_minus)):
            beams.append({
                'kvec': direction * axis,
                'pol': polarization,
                'pol_coord': 'cartesian',
                'delta': delta,
                's': s,
            })
    return laser_collection(beams, beam_waist_mm, species, local_position=local_position)


def angular_grid(angular_order=3):
    """Positive-octant solid-angle quadrature, invariant under axis cycles.

    Keep the nonnegative nodes of the original full-face [-1, 1] grid,
    preserving its angular density. Halve each zero-coordinate node's
    weight because it is shared with the neighboring octant. The solid-angle
    Jacobian is (1 + u*u + v*v)**(-3/2); normalize the retained weights.
    Order 3 gives 12 points, or 4 axis-cycle representatives.
    Increase angular_order to check angular convergence.
    """
    if not isinstance(angular_order, (int, np.integer)) or angular_order < 2:
        raise ValueError('angular_order must be an integer >= 2.')
    nodes, node_weights = np.polynomial.legendre.leggauss(angular_order)
    nonnegative = nodes >= 0
    nodes = nodes[nonnegative]
    node_weights = node_weights[nonnegative]
    node_weights = node_weights * np.where(nodes == 0, 0.5, 1.)
    directions, weights = [], []
    for axis in range(3):
        for u, wu in zip(nodes, node_weights):
            for v, wv in zip(nodes, node_weights):
                point = np.roll([1., u, v], axis)
                directions.append(point / np.linalg.norm(point))
                weights.append(wu * wv / (1 + u*u + v*v)**1.5)
    weights = np.array(weights)
    return np.array(directions), weights / weights.sum()


def symmetry_representatives(directions, position, reduce=True):
    """Reuse cyclic x -> y -> z rotations that also fix the start position.

    The explicit coherent beam phases are invariant under these proper
    rotations. Arbitrary axis swaps or sign flips need not preserve the
    fields at this fixed position, so do not assume the full cubic group.
    Return representative indices and rotations FROM each representative.
    """
    rotations = [np.roll(np.eye(3), shift, axis=0) for shift in range(3)]
    rotations = [rotation for rotation in rotations
                 if np.allclose(rotation @ position, position, atol=1e-12, rtol=0)]
    if not reduce:
        rotations = rotations[:1]
    unique, indices, transforms = [], [], []
    for direction in directions:
        match = None
        for jj, other in enumerate(unique):
            for rotation in rotations:
                if np.allclose(direction, rotation @ other, atol=1e-12, rtol=0):
                    match = (jj, rotation)
                    break
            if match is not None:
                break
        if match is None:
            unique.append(direction)
            match = (len(unique)-1, np.eye(3))
        indices.append(match[0])
        transforms.append(match[1])
    return np.array(unique), np.array(indices), np.array(transforms)


def velocity_direction(theta_deg, phi_deg):
    """Theta is measured from +z; phi is measured from +x toward +y."""
    theta, phi = np.deg2rad([theta_deg, phi_deg])
    return np.array([np.sin(theta)*np.cos(phi),
                     np.sin(theta)*np.sin(phi), np.cos(theta)])


@lru_cache(maxsize=1)
def get_force_model(det, s, accelerate, species=RB87, position=(0., 0., 0.),
                    gradients=ZERO_GRADIENTS, beam_waist_mm=None):
    """Reuse the model within each worker; every point resets its state."""
    args = (return_lasers(0., s, gradients=gradients, beam_waist_mm=beam_waist_mm,
                          species=species, local_position=position),
            magnetic_field(gradients, species, local_position=position),
            return_hamiltonian(2, det, species, mot_enabled=any(gradients)))
    if accelerate and njit is not None:
        return CompiledMolassesOBE(*args, local_mot=any(gradients))
    return pylcp.obe(*args, include_mag_forces=any(gradients), transform_into_re_im=True)


class PeriodicForce:
    """Reuse the original six coherent beams, OBE operators and force law."""

    def __init__(self, det, s, position, species=RB87, gradients=ZERO_GRADIENTS,
                 beam_waist_mm=None):
        self.obe = get_force_model(det, s, True, species, tuple(position), gradients, beam_waist_mm)
        if njit is None:
            # The periodic solver also uses the sparse operators without JIT.
            self.obe = CompiledMolassesOBE(self.obe.laserBeams, self.obe.magField,
                                           self.obe.hamiltonian, local_mot=any(gradients))
        self.position = position
        self.n = self.obe.hamiltonian.n
        size = self.n**2
        operators = self.obe._operators.toarray().reshape(7, size, size)
        columns, self.jac_rows = np.nonzero(np.any(operators, axis=0).T)
        self.jac_offsets = np.r_[0, np.cumsum(np.bincount(columns, minlength=size))]
        self.jac_entries = operators[:, self.jac_rows, columns]
        self.diagonal = np.arange(self.n) * (self.n + 1)
        self.stationary, self.stationary_residual = self.stationary_density(position)

    def stationary_density(self, position):
        generator = self.jacobian(self.coefficients(position))
        constrained = generator.toarray()
        # One OBE row is redundant because the evolution preserves trace.
        constrained[0] = 0.
        constrained[0, self.diagonal] = 1.
        trace_target = np.zeros(self.n**2)
        trace_target[0] = 1.
        try:
            state = np.linalg.solve(constrained, trace_target)
        except np.linalg.LinAlgError:
            # At a field node, any ground-state population is stationary.
            self.obe.set_initial_rho_equally()
            state = self.obe.rho0.copy()
        residual = np.max(np.abs(generator @ state))
        if residual > 1e-10:
            raise RuntimeError('The stationary density matrix fails the OBE residual check.')
        return state, residual

    def coefficients(self, position):
        waves = self.obe._wavevectors
        field = (np.exp(-1j * (waves @ position)) @ self.obe._amplitudes)[::-1]
        field[np.abs(field) <= 1e-10] = 0.
        coefficients = np.ones(7)
        coefficients[1::2] = field.real
        coefficients[2::2] = field.imag
        return coefficients

    def jacobian(self, coefficients):
        return csc_matrix((coefficients @ self.jac_entries, self.jac_rows,
                           self.jac_offsets), shape=(self.n**2, self.n**2))

    def force(self, positions, times, states):
        density = (self.obe.U @ states).reshape(self.n, self.n, *states.shape[1:])
        return self.obe.force(positions, times, density)

    def solve_trajectory(self, velocity, start, stop, state, rtol, atol,
                         *, origin=None, method='BDF'):
        if origin is None:
            origin = self.position

        def position(t):
            return origin + velocity*t

        def rhs(t, rho):
            values = self.obe._operators @ rho
            return self.coefficients(position(t)) @ values.reshape(7, -1)

        def jac(t, rho):
            return self.jacobian(self.coefficients(position(t)))

        solution = solve_ivp(
            rhs, (start, stop), state, method=method, jac=jac, dense_output=True,
            rtol=rtol, atol=atol, max_step=2*np.pi/(32*np.max(np.abs(velocity))))
        if not solution.success:
            raise RuntimeError(f'OBE integration failed for v={velocity}: {solution.message}')
        return solution

    def cycle_average(self, solution, period, displacement, force_atol, force_rtol):
        # Periodic trapezoidal quadrature. Nested grids check sampling error
        # separately from the period-to-period change and the ODE tolerances.
        previous = None
        change = np.full(3, np.inf)
        for points in (128, 256, 512, 1024, 2048, 4096, 8192):
            phase = np.arange(points) / points
            times = phase * period
            positions = self.position[:, None] + displacement[:, None] * phase
            mean = self.force(positions, times, solution.sol(times)).mean(axis=1)
            if previous is not None:
                change = np.abs(mean - previous)
                if np.all(change <= force_atol + force_rtol * np.abs(mean)):
                    return mean, change, True
            previous = mean
        return mean, change, False

    def moving_force(self, path, speed, *, rtol, atol, force_atol, force_rtol,
                     density_atol, max_cycles, max_wall_time=np.inf, method='BDF'):
        start = monotonic()
        displacement = 2*np.pi * path
        direction = path / np.linalg.norm(path)
        period = np.linalg.norm(displacement) / speed

        state = self.stationary.copy()
        previous = None
        force_change = np.full(3, np.inf)
        for cycle in range(1, max_cycles+1):
            solution = self.solve_trajectory(direction*speed, 0., period, state, rtol, atol,
                                             method=method)
            end = solution.y[:, -1]
            density_change = np.max(np.abs(end - state))
            mean, quadrature_change, quadrature_ok = self.cycle_average(
                solution, period, displacement, force_atol, force_rtol)
            if previous is not None:
                force_change = np.abs(mean - previous)
                force_ok = np.all(force_change <= force_atol + force_rtol * np.abs(mean))
                if density_change <= density_atol and force_ok:
                    status = 'converged' if quadrature_ok else 'quadrature_limit'
                    break
            if monotonic() - start >= max_wall_time:
                status = 'wall_time_limit'
                break
            previous = mean
            state = end
        else:
            status = 'cycle_limit'
        return mean, status, period, cycle, density_change, force_change, quadrature_change


@lru_cache(maxsize=1)
def get_periodic_model(det, s, position, species=RB87, gradients=ZERO_GRADIENTS,
                       beam_waist_mm=None):
    return PeriodicForce(det, s, np.asarray(position, dtype=float), species, gradients, beam_waist_mm)


PERIODIC_DEFAULTS = dict(
    periodic_max_speed=0.1,
    periodic_rtol=1e-8, periodic_atol=1e-10,
    periodic_force_atol=1e-8, periodic_force_rtol=1e-6,
    periodic_density_atol=1e-8, periodic_max_cycles=32,
)
QUASIPERIODIC_MAX_SPEED = 0.1
QUASIPERIODIC_CHUNK = 2000.


def periodic_path(direction, speed, max_speed):
    """Return the integer phase turns for an eligible closed path."""
    if speed > max_speed:
        return None
    period = common_field_period(direction)
    if not np.isfinite(period):
        return None
    return np.rint(direction * (period / (2*np.pi)))


def common_field_period(velocity, max_denominator=32):
    """Return a verified common beam-phase period, or NaN if none is found.

    Only recognize component ratios that match small rational numbers to
    roundoff; never replace an irrational ratio with an approximate period.
    A full 2*pi field period is conservative even if force repeats sooner.
    """
    frequencies = np.abs(np.asarray(velocity, dtype=float))
    fastest = np.max(frequencies)
    if fastest == 0:
        return np.nan
    ratios = frequencies / fastest
    denominator = 1
    for ratio in ratios:
        fraction = Fraction(float(ratio)).limit_denominator(max_denominator)
        if abs(float(fraction) - ratio) > 1e-12:
            return np.nan
        denominator = lcm(denominator, fraction.denominator)
    period = 2*np.pi*denominator / fastest
    cycles = frequencies*period / (2*np.pi)
    return period if np.allclose(cycles, np.round(cycles), atol=1e-10, rtol=0) else np.nan


def averaging_schedule(velocity, min_average_time, cycles_per_window,
                       max_average_time, max_doublings):
    """Doubling checkpoints, aligned to an exact field period when available."""
    speed = np.linalg.norm(velocity)
    first = max(min_average_time, cycles_per_window*2*np.pi/speed)
    period = common_field_period(velocity)
    if np.isfinite(period):
        first = max(1, int(np.ceil(first/period - 1e-12))) * period
    checkpoints = []
    for exponent in range(max_doublings + 1):
        duration = first * 2**exponent
        if duration > max_average_time*(1+1e-12):
            break
        checkpoints.append(duration)
    return checkpoints, period


def cumulative_force(obe, position, velocity, *, burn_in=500.,
                     min_average_time=200., cycles_per_window=4.,
                     max_average_time=2e5, max_wall_time=60.,
                     max_doublings=12, stable_checks=2,
                     force_atol=5e-4, force_rtol=0.01,
                     integration_chunk=500., sample_dt=1., samples_per_cycle=32,
                     rtol=1e-6, atol=1e-8, initial_rho='rateeq'):
    """Burn in, integrate force, and compare means at doubled durations.

    force_atol is in hbar*k*Gamma; force_rtol is a fraction (not squared).
    At each doubling, compare the new half's mean with the previous half's
    mean, component by component. Require stable_checks successive passes.
    This is a deterministic convergence diagnostic, not a statistical CI.
    max_average_time is in 1/Gamma; max_wall_time is in seconds, including
    burn-in/compilation. Wall time is checked between integration chunks.
    """
    positive = (min_average_time, cycles_per_window, max_average_time,
                max_wall_time, force_atol, integration_chunk, sample_dt, rtol, atol)
    if (not all(np.isfinite(value) and value > 0 for value in positive)
            or not np.isfinite(burn_in) or burn_in < 0
            or not np.isfinite(force_rtol) or force_rtol < 0
            or any(not isinstance(value, (int, np.integer)) or value < 1
                   for value in (max_doublings, stable_checks, samples_per_cycle))):
        raise ValueError('Invalid averaging time, tolerance, or checkpoint settings.')
    if initial_rho not in ('rateeq', 'equally'):
        raise ValueError("initial_rho must be 'rateeq' or 'equally'.")
    start = monotonic()
    obe.set_initial_position_and_velocity(np.asarray(position), np.asarray(velocity))
    if initial_rho == 'rateeq':
        obe.set_initial_rho_from_rateeq()
    else:
        obe.set_initial_rho_equally()
    checkpoints, period = averaging_schedule(
        velocity, min_average_time, cycles_per_window, max_average_time, max_doublings)
    # Resolve the fastest spatial field variation in force quadrature. ODE
    # timesteps are independently controlled by rtol/atol.
    dt = min(sample_dt, 2*np.pi/(samples_per_cycle*np.max(np.abs(velocity))))
    integral = np.zeros(3)
    mean = np.full(3, np.nan)
    change = np.full(3, np.inf)
    elapsed = 0.
    last_check_time = 0.
    time = 0.
    blocks = checks = stable = 0
    converged = False
    status = 'average_time_limit'
    # Retain exact integrals at the final budget's half/quarter boundaries.
    # A budget of 200000 need not coincide with the original doubling grid.
    budget_probes = [max_average_time/2**power
                     for power in range(stable_checks, -1, -1)]
    probe_integrals = {}

    def evolve(duration, sample_force):
        nonlocal time
        points = max(2, int(np.ceil(duration/dt)) + 1) if sample_force else 2
        obe.evolve_density([time, time+duration],
                           t_eval=np.linspace(time, time+duration, points),
                           rtol=rtol, atol=atol)
        sol = obe.sol
        if not sol.success or not np.isclose(sol.t[-1], time+duration):
            raise RuntimeError(f'OBE integration failed at v={velocity}: {sol.message}')
        result = None
        if sample_force:
            force = np.real(obe.force(sol.r, sol.t, sol.rho))
            if not np.all(np.isfinite(force)):
                raise RuntimeError(f'Nonfinite force at v={velocity}.')
            # Trapezoids weight endpoints correctly; chunks never double-count
            # their shared endpoint in the accumulated force integral.
            result = np.sum((force[:, 1:]+force[:, :-1]) / 2
                            * np.diff(sol.t)[None, :], axis=1)
        obe.set_initial_rho(sol.rho[:, :, -1])
        obe.set_initial_position_and_velocity(sol.r[:, -1], velocity)
        time += duration
        return result

    def advance(target):
        nonlocal integral, elapsed, blocks, mean
        duration = min(integration_chunk, target-elapsed)
        for probe in budget_probes:
            if elapsed + 1e-9 < probe < elapsed+duration:
                duration = probe-elapsed
                break
        integral += evolve(duration, True)
        elapsed += duration
        blocks += 1
        mean = integral/elapsed
        for probe in budget_probes:
            if abs(elapsed-probe) < 1e-8:
                probe_integrals[probe] = integral.copy()

    while time < burn_in:
        if monotonic()-start >= max_wall_time:
            status = 'wall_time_during_burn_in'
            break
        evolve(min(integration_chunk, burn_in-time), False)
    else:
        previous_mean = None
        previous_duration = 0.
        previous_integral = np.zeros(3)
        for target in checkpoints:
            while elapsed < target - 1e-10:
                if monotonic()-start >= max_wall_time:
                    status = 'wall_time_limit'
                    break
                advance(target)
            else:
                if previous_mean is not None:
                    new_half = (integral-previous_integral)/(elapsed-previous_duration)
                    change = np.abs(new_half-previous_mean)
                    tolerance = force_atol + force_rtol*np.maximum(
                        np.abs(mean), np.abs(previous_mean))
                    stable = stable+1 if np.all(change <= tolerance) else 0
                    checks += 1
                    last_check_time = elapsed
                    if stable >= stable_checks:
                        converged = True
                        status = 'converged'
                        break
                previous_mean = mean.copy()
                previous_integral = integral.copy()
                previous_duration = elapsed
                continue
            break
        else:
            # Use the remaining time budget for an estimate, but never claim
            # convergence from a comparison shorter than a full doubling.
            status = ('doubling_limit' if len(checkpoints) == max_doublings+1
                      else 'average_time_limit')
        if not converged and status == 'average_time_limit':
            while elapsed < max_average_time - 1e-10:
                if monotonic()-start >= max_wall_time:
                    status = 'wall_time_limit'
                    break
                advance(max_average_time)
    if (not converged and checkpoints and budget_probes[0] >= checkpoints[0]
            and all(probe in probe_integrals for probe in budget_probes)):
        # Check nested, exactly doubled averages ending at the actual budget.
        # This uses already-computed samples and the same tolerance/check count.
        stable = 0
        for previous, current in zip(budget_probes[:-1], budget_probes[1:]):
            previous_mean = probe_integrals[previous]/previous
            new_half = (probe_integrals[current]-probe_integrals[previous]) / previous
            whole_mean = probe_integrals[current]/current
            change = np.abs(new_half-previous_mean)
            tolerance = force_atol + force_rtol*np.maximum(
                np.abs(whole_mean), np.abs(previous_mean))
            stable = stable+1 if np.all(change <= tolerance) else 0
            checks += 1
        last_check_time = elapsed
        if stable >= stable_checks:
            converged = True
            status = 'converged'
    last_check_force_change = change.copy()
    if elapsed > last_check_time + 1e-9:
        # A budget may expire partway to the next doubling. The previous
        # checkpoint's change does not quantify the final partial estimate.
        change = np.full(3, np.inf)
    return mean, dict(converged=converged, status=status,
                      averaging_time=elapsed, burn_in_time=time-elapsed,
                      wall_time=monotonic()-start, chunks=blocks, checks=checks,
                      stable_checks=stable, force_change=change, field_period=period,
                      last_check_time=last_check_time,
                      last_check_force_change=last_check_force_change)


def weighted_force_average(times, forces, start, stop):
    """Smooth-window average on an irregular time grid, including endpoints."""
    left, right = np.searchsorted(times, [start, stop])
    interior = times[left:right]
    t = np.concatenate(([start], interior[interior > start], [stop]))
    samples = np.array([np.interp(t, times, component) for component in forces])
    phase = (t[1:-1]-start)/(stop-start)
    weights = np.zeros(t.size)
    weights[1:-1] = np.exp(4. - 1./(phase*(1.-phase)))
    mass = np.trapezoid(weights, t)
    if mass == 0.:
        return np.full(forces.shape[0], np.nan)
    return np.trapezoid(samples*weights, t, axis=1) / mass


def independent_phase_axis(direction):
    """Find the second phase of a two-frequency quadratic-irrational direction."""
    magnitudes = np.abs(direction)
    fastest = magnitudes.max()
    second = (magnitudes > 1e-12) & ~np.isclose(magnitudes, fastest, atol=1e-12, rtol=0)
    if not np.any(second) or np.ptp(magnitudes[second]) > 1e-12:
        return None
    ratio_squared = (magnitudes[second][0] / fastest)**2
    fraction = Fraction(float(ratio_squared)).limit_denominator(4096)
    if abs(float(fraction) - ratio_squared) > 1e-13:
        return None
    # The ratio of the two phase rates must be irrational to average over
    # the full torus. Rational paths only visit a closed subset of phases.
    if (isqrt(fraction.numerator)**2 == fraction.numerator
            and isqrt(fraction.denominator)**2 == fraction.denominator):
        return None
    return np.where(second, np.sign(direction), 0.)


def phase_averaged_force(model, velocity, phase_axis, options):
    """Integrate one fast phase sweep at uniformly spaced second phases."""
    start = monotonic()
    period = 2*np.pi/np.max(np.abs(velocity))
    burn_in = options['burn_in']
    samples = np.linspace(0., period, 513)
    method = options.get('low_speed_integrator')
    if method is None:
        method = 'Radau' if np.linalg.norm(velocity) <= .01 else 'BDF'
    maximum_lines = min(64, 4*2**options['max_doublings'])
    integrals = {}
    mean = np.full(3, np.nan)
    change = np.full(3, np.inf)
    quadrature_change = np.full(3, np.inf)
    status = 'phase_grid_limit'
    checks = 0
    if period > options['max_average_time']:
        status = 'average_time_limit'
    else:
        for count in (4, 8, 16, 32, 64):
            if count > maximum_lines:
                break
            phases = [Fraction(index, count) for index in range(count)]
            for phase in phases:
                if phase in integrals:
                    continue
                if monotonic()-start >= options['max_wall_time'] and integrals:
                    status = 'wall_time_limit'
                    break
                origin = model.position + (2*np.pi*phase)*phase_axis
                state, _ = model.stationary_density(origin - velocity*burn_in)
                solution = model.solve_trajectory(
                    velocity, -burn_in, period, state, options['rtol'], options['atol'],
                    origin=origin, method=method)
                positions = origin[:, None] + velocity[:, None]*samples
                force = model.force(positions, samples, solution.sol(samples))
                fine = np.trapezoid(force, samples, axis=1)/period
                coarse = np.trapezoid(force[:, ::2], samples[::2], axis=1)/period
                integrals[phase] = (fine, coarse)
            else:
                fine, coarse = np.array([integrals[phase] for phase in phases]).transpose(1, 0, 2)
                mean = fine.mean(axis=0)
                quadrature_change = np.abs(mean-coarse.mean(axis=0))
                first = fine[::2].mean(axis=0)
                second = fine[1::2].mean(axis=0)
                change = np.abs(first-second)
                checks += 1
                tolerance = options['force_atol'] + options['force_rtol']*np.abs(mean)
                if count >= 8 and np.all(change + quadrature_change <= tolerance):
                    status = 'converged'
                    break
                continue
            break
    if checks == 0 and integrals:
        # A partial grid is only a provisional estimate.
        mean = np.mean([value[0] for value in integrals.values()], axis=0)
    return mean, dict(
        converged=status == 'converged', status=status, averaging_time=period*len(integrals),
        burn_in_time=burn_in*len(integrals), wall_time=monotonic()-start,
        chunks=len(integrals), checks=checks, stable_checks=int(status == 'converged'),
        force_change=change, field_period=np.nan,
        last_check_time=period*2**(checks+1) if checks else 0.,
        last_check_force_change=change, quadrature_change=quadrature_change,
    )


def quasiperiodic_force(model, velocity, options):
    """Compare full and disjoint half-window averages on the actual trajectory."""
    start = monotonic()
    burn_in = options['burn_in']
    budget = options['max_average_time']
    dt = min(options['sample_dt'], 2*np.pi/(options['samples_per_cycle']
                                          * np.max(np.abs(velocity))))
    first = max(options['min_average_time'],
                options['cycles_per_window']*2*np.pi/np.linalg.norm(velocity))
    final = min(budget, first*2**options['max_doublings'])
    targets = [first*2**power for power in range(options['max_doublings']+1)
               if first*2**power < final]
    targets.append(final)

    state = model.stationary.copy()
    elapsed = 0.
    mean = np.full(3, np.nan)
    change = np.full(3, np.inf)
    times, forces = [], []
    status = 'average_time_limit' if final == budget else 'doubling_limit'
    blocks = checks = 0
    for target in targets:
        while elapsed < target:
            if monotonic()-start >= options['max_wall_time']:
                status = 'wall_time_limit'
                break
            end = min(elapsed + QUASIPERIODIC_CHUNK, target)
            duration = end - elapsed
            start_time = burn_in + elapsed
            if not times:
                start_time = 0.
            solution = model.solve_trajectory(
                velocity, start_time, burn_in+end, state, options['rtol'], options['atol'],
                method=options.get('low_speed_integrator') or 'BDF')
            sample = np.linspace(elapsed, end, max(3, int(np.ceil(duration/dt))+1))
            physical_times = burn_in + sample
            positions = model.position[:, None] + velocity[:, None]*physical_times
            force = model.force(positions, physical_times, solution.sol(physical_times))
            offset = 1 if times else 0
            times.append(sample[offset:])
            forces.append(force[:, offset:])
            state = solution.y[:, -1]
            elapsed = end
            blocks += 1
        if not times:
            break
        all_times = np.concatenate(times)
        all_forces = np.concatenate(forces, axis=1)
        mean = weighted_force_average(all_times, all_forces, 0., elapsed)
        if elapsed >= first:
            left = weighted_force_average(all_times, all_forces, 0., elapsed/2)
            right = weighted_force_average(all_times, all_forces, elapsed/2, elapsed)
            change = np.maximum(np.abs(left-right),
                                np.maximum(np.abs(left-mean), np.abs(right-mean)))
            checks += 1
            tolerance = options['force_atol'] + options['force_rtol']*np.abs(mean)
            if np.all(change <= tolerance):
                status = 'converged'
                break
        if status == 'wall_time_limit':
            break
    return mean, dict(
        converged=status == 'converged', status=status, averaging_time=elapsed,
        burn_in_time=burn_in if blocks else 0., wall_time=monotonic()-start,
        chunks=blocks, checks=checks, stable_checks=int(status == 'converged'),
        force_change=change, field_period=np.nan,
        last_check_time=elapsed if checks else 0., last_check_force_change=change,
    )


def calculate_force_point(task):
    """Return the accumulated force and diagnostics for one indexed point."""
    di, vi, direction, speed, position, det, s, options, accelerate, species, *mot = task
    gradients, *beam_options = mot or (ZERO_GRADIENTS,)
    waist, = beam_options or (None,)
    path = periodic_path(direction, speed, options['periodic_max_speed'])
    if path is not None:
        start = monotonic()
        model = get_periodic_model(det, s, tuple(position), species, gradients, waist)
        force, status, period, cycles, density_change, change, quadrature_change = (
            model.moving_force(
                path, speed, rtol=options['periodic_rtol'], atol=options['periodic_atol'],
                force_atol=options['periodic_force_atol'],
                force_rtol=options['periodic_force_rtol'],
                density_atol=options['periodic_density_atol'],
                max_cycles=options['periodic_max_cycles'],
                max_wall_time=options['max_wall_time'],
                method=options.get('low_speed_integrator') or 'BDF',
            )
        )
        info = dict(converged=status == 'converged', status=status,
                    averaging_time=period, burn_in_time=(cycles-1)*period,
                    wall_time=monotonic()-start, chunks=cycles, checks=cycles-1,
                    stable_checks=int(status == 'converged'), field_period=period,
                    force_change=change, last_check_force_change=change,
                    last_check_time=period if cycles > 1 else 0.,
                    density_change=density_change, quadrature_change=quadrature_change)
        return di, vi, force, info

    if speed <= QUASIPERIODIC_MAX_SPEED and not np.isfinite(common_field_period(direction)):
        model = get_periodic_model(det, s, tuple(position), species, gradients, waist)
        phase_axis = independent_phase_axis(direction)
        if phase_axis is None:
            force, diagnostics = quasiperiodic_force(model, direction*speed, options)
        else:
            force, diagnostics = phase_averaged_force(model, direction*speed,
                                                      phase_axis, options)
        return di, vi, force, diagnostics

    obe = get_force_model(det, s, accelerate, species, tuple(position), gradients, waist)
    cumulative_options = {key: value for key, value in options.items()
                          if key not in PERIODIC_DEFAULTS and key != 'low_speed_integrator'}
    force, diagnostics = cumulative_force(obe, position, direction*speed, **cumulative_options)
    return di, vi, force, diagnostics


def calculate_profiles(speeds=None, angular_order=3,
                       theta_degrees=(0, 30, 60, 90),
                       phi_degrees=(0, 45), position=(0., 0., 0.),
                       det=-2.73, s=1.25, workers=4, progress_bar=True,
                       reduce_symmetry=True, accelerate=True,
                       resume_from=None, species=RB87, low_speed_integrator=None,
                       mot_gradients_g_cm=ZERO_GRADIENTS, initial_radius_mm=0., seed=None,
                       beam_waist_mm=None,
                       **solver_overrides):
    """Calculate F(v n), then average F dot n over the positive octant.

    Speeds are positive; negative longitudinal force means cooling. Each OBE
    solution time-averages force at imposed constant velocity. A MOT scan holds the Zeeman field at its value at the
    selected starting position while averaging over optical phases. A Gaussian
    scan uses the field envelope and its gradient evaluated at that position.
    Axis-cycle equivalents share a calculation. Verified closed trajectories
    up to periodic_max_speed use periodic averaging. Low-speed aperiodic
    trajectories use phase averaging when two independent phases are recognized,
    or smooth-window averaging otherwise. Other points use cumulative doubling.
    Set low_speed_integrator to 'Radau' or 'BDF' to select the stiff ODE solver
    for the periodic, phase and smooth-window averages.
    The stationary force at position is saved separately.
    Species selects the D2 mass, wave number, and decay rate for the units.
    Increase angular_order and integration time to check numerical convergence.
    Default angle curves lie in the positive octant (theta, phi <= 90 deg).
    Interpreting this as a full-sphere average assumes sign-flip symmetry.
    accelerate=True compiles the cumulative solver's RHS when Numba is
    installed. Set False to use the original pylcp RHS for those points.
    resume_from reuses converged points from a compatible saved NPZ file;
    only failed points are rerun. Time budgets may increase on a retry.
    """
    if speeds is None:
        # Floating-point arange endpoints can overlap (notably at 0.1).
        speeds = np.unique(np.concatenate((np.arange(0.001, 0.01, 0.001),
                                 np.arange(0.01, 0.02, 0.002),
                                 np.arange(0.02, 0.03, 0.005),
                                 np.arange(0.03, 0.1, 0.01),
                                 np.arange(0.1, 5.1, 0.1))))
    speeds = np.asarray(speeds, dtype=float)
    gradients = validate_gradients(mot_gradients_g_cm)
    normalized_beam_waist(beam_waist_mm, species)
    position = force_profile_position(position, initial_radius_mm, species, seed)
    if resume_from is not None and initial_radius_mm and seed is None:
        with np.load(resume_from, allow_pickle=False) as previous:
            if previous.get('initial_radius_mm', 0.) == initial_radius_mm:
                position = previous['position']
    if any(gradients):
        reduce_symmetry = False
    if (speeds.ndim != 1 or speeds.size == 0 or
            not np.all(np.isfinite(speeds)) or np.any(speeds <= 0) or
            np.any(np.diff(speeds) <= 0)):
        raise ValueError('speeds must be finite, positive, and strictly increasing.')
    if workers < 1:
        raise ValueError('workers must be positive.')
    if low_speed_integrator not in (None, 'Radau', 'BDF'):
        raise ValueError("low_speed_integrator must be 'Radau', 'BDF' or None.")
    directions, weights = angular_grid(angular_order)
    angles = np.array([(theta, phi) for phi in phi_degrees
                       for theta in theta_degrees], dtype=float)
    if angles.size == 0 or not np.all(np.isfinite(angles)):
        raise ValueError('Provide nonempty finite theta_degrees and phi_degrees.')
    selected = np.array([velocity_direction(*angle) for angle in angles])
    all_directions = np.concatenate((directions, selected))
    unique, indices, transforms = symmetry_representatives(
        all_directions, position, reduce=reduce_symmetry)
    options = dict(burn_in=500., min_average_time=200., cycles_per_window=4.,
                   max_average_time=2e5, max_wall_time=60., max_doublings=12,
                   stable_checks=2, force_atol=5e-4, force_rtol=0.01,
                   integration_chunk=500., sample_dt=1., samples_per_cycle=32,
                   rtol=1e-6, atol=1e-8, initial_rho='rateeq',
                   low_speed_integrator=low_speed_integrator)
    options.update(PERIODIC_DEFAULTS)
    options.update(solver_overrides)
    cutoff = options['periodic_max_speed']
    if not np.isfinite(cutoff) or cutoff < 0.:
        raise ValueError('periodic_max_speed must be finite and nonnegative.')
    periodic_options = [key for key in PERIODIC_DEFAULTS
                        if key not in ('periodic_max_speed', 'periodic_max_cycles')]
    if (not all(np.isfinite(options[key]) and options[key] > 0.
                for key in periodic_options)
            or not isinstance(options['periodic_max_cycles'], (int, np.integer))
            or options['periodic_max_cycles'] < 2):
        raise ValueError('Use positive finite periodic tolerances and at least two cycles.')
    periodic_directions = np.array([np.isfinite(common_field_period(n)) for n in unique])
    use_periodic = periodic_directions[:, None] & (speeds <= cutoff)
    phase_directions = np.array([independent_phase_axis(n) is not None for n in unique])
    use_aperiodic = ~periodic_directions[:, None] & (speeds <= QUASIPERIODIC_MAX_SPEED)
    use_phase = use_aperiodic & phase_directions[:, None]
    use_weighted = use_aperiodic & ~phase_directions[:, None]
    integrator = low_speed_integrator or 'BDF'
    integrator_tag = integrator.lower()
    methods = np.select([use_periodic, use_phase, use_weighted],
                        [f'periodic_{integrator_tag}', 'phase_average', f'weighted_{integrator_tag}'],
                        default='cumulative_doubling')

    tasks = [(di, vi, direction, speed, position, det, s, options, accelerate, species)
             for di, direction in enumerate(unique)
             for vi, speed in enumerate(speeds)]
    if any(gradients) or beam_waist_mm is not None:
        tasks = [(*task, gradients, beam_waist_mm) for task in tasks]
    if progress_bar:
        n_average_independent = len(np.unique(indices[:len(directions)]))
        print(f'{len(directions)} averaging directions + {len(selected)} angle curves '
              f'-> {len(unique)} independent directions x {speeds.size} speeds; '
              f'{len(tasks)} tasks; {workers} workers.\n'
              f'Independent directions: {n_average_independent} for the average + '
              f'{len(unique) - n_average_independent} additional for angle curves.',
              flush=True)
        print('RHS: ' + ('Numba compiled (first point includes compilation).'
                        if accelerate and njit is not None else 'standard pylcp.'),
              flush=True)
        print(f'Periodic {integrator}: {np.count_nonzero(use_periodic)} points; '
              f'phase averaging: {np.count_nonzero(use_phase)} points; '
              f'weighted {integrator}: {np.count_nonzero(use_weighted)} points; '
              f'cumulative doubling: {np.count_nonzero(~(use_periodic | use_aperiodic))} points.',
              flush=True)
        print(f'Cumulative averaging: burn-in {options["burn_in"]:g}/Gamma; '
              f'force tolerance {options["force_atol"]:g} + '
              f'{100*options["force_rtol"]:g}%; '
              f'{options["max_wall_time"]:g} s budget per point.', flush=True)
    representative_forces = np.empty((len(unique), 3, speeds.size))
    shape = (len(unique), speeds.size)
    diagnostics = {
        'converged': np.zeros(shape, dtype=bool),
        'status': np.full(shape, '', dtype='U32'),
        **{key: np.zeros(shape) for key in
           ('averaging_time', 'burn_in_time', 'wall_time', 'field_period', 'last_check_time')},
        **{key: np.zeros(shape, dtype=int) for key in ('chunks', 'checks', 'stable_checks')},
        'force_change': np.empty((len(unique), 3, speeds.size)),
        'last_check_force_change': np.empty((len(unique), 3, speeds.size)),
        'density_change': np.full(shape, np.nan),
        'quadrature_change': np.full((len(unique), 3, speeds.size), np.nan),
    }
    if resume_from is not None:
        expected = dict(speeds=speeds, directions=directions, weights=weights,
                        angles_degrees=angles, position=position, det=det, s=s,
                        independent_directions=unique, representative_indices=indices,
                        representative_rotations=transforms)
        with np.load(resume_from, allow_pickle=False) as previous:
            if str(previous.get('species', '')) != species:
                raise ValueError('Cannot reuse results for a different species.')
            if (not np.array_equal(previous.get('mot_gradients_g_cm', ZERO_GRADIENTS), gradients)
                    or previous.get('initial_radius_mm', 0.) != initial_radius_mm):
                raise ValueError('Cannot reuse results after changing MOT gradients or initial radius.')
            if previous.get('beam_waist_mm', 0.) != (beam_waist_mm or 0.):
                raise ValueError('Cannot reuse results after changing the Gaussian beam waist.')
            for key, value in expected.items():
                if (key not in previous or previous[key].shape != np.shape(value)
                        or not np.allclose(previous[key], value, rtol=0, atol=1e-12)):
                    raise ValueError(f'Cannot reuse results: {key} does not match.')
            previous_method = str(previous['averaging_method'])
            if previous_method not in ('cumulative_doubling', 'periodic_bdf_and_cumulative',
                                       'hybrid_obe'):
                raise ValueError('Cannot reuse results from the old fixed-window solver.')
            previous_methods = (previous['independent_method']
                                if previous_method != 'cumulative_doubling'
                                else np.full(shape, 'cumulative_doubling'))
            previous_converged = previous['independent_converged']
            # Both stiff integrators use the same convergence checks and tolerances.
            reuse_stiff = previous_converged & (
                (use_periodic & np.isin(previous_methods, ('periodic_bdf', 'periodic_radau')))
                | (use_weighted & np.isin(previous_methods, ('weighted_bdf', 'weighted_radau'))))
            methods[reuse_stiff] = previous_methods[reuse_stiff]
            # Cumulative and phase averages target the same long-time mean.
            # On a retry, retain estimates that already passed their checks.
            reuse_aperiodic = (use_aperiodic & previous_converged
                               & (previous_methods == 'cumulative_doubling'))
            methods[reuse_aperiodic] = previous_methods[reuse_aperiodic]
            same_method = methods == previous_methods
            previous_options = literal_eval(str(previous['solver_options']))
            if np.any(same_method & ~use_periodic):
                for key in ('burn_in', 'initial_rho', 'sample_dt', 'samples_per_cycle'):
                    if previous_options[key] != options[key]:
                        raise ValueError(f'Cannot reuse results after changing {key}.')
                for key in ('force_atol', 'force_rtol', 'rtol', 'atol'):
                    if previous_options[key] > options[key]:
                        raise ValueError(f'Cached points used a looser {key}; rerun them.')
                if previous_options['stable_checks'] < options['stable_checks']:
                    raise ValueError('Cached points used fewer stable_checks; rerun them.')
            if np.any(same_method & use_periodic):
                for key in periodic_options:
                    if previous_options[key] > options[key]:
                        raise ValueError(f'Cached points used a looser {key}; rerun them.')
            stored_forces = np.concatenate((previous['force_vectors'],
                                            previous['angle_force_vectors']))
            for di in range(len(unique)):
                representative_forces[di] = stored_forces[np.flatnonzero(indices == di)[0]]
            for key in diagnostics:
                source = 'independent_'+key
                # Earlier files did not retain the last finite change separately.
                if key == 'last_check_force_change' and source not in previous:
                    source = 'independent_force_change'
                if source in previous:
                    diagnostics[key][...] = previous[source]
            diagnostics['converged'] &= same_method
        reused = diagnostics['converged']
        tasks = [task for task in tasks if not reused[task[0], task[1]]]
        if progress_bar:
            print(f'Reusing {np.count_nonzero(reused)} converged points; '
                  f'{len(tasks)} points to retry.', flush=True)
    progress = progressBar(prefix='Force profile:') if progress_bar and tasks else None
    if progress is not None:
        progress.print_string(f'Force profile: |{"-" * 30}| 0.0% (0/{len(tasks)})')
        sys.stdout.flush()

    def collect(iterator):
        for jj, (di, vi, force, point_info) in enumerate(iterator, start=1):
            representative_forces[di, :, vi] = force
            for key, values in diagnostics.items():
                value = point_info.get(key, np.nan)
                if values.ndim == 3:
                    values[di, :, vi] = value
                else:
                    values[di, vi] = value
            if progress is not None:
                progress.suffix = f' ({jj}/{len(tasks)})'
                progress.update(jj / len(tasks))
                sys.stdout.flush()

    if not tasks:
        pass
    elif workers == 1:
        collect(map(calculate_force_point, tasks))
    else:
        pool = pathos.pools.ProcessPool(nodes=min(workers, len(tasks)))
        try:
            # Unordered results keep the bar moving when an early point is slow.
            collect(pool.uimap(calculate_force_point, tasks, chunksize=1))
        finally:
            pool.close()
            pool.join()
            pool.clear()
    # Rotate vector forces back to the originally requested directions.
    forces = np.einsum('dij,djs->dis', transforms, representative_forces[indices])
    # Diagnostics count independent solves; expanded arrays support plotting.
    expanded_converged = diagnostics['converged'][indices]
    longitudinal = np.einsum('dcs,dc->ds', forces, all_directions)
    n_average = len(directions)
    mean = weights @ longitudinal[:n_average]
    spread = np.sqrt(weights @ (longitudinal[:n_average] - mean)**2)
    # Permutations preserve infinite diagnostic changes without 0*inf NaNs.
    change = np.array([diagnostics['force_change'][index][np.argmax(rotation, axis=1)]
                       for index, rotation in zip(indices, transforms)])
    projected_change = np.zeros_like(change)
    components = np.abs(all_directions[:, :, None])
    np.multiply(change, components, out=projected_change, where=components > 1e-12)
    parallel_change = np.sum(projected_change, axis=1)
    failures = ~diagnostics['converged']
    if np.any(failures):
        reasons, counts = np.unique(diagnostics['status'][failures], return_counts=True)
        detail = ', '.join(f'{reason}: {count}' for reason, count in zip(reasons, counts))
        print(f'{np.count_nonzero(failures)}/{failures.size} independent direction/speed '
              f'points did not converge ({detail}). Saved accumulated averages and '
              'diagnostics; these points are marked in the plots.')
    static_model = get_periodic_model(det, s, tuple(position), species, gradients, beam_waist_mm)
    static_force = static_model.force(position, 0., static_model.stationary)
    return dict(
        speeds=speeds, directions=directions, weights=weights,
        force_vectors=forces[:n_average],
        force_parallel=longitudinal[:n_average],
        force_parallel_mean=mean, force_parallel_spread=spread,
        angles_degrees=angles, angle_directions=selected,
        angle_force_vectors=forces[n_average:],
        angle_force_parallel=longitudinal[n_average:],
        converged=expanded_converged,
        average_converged=np.all(expanded_converged[:n_average], axis=0),
        force_change=change, force_parallel_change=parallel_change[:n_average],
        force_parallel_mean_change=weights @ parallel_change[:n_average],
        **{'independent_'+key: value for key, value in diagnostics.items()},
        position=position, static_force=static_force, mot_gradients_g_cm=gradients,
        initial_radius_mm=initial_radius_mm, beam_waist_mm=beam_waist_mm or 0.,
        stationary_residual=static_model.stationary_residual,
        det=det, s=s, angular_order=angular_order, species=species,
        average_domain='positive_octant',
        averaging_method='hybrid_obe',
        independent_method=methods,
        accelerated=accelerate and njit is not None,
        independent_directions=unique, representative_indices=indices,
        representative_rotations=transforms, reduce_symmetry=reduce_symmetry,
        independent_average_weights=np.bincount(indices[:n_average],
                                                weights=weights, minlength=len(unique)),
        solver_options=str(options),
    )


def plot_results(data):
    """Show the angular average, its low-speed detail, and angle slices."""
    speeds = data['speeds']
    mean = data['force_parallel_mean']
    spread = data['force_parallel_spread']
    average_converged = data.get('average_converged', np.ones(speeds.size, dtype=bool))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax in axes:
        ax.plot(speeds, mean, color='black', label='Octant solid-angle average')
        ax.fill_between(speeds, mean-spread, mean+spread, color='gray', alpha=0.25,
                        label='Directional standard deviation')
        failed = ~average_converged & np.isfinite(mean)
        if np.any(failed):
            ax.plot(speeds[failed], mean[failed], 'rx', label='Not converged')
        missing = ~np.isfinite(mean)
        if np.any(missing):
            ax.text(0.03, 0.97, f'{np.count_nonzero(missing)} speeds have no estimate',
                    transform=ax.transAxes, va='top', color='red', fontsize=8)
    axes[0].set_title('3D force profile')
    axes[1].set_title('Low-speed detail')
    if speeds[0] < min(0.1, speeds[-1]):
        axes[1].set_xlim(speeds[0], min(0.1, speeds[-1]))
    # Autoscale the zoom to the low-speed curves rather than the full range.
    near = (speeds <= 0.1) & np.isfinite(mean) & np.isfinite(spread)
    if np.any(near):
        low, high = np.min((mean-spread)[near]), np.max((mean+spread)[near])
        margin = max(0.1*(high-low), 1e-6)
        axes[1].set_ylim(min(low-margin, 0), max(high+margin, 0))
    for ax in axes:
        ax.axhline(0, color='gray', linewidth=0.6)
        ax.set_xlabel(r'$|\mathbf{v}|/(\Gamma/k)$')
        ax.set_ylabel(r'$F_\parallel/(\hbar k\Gamma)$')
        ax.legend(fontsize=8)
    fig.tight_layout()

    azimuths = np.unique(data['angles_degrees'][:, 1])
    fig_angles, angle_axes = plt.subplots(1, len(azimuths),
                                         figsize=(6*len(azimuths), 4), squeeze=False)
    for ax, phi in zip(angle_axes[0], azimuths):
        for jj, ((theta_i, phi_i), curve) in enumerate(zip(
                data['angles_degrees'], data['angle_force_parallel'])):
            if phi_i == phi:
                line, = ax.plot(speeds, curve, label=rf'$\theta={theta_i:g}^\circ$')
                if 'converged' in data:
                    ok = data['converged'][len(data['directions'])+jj]
                    ax.plot(speeds[~ok], curve[~ok], 'x', color=line.get_color())
        ax.plot(speeds, mean, 'k--', linewidth=1.5, label='Octant solid-angle average')
        ax.axhline(0, color='gray', linewidth=0.6)
        ax.set_title(rf'$\phi={phi:g}^\circ$; $\theta$ measured from $+z$')
        ax.set_xlabel(r'$|\mathbf{v}|/(\Gamma/k)$')
        ax.set_ylabel(r'$F_\parallel/(\hbar k\Gamma)$')
        ax.legend(fontsize=8)
    fig_angles.tight_layout()
    return fig, fig_angles
