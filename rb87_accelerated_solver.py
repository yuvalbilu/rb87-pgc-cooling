"""Compiled trajectory worker for zero-field 3D optical molasses."""

import importlib.util
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numba import njit
import pylcp
from scipy.integrate import RK45


def _load_project_module(name, filename):
    path = Path(__file__).resolve().with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_force_profile = _load_project_module('molasses_force_profile', 'na-force-profile-3d.py')
_ensemble = _load_project_module('molasses_ensemble', 'na-simulating-many-3d.py')
_density_rhs = _force_profile._density_rhs


@njit
def _motion_derivative(t, y, wavevectors, amplitudes, gradients, dipoles, gamma, mass,
                       data, indices, indptr, profile_times, profile_saturations):
    """Evaluate the density, velocity, and position derivatives."""
    r, rho = y[-3:], y[:-6]
    dy = np.empty_like(y)
    field_scale = 1.
    if profile_times.size:
        field_scale = np.sqrt(np.interp(t, profile_times, profile_saturations))
        amplitudes = field_scale * amplitudes
    dy[:-6] = _density_rhs(r, rho, wavevectors, amplitudes, data, indices, indptr)
    gradient = np.zeros((3, 3), dtype=np.complex128)
    for beam in range(len(wavevectors)):
        phase = 0.
        for j in range(3):
            phase -= wavevectors[beam, j] * r[j]
        factor = np.exp(1j * phase)
        for j in range(3):
            for q in range(3):
                gradient[j, q] += gradients[beam, j, q] * factor
    moments = np.zeros(3, dtype=np.complex128)
    for q in range(3):
        for j in range(len(rho)):
            moments[q] += dipoles[q, j] * rho[j]
    if max(abs(moments[0].imag), abs(moments[1].imag), abs(moments[2].imag)) <= 1e-8:
        moments = moments.real.astype(np.complex128)
    for j in range(3):
        force = 0.
        for q in range(3):
            sign = 1. if q == 1 else -1.
            force += (sign * gamma * moments[q] * gradient[j, 2-q]).real / 2.
        dy[-6+j] = field_scale * force / mass
        dy[-3+j] = y[-6+j]
    return dy


@njit
def _apply_recoil(y, dt, rates, states, velocity, generator):
    """Apply the accepted step's recoil and compute the next step cap."""
    total = 0.
    events = 0
    for i in range(len(rates)):
        probability = dt * rates[i] * y[states[i]]
        total += probability
        events += generator.random() < probability
    for _ in range(events):
        change = np.zeros(3)
        for _ in range(2):
            phi = 2 * np.pi * generator.random()
            theta = np.arccos(2 * generator.random() - 1)
            change[0] += np.sin(theta) * np.cos(phi)
            change[1] += np.sin(theta) * np.sin(phi)
            change[2] += np.cos(theta)
        y[-6:-3] += velocity * change
    return .5 * dt / total if total != 0 else np.inf


@njit
def _integrate_motion(times, y, f, h_abs, a, b, c, e, p, rates, states, velocity, generator, rhs):
    """Run adaptive RK45 and evaluate its dense output at the requested times."""
    result = np.empty((6, len(times)))
    result[:, 0] = y[-6:]
    next_sample = 1
    profile_times = rhs[-2]
    next_knot = 1
    time, maximum_step = 0., np.inf
    stages = np.empty((7, len(y)))
    trial = np.empty_like(y)
    new = np.empty_like(y)

    while time < times[-1]:
        h_abs = min(h_abs, maximum_step)
        # End a step at each ramp knot so adaptive stepping cannot skip a pulse.
        while next_knot < len(profile_times) and profile_times[next_knot] <= time:
            next_knot += 1
        segment_end = times[-1]
        if next_knot < len(profile_times):
            segment_end = min(segment_end, profile_times[next_knot])
        rejected = False
        while True:
            end = min(time + h_abs, segment_end)
            if end == time:
                raise RuntimeError('Adaptive integration step is too small')
            h = end - time
            stages[0] = f
            for stage in range(1, 6):
                for i in range(len(y)):
                    value = 0.
                    for j in range(stage):
                        value += stages[j, i] * a[stage, j]
                    trial[i] = y[i] + h * value
                stages[stage] = _motion_derivative(time + h * c[stage], trial, *rhs)
            for i in range(len(y)):
                value = 0.
                for j in range(6):
                    value += stages[j, i] * b[j]
                new[i] = y[i] + h * value
            stages[6] = _motion_derivative(end, new, *rhs)
            # SciPy RK45 defaults are atol=1e-6 and rtol=1e-3.
            error_sum = 0.
            for i in range(len(y)):
                value = 0.
                for j in range(7):
                    value += stages[j, i] * e[j]
                scale = 1e-6 + 1e-3 * max(abs(y[i]), abs(new[i]))
                error_sum += (h * value / scale) ** 2
            error = np.sqrt(error_sum / len(y))
            if error < 1.:
                factor = min(10., .9 * error ** (-.2)) if error > 0. else 10.
                h_abs = h * (min(1., factor) if rejected else factor)
                break
            if not np.isfinite(error):
                raise RuntimeError('Nonfinite integration error')
            h_abs = h * max(.2, .9 * error ** (-.2))
            rejected = True

        # Match pyLCP: recoil updates the accepted state and the step cap.
        # Dense output still uses the pre-recoil RK stages.
        maximum_step = _apply_recoil(new, h, rates, states, velocity, generator)
        while next_sample < len(times) and times[next_sample] <= end:
            x = (times[next_sample] - time) / h
            for i in range(6):
                total = 0.
                for power in range(4):
                    coefficient = 0.
                    for stage in range(7):
                        coefficient += stages[stage, len(y)-6+i] * p[stage, power]
                    total += coefficient * x ** (power + 1)
                result[i, next_sample] = y[len(y)-6+i] + h * total
            next_sample += 1
        y, new = new, y
        f[:] = stages[6]
        time = end
    return result


@lru_cache(maxsize=1)
def _get_model(det, s, species, angle):
    return _force_profile.CompiledMolassesOBE(
        _ensemble.return_lasers(0., s, y_beam_angle_deg=angle),
        pylcp.constantMagneticField(np.zeros(3)), _ensemble.return_hamiltonian(2, det, species))


def _motion_parameters(model):
    key, = model.laserBeams.keys()
    gradients = np.array([beam.electric_field_gradient(np.zeros(3), 0.)
                          for beam in model.laserBeams[key].beam_vector])
    dipoles = np.ascontiguousarray(model.hamiltonian.d_q_bare[key].reshape(3, -1) @ model.U)
    gamma = model.hamiltonian.blocks[model.hamiltonian.laser_keys[key]].parameters['gamma']
    operators = model._operators
    return (model._wavevectors, model._amplitudes, gradients, dipoles, gamma,
            model.hamiltonian.mass, operators.data, operators.indices, operators.indptr)


def solve_trajectory(task, *, saturation_profile=None):
    """Integrate one atom with the same task and result format as pyLCP."""
    seed, tmax, count, det, s, species, initial_velocity, angle = task
    if saturation_profile is None:
        profile_times = profile_saturations = np.empty(0)
    else:
        # In the profile case the reference fields correspond to s = 1.
        profile_times, profile_saturations = saturation_profile
        s = 1.
    model = _get_model(det, s, species, angle)
    model.set_initial_rho_equally()
    rhs = (*_motion_parameters(model), profile_times, profile_saturations)
    y = np.concatenate((model.rho0, initial_velocity, np.zeros(3)))
    initial = RK45(lambda t, v: _motion_derivative(t, v, *rhs), 0., y, tmax)
    key, = model.decay_rates
    times = np.linspace(0, tmax, count)
    values = _integrate_motion(
        times, y, initial.f, initial.h_abs, RK45.A, RK45.B, RK45.C, RK45.E, RK45.P,
        model.decay_rates_truncated[key], model.decay_rho_indices[key],
        model.recoil_velocity[key], np.random.default_rng(seed), rhs)
    return SimpleNamespace(t=times, v=values[:3], r=values[3:])
