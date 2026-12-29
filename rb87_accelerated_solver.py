"""Compiled trajectory worker for 3D optical molasses and linear MOT fields."""

import importlib.util
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numba import njit
from scipy.integrate import RK45
from scipy.sparse import vstack
import molasses_ensemble as _ensemble
from molasses_force_profile import CompiledMolassesOBE, _density_rhs
from molasses_mot import ZERO_GRADIENTS, magnetic_field, normalized_beam_waist


def _load_project_module(name, filename):
    path = Path(__file__).resolve().with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@njit
def _motion_derivative(t, y, wavevectors, amplitudes, gradients, dipoles, gamma, mass,
                       data, indices, indptr, magnetic_slopes, magnetic_data, magnetic_indices,
                       magnetic_indptr, magnetic_moments, inverse_waist_squared, profile_times,
                       profile_saturations):
    """Evaluate the density, velocity, and position derivatives."""
    r, rho = y[-3:], y[:-6]
    dy = np.empty_like(y)
    field_scale = 1.
    if profile_times.size:
        field_scale = np.sqrt(np.interp(t, profile_times, profile_saturations))
    beam_amplitudes = amplitudes
    transverse = np.empty((0, 3))
    if inverse_waist_squared:
        transverse = np.empty_like(wavevectors)
        beam_amplitudes = np.empty_like(amplitudes)
        for beam in range(len(wavevectors)):
            axis = wavevectors[beam]
            offset = r - axis * np.dot(axis, r) / np.dot(axis, axis)
            transverse[beam] = offset
            envelope = np.exp(-np.dot(offset, offset) * inverse_waist_squared)
            beam_amplitudes[beam] = amplitudes[beam] * envelope
    density_amplitudes = field_scale * beam_amplitudes if profile_times.size else beam_amplitudes
    dy[:-6] = _density_rhs(r, rho, wavevectors, density_amplitudes, data, indices, indptr)
    for axis in range(magnetic_slopes.size):
        field = magnetic_slopes[axis] * r[axis]
        if abs(field) > 1e-10:
            for index in range(len(rho)):
                row = axis * len(rho) + index
                value = 0.
                for entry in range(magnetic_indptr[row], magnetic_indptr[row + 1]):
                    value += magnetic_data[entry] * rho[magnetic_indices[entry]]
                dy[index] -= field * value
    gradient = np.zeros((3, 3), dtype=np.complex128)
    for beam in range(len(wavevectors)):
        phase = 0.
        for j in range(3):
            phase -= wavevectors[beam, j] * r[j]
        factor = np.exp(1j * phase)
        for j in range(3):
            for q in range(3):
                if inverse_waist_squared:
                    slope = -1j * wavevectors[beam, j] - 2 * transverse[beam, j] * inverse_waist_squared
                    gradient[j, q] += slope * beam_amplitudes[beam, q] * factor
                else:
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
    for axis in range(magnetic_slopes.size):
        moment = 0.
        for index in range(len(rho)):
            moment += magnetic_moments[axis, index] * rho[index]
        dy[-6 + axis] += magnetic_slopes[axis] * moment / mass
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
def _get_model(det, s, species, angle, gradients):
    return CompiledMolassesOBE(
        _ensemble.return_lasers(0., s, y_beam_angle_deg=angle, mot_gradients_g_cm=gradients),
        magnetic_field(gradients, species),
        _ensemble.return_hamiltonian(2, det, species, mot_enabled=any(gradients)))


def _motion_parameters(model, mot_enabled):
    key, = model.laserBeams.keys()
    gradients = np.array([beam.electric_field_gradient(np.zeros(3), 0.)
                          for beam in model.laserBeams[key].beam_vector])
    dipoles = np.ascontiguousarray(model.hamiltonian.d_q_bare[key].reshape(3, -1) @ model.U)
    gamma = model.hamiltonian.blocks[model.hamiltonian.laser_keys[key]].parameters['gamma']
    operators = model._operators
    if mot_enabled:
        magnetic = vstack(model.ev_mat['B'], format='csr')
        slopes = model.magField.slopes
        moments = np.ascontiguousarray((model.hamiltonian.mu.reshape(3, -1) @ model.U).real)
        magnetic_parameters = (slopes, magnetic.data, magnetic.indices, magnetic.indptr, moments)
    else:
        magnetic_parameters = (np.empty(0), np.empty(0), np.empty(0, dtype=np.int32),
                               np.empty(0, dtype=np.int32), np.empty((0, 0)))
    return (model._wavevectors, model._amplitudes, gradients, dipoles, gamma,
            model.hamiltonian.mass, operators.data, operators.indices, operators.indptr,
            *magnetic_parameters)


def solve_trajectory(task, *, saturation_profile=None):
    """Integrate one atom with the same task and result format as pyLCP."""
    seed, tmax, count, det, s, species, initial_velocity, angle, *setup = task
    initial_position, gradients, *beam_options = setup or (np.zeros(3), ZERO_GRADIENTS)
    waist_mm, = beam_options or (None,)
    waist = normalized_beam_waist(waist_mm, species)
    if saturation_profile is None:
        profile_times = profile_saturations = np.empty(0)
    else:
        # In the profile case the reference fields correspond to s = 1.
        profile_times, profile_saturations = saturation_profile
        s = 1.
    model = _get_model(det, s, species, angle, gradients)
    model.set_initial_rho_equally()
    inverse_waist_squared = 0. if waist is None else (1 / waist)**2
    rhs = (*_motion_parameters(model, any(gradients)), inverse_waist_squared,
           profile_times, profile_saturations)
    y = np.concatenate((model.rho0, initial_velocity, initial_position))
    initial = RK45(lambda t, v: _motion_derivative(t, v, *rhs), 0., y, tmax)
    key, = model.decay_rates
    times = np.linspace(0, tmax, count)
    values = _integrate_motion(
        times, y, initial.f, initial.h_abs, RK45.A, RK45.B, RK45.C, RK45.E, RK45.P,
        model.decay_rates_truncated[key], model.decay_rho_indices[key],
        model.recoil_velocity[key], np.random.default_rng(seed), rhs)
    return SimpleNamespace(t=times, v=values[:3], r=values[3:])
