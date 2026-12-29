"""Shared quadrupole MOT fields, laser helicities, and initial cloud sampling."""

import numpy as np
import pylcp
from scipy.constants import hbar, physical_constants

from molasses_units import d2_atom, d2_parameters

ZERO_GRADIENTS = (0., 0., 0.)
BOHR_MAGNETON = physical_constants['Bohr magneton'][0]


def validate_gradients(gradients):
    """Validate signed dB_i/dr_i values in G/cm for a diagonal quadrupole."""
    gradients = np.asarray(gradients, dtype=float)
    if gradients.shape != (3,) or not np.isfinite(gradients).all():
        raise ValueError('Provide three finite MOT gradients in G/cm.')
    if abs(gradients.sum()) > 1e-10 * np.max(np.abs(gradients)):
        raise ValueError('The signed MOT gradients must sum to zero (div B = 0).')
    return tuple(gradients)


class LinearMOTField(pylcp.magField):
    """Linear field in pyLCP units, optionally evaluated at a fixed position."""

    def __init__(self, gradients, species, *, local_position=None):
        _, wave_number, gamma = d2_parameters(species)
        self.slopes = np.asarray(gradients) * (0.01 * BOHR_MAGNETON / (hbar * gamma * wave_number))
        self.gradient = np.diag(self.slopes)
        self.local_field = (None if local_position is None
                            else self.slopes * np.asarray(local_position))
        super().__init__(lambda R, t: self._field(R, t))

    def _field(self, position, time):
        if self.local_field is not None:
            return self.local_field
        return self.slopes.reshape((3,) + (1,) * (np.ndim(position) - 1)) * position

    def gradField(self, R=None, t=0):
        return self.gradient


def magnetic_field(gradients, species, *, local_position=None):
    if any(gradients):
        return LinearMOTField(gradients, species, local_position=local_position)
    return pylcp.constantMagneticField(np.zeros(3))


def lande_factors(lower_f, species, mot_enabled):
    if not mot_enabled:
        return 0., 1 / (lower_f + 1)
    atom = d2_atom(species)
    factors = []
    for f, state in ((lower_f, atom.state[0]), (lower_f + 1, atom.state[2])):
        f2 = f * (f + 1)
        electronic = (f2 + state.J * (state.J + 1) - atom.I * (atom.I + 1)) / (2 * f2)
        factors.append(electronic * state.gJ + (1 - electronic) * atom.gI)
    return factors


def mot_helicities(gradients, axis, axis_index):
    """Use the sign of the field slope projected onto the beam pair."""
    slope = np.dot(gradients, axis**2)
    return 1 if (slope or gradients[axis_index]) >= 0 else -1


def normalized_beam_waist(waist_mm, species):
    """Convert a common 1/e² intensity radius to dimensionless length k*w."""
    if waist_mm is None:
        return None
    if not np.isfinite(waist_mm) or waist_mm <= 0:
        raise ValueError('The Gaussian beam waist must be positive and finite in mm.')
    _, wave_number, _ = d2_parameters(species)
    return waist_mm * 1e-3 * wave_number


class CollimatedGaussianBeam(pylcp.gaussianBeam):
    """Gaussian transverse envelope with an analytic electric-field gradient."""

    def __init__(self, *, local_position=None, **kwargs):
        super().__init__(**kwargs)
        self.local_position = local_position

    def _transverse_position(self, R):
        position = np.asarray(R)
        axis = self.con_khat.reshape((3,) + (1,) * (position.ndim - 1))
        if self.local_position is not None:
            position = np.broadcast_to(np.asarray(self.local_position).reshape(axis.shape),
                                       position.shape)
        return position - axis * np.sum(axis * position, axis=0)

    def intensity(self, R=np.zeros(3), t=0.):
        transverse = self._transverse_position(R) / self.wb
        return self.s_max * np.exp(-2 * np.sum(transverse**2, axis=0))

    def electric_field_gradient(self, R, t):
        transverse = self._transverse_position(R)
        wavevector = self.con_kvec.reshape((3,) + (1,) * (transverse.ndim - 1))
        gradient_factor = -1j * wavevector - (2 * transverse / self.wb) / self.wb
        field = self.electric_field(R, float(t) if np.ndim(t) == 0 else t)
        return gradient_factor[:, None, ...] * field[None, ...]


def laser_collection(beams, beam_waist_mm, species, *, local_position=None):
    waist = normalized_beam_waist(beam_waist_mm, species)
    if waist is None:
        return pylcp.laserBeams(beams, beam_type=pylcp.infinitePlaneWaveBeam)
    gaussian_beams = [{**beam, 'wb': waist, 'local_position': local_position} for beam in beams]
    return pylcp.laserBeams(gaussian_beams, beam_type=CollimatedGaussianBeam)


def sphere_positions(radius_mm, species, rng, count=1):
    """Sample uniformly by volume and return dimensionless positions k*r."""
    if not np.isfinite(radius_mm) or radius_mm < 0:
        raise ValueError('The initial radius in mm must be finite and nonnegative.')
    if radius_mm == 0:
        return np.zeros((count, 3))
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    _, wave_number, _ = d2_parameters(species)
    radii = (radius_mm * 1e-3 * wave_number) * np.cbrt(rng.random(count))
    return directions * radii[:, None]


def add_mot_arguments(parser, *, add_seed=False, force_profile=False):
    parser.add_argument('--mot-gradients-g-cm', type=float, nargs=3, metavar=('GX', 'GY', 'GZ'),
                        default=ZERO_GRADIENTS,
                        help='Signed Cartesian MOT gradients in G/cm, with GX + GY + GZ = 0.')
    parser.add_argument('--initial-radius-mm', type=float, default=0.,
                        help=('Radius in mm for a uniform cloud centered at zero.'
                              if not force_profile else
                              'Radius in mm for sampling one shared force-profile position.'))
    parser.add_argument('--beam-waist-mm', type=float,
                        help='Common Gaussian 1/e² intensity radius in mm. Default: plane waves.')
    if add_seed:
        parser.add_argument('--seed', type=int)


def mot_options(args):
    return dict(mot_gradients_g_cm=args.mot_gradients_g_cm,
                initial_radius_mm=args.initial_radius_mm, beam_waist_mm=args.beam_waist_mm)


def force_profile_position(position, radius_mm, species, seed):
    """Select a single position shared by all velocities in a force scan."""
    position = np.asarray(position, dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError('The force-profile position must have three finite coordinates.')
    if radius_mm and position.any():
        raise ValueError('Choose either a fixed force-profile position or an initial radius.')
    sampled, = sphere_positions(radius_mm, species, np.random.default_rng(seed))
    return sampled if radius_mm else position


def save_figure(fig, svg_path):
    """Save the vector and raster versions of a generated plot."""
    fig.savefig(svg_path)
    fig.savefig(svg_path.with_suffix('.png'), dpi=150)
