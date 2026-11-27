"""D2 atomic parameters and SI laser settings for the rubidium-87 scripts."""

from functools import lru_cache
from math import isfinite, pi

import pylcp
from scipy.constants import c, hbar


@lru_cache(maxsize=None)
def d2_atom(species):
    return pylcp.atom(species)


def d2_parameters(species):
    """Return the SI mass, angular wave number, and decay rate."""
    atom = d2_atom(species)
    return atom.mass, 2*pi / atom.transition[1].lam, atom.state[2].gamma


def normalized_mass(species):
    mass_kg, wave_number, gamma = d2_parameters(species)
    return gamma * mass_kg / (hbar * wave_number**2)


RB87 = '87Rb'
# Vacuum wavelength of D2 F=2 to F'=3, using the shifts in Steck Figure 2.
RB87_CYCLING_WAVELENGTH_NM = 780.2460208864
# NIST 87Rb D2 polarization-gradient cooling: -6.9 linewidths and about
# 6 times the cycling-transition saturation intensity per beam.
# https://doi.org/10.1063/5.0120500
RB87_DEFAULT_DETUNING_NM = 8.5003e-5
RB87_DEFAULT_INTENSITY_W_M2 = 100.16


def rb87_laser_settings(detuning_nm, intensity_w_m2):
    """Convert laser minus resonance wavelength in nm and intensity in W/m²."""
    if not isfinite(detuning_nm):
        raise ValueError('Detuning in nm must be finite.')
    wavelength_m = RB87_CYCLING_WAVELENGTH_NM * 1e-9
    offset_m = detuning_nm * 1e-9
    laser_wavelength_m = wavelength_m + offset_m
    if laser_wavelength_m <= 0.:
        raise ValueError('The resulting laser wavelength must be positive.')
    if not isfinite(intensity_w_m2) or intensity_w_m2 < 0.:
        raise ValueError('Per-beam intensity in W/m² must be finite and nonnegative.')
    atom = d2_atom(RB87)
    # pylcp tabulates Isat in mW/cm². The cycling-transition value sets
    # the scale for the resolved Zeeman dipole strengths in the OBE.
    saturation_w_m2 = 10 * atom.transition[1].Isat
    # c/lambda_laser - c/lambda_resonance, without subtracting two optical frequencies.
    detuning_conversion = -2*pi*c / (atom.state[2].gamma * wavelength_m * laser_wavelength_m)
    intensity_conversion = 1 / saturation_w_m2
    delta = detuning_conversion * offset_m
    s = intensity_conversion * intensity_w_m2
    return delta, s


def add_rb87_laser_arguments(parser):
    parser.add_argument('--detuning-nm', type=float, default=RB87_DEFAULT_DETUNING_NM,
                        help="Laser minus D2 F=2 to F'=3 vacuum wavelength, in nm. "
                             "Positive means red detuning. Default: %(default)g nm.")
    parser.add_argument('--intensity-w-m2', type=float, default=RB87_DEFAULT_INTENSITY_W_M2,
                        help='Intensity of each of the six beams, in W/m². '
                             'Default: %(default)g W/m².')
