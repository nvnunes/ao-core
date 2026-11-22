"""Layer spectra and frozen-flow translations at the supplied phase wavelength."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from astropy import units as u
from scipy.special import gamma, kv

from .config import AtmosphereConfig

__all__ = [
    "frozen_flow_frequency",
    "project_atmosphere",
    "von_karman_spectrum",
]

VK_COEFFICIENT = 0.022895587108555225
_KOLMOGOROV_INDEX = 5 / 6


def project_atmosphere(
    atmosphere: AtmosphereConfig, angle: u.Quantity | None
) -> tuple[AtmosphereConfig, float]:
    """Project a zenith profile to one observing angle and return its airmass.

    Heights scale by sec(angle), and the Fried parameter by sec(angle)**(-3/5).
    Seeing, when supplied, defines the zenith Fried parameter at the configured
    reference wavelength. Winds retain their configured transverse directions
    and speeds. Apply this operation once to a nominal profile; it does not
    infer whether an input profile has already been projected. None means
    zenith. The returned immutable profile is independent of the input.

    Args:
        atmosphere: Nominal zenith atmosphere with layer heights and either
            a Fried parameter or seeing, at its reference wavelength.
        angle: Scalar angular quantity in [0,90) degrees, or None for zenith.

    Returns:
        Projected atmosphere and dimensionless scalar airmass.

    Raises:
        TypeError: If inputs are not the declared physical records/quantities.
        ValueError: If required atmosphere fields or the observing angle are invalid.

    See Eq. (1) for the seeing conversion. [Martinez et al. (2010)](https://arxiv.org/pdf/1003.4593)
    """
    if not isinstance(atmosphere, AtmosphereConfig):
        raise TypeError("atmosphere must be an AtmosphereConfig")
    if angle is not None:
        if not isinstance(angle, u.Quantity):
            raise TypeError("angle must be an angular quantity")
        radians = np.asarray(angle.to_value(u.rad))
        if radians.ndim or not np.isfinite(radians) or not 0 <= radians < np.pi / 2:
            raise ValueError("angle must be scalar and in [0,90) degrees")
    if atmosphere.reference_wavelength is None or atmosphere.layer_heights is None:
        raise ValueError("Atmosphere requires reference_wavelength and layer_heights")
    fried = atmosphere.fried_parameter
    if atmosphere.seeing is not None:
        fried = (
            0.976 * atmosphere.reference_wavelength / atmosphere.seeing.to_value(u.rad)
        )
    if fried is None:
        raise ValueError("Atmosphere requires Seeing or a Fried parameter")
    airmass = 1.0 if angle is None else 1 / np.cos(angle.to_value(u.rad))
    return replace(
        atmosphere,
        fried_parameter=fried * airmass ** (-3 / 5),
        layer_heights=atmosphere.layer_heights * airmass,
    ), airmass


def von_karman_spectrum(
    fx: np.ndarray, fy: np.ndarray, fried_parameter_m: float, outer_scale_m: float
) -> np.ndarray:
    """Return the reference phase spectrum in rad squared per Fourier area.

    Spatial frequencies are cycles per metre. The Fried parameter is specified
    at the wavelength used for the phase. Multiply by each layer's weight
    and by the area of its Fourier quadrature cell when forming covariance.

    See Eq. (19) for the cycles-per-metre convention and spectrum
    normalization. [Plantet et al. (2022)](https://arxiv.org/pdf/2209.00931)
    """
    return (
        VK_COEFFICIENT
        * fried_parameter_m ** (-5 / 3)
        * (fx**2 + fy**2 + outer_scale_m**-2) ** (-11 / 6)
    )


def frozen_flow_frequency(
    fx: np.ndarray, fy: np.ndarray, speed_m_per_s: float, direction_rad: float
) -> np.ndarray:
    """Project a translating layer onto Fourier frequencies in cycles per second.

    See Eqs. (30)–(32) for the signed frequency mapping. [Plantet et al. (2022)](https://arxiv.org/pdf/2209.00931)
    """
    return -speed_m_per_s * (np.cos(direction_rad) * fx + np.sin(direction_rad) * fy)


def von_karman_correlation(
    distance_m: np.ndarray, inverse_outer_scale: float
) -> np.ndarray:
    """Evaluate the unit-variance von Kármán phase correlation.

    See the von Kármán phase covariance for the Bessel-function form.
    [Assémat et al. (2006)](https://doi.org/10.1364/OE.14.000988)
    """
    nu = _KOLMOGOROV_INDEX
    z = 2 * np.pi * inverse_outer_scale * distance_m
    correlation = np.ones_like(z)
    positive = z > 0
    sample = z[positive]
    correlation[positive] = 2 ** (1 - nu) / gamma(nu) * sample**nu * kv(nu, sample)
    return correlation


def von_karman_variance(fried_parameter_m: float, inverse_outer_scale: float) -> float:
    """Return unprojected phase variance in rad squared at the reference wavelength."""
    nu = _KOLMOGOROV_INDEX
    return float(
        np.pi
        * VK_COEFFICIENT
        * fried_parameter_m ** (-5 / 3)
        * inverse_outer_scale ** (-2 * nu)
        / nu
    )
