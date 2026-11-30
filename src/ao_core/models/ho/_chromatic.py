"""Phase errors from a difference between guide and science wavelengths."""

import numpy as np
from astropy import units as u

from ..atmosphere import von_karman_spectrum
from ._reconstruction import piston_filter

# Mathar (2007), Table I, arranged by the terms of Eq. 7. Wavenumber is cm⁻¹.
_MATHAR = np.array(
    [
        [2.00192e-4, 1.13474e-10, -4.24595e-15, 1.00957e-17, -2.93315e-21, 3.07228e-25],
        [5.88625e-2, -3.85766e-8, 8.88019e-11, -5.67650e-14, 1.66615e-17, -1.74845e-21],
        [-3.01513, 4.06167e-4, -5.14544e-7, 3.43161e-10, -1.01189e-13, 1.06749e-17],
        [
            -1.03945e-8,
            1.36858e-12,
            -1.71039e-15,
            1.12908e-18,
            -3.29925e-22,
            3.44747e-26,
        ],
        [
            5.73256e-13,
            1.86367e-17,
            -2.28150e-20,
            1.50947e-23,
            -4.41214e-27,
            4.61209e-31,
        ],
        [2.67085e-9, 1.35941e-15, 1.35295e-19, 8.18218e-24, -2.22957e-27, 2.49964e-31],
        [
            6.09186e-18,
            5.19024e-24,
            -4.19477e-28,
            4.34120e-31,
            -1.22445e-34,
            1.34816e-38,
        ],
        [4.97859e-5, -6.61752e-9, 8.32034e-12, -5.51793e-15, 1.61899e-18, -1.69901e-22],
        [7.79176e-7, 3.96499e-13, 3.95114e-17, 2.33587e-21, -6.36441e-25, 7.16868e-29],
        [
            -2.06567e-16,
            1.06141e-21,
            -1.49982e-24,
            9.84046e-28,
            -2.88266e-31,
            2.99105e-35,
        ],
    ]
)


def _ciddor_compressibility(temperature_k, pressure_pa, water_mole_fraction):
    """Evaluate Ciddor Eq. (12) using the Appendix A coefficients."""
    temperature_c = temperature_k - 273.15
    pressure_over_temperature = pressure_pa / temperature_k
    x = water_mole_fraction
    return (
        1
        - pressure_over_temperature
        * (
            1.58123e-6
            - 2.9331e-8 * temperature_c
            + 1.1043e-10 * temperature_c**2
            + (5.707e-6 - 2.051e-8 * temperature_c) * x
            + (1.9898e-4 - 2.376e-6 * temperature_c) * x**2
        )
        + pressure_over_temperature**2 * (1.83e-11 - 0.765e-8 * x**2)
    )


def refractivity(
    wavelength, *, temperature_k, pressure_pa, relative_humidity, ciddor_compressibility
):
    """Return n - 1 at a vacuum wavelength in metres and fractional humidity.

    From 0.3 µm to below 1.3 µm, use Ciddor (1996), Eqs. (1) and (3)
    for standard dry air and water vapor, and Section 3 and Appendix A
    for the humidity terms. Combine the components with Eq. (5), using
    densities from Eq. (4) and compressibility from Eq. (12). Set
    `ciddor_compressibility=False` to use Z = 1 for each density ratio.
    https://doi.org/10.1364/AO.35.001566

    From 1.3 to 2.5 µm, use Mathar (2007), Eqs. (6) and (7) with the
    corrected coefficients in Table I. https://arxiv.org/abs/physics/0610256v2
    """
    wavelength_um = wavelength * 1e6
    if 0.3 <= wavelength_um < 1.3:
        # Ciddor Eqs. (1) and (3), with sigma in inverse micrometres.
        sigma_squared = wavelength_um**-2
        standard_dry_air = (
            5792105 / (238.0185 - sigma_squared) + 167917 / (57.362 - sigma_squared)
        ) * 1e-8
        standard_water_vapor = (
            1.022
            * (
                295.235
                + sigma_squared
                * (2.6422 + sigma_squared * (-0.032380 + 0.004028 * sigma_squared))
            )
            * 1e-8
        )

        # Ciddor Section 3 and Appendix A, with the vapor pressure in Pa.
        saturation_pressure = np.exp(
            1.2378847e-5 * temperature_k**2
            - 0.019121316 * temperature_k
            + 33.93711047
            - 6343.1645 / temperature_k
        )
        enhancement = (
            1.00062 + 3.14e-8 * pressure_pa + 5.6e-7 * (temperature_k - 273.15) ** 2
        )
        enhanced_vapor_pressure = enhancement * relative_humidity * saturation_pressure
        water_mole_fraction = enhanced_vapor_pressure / pressure_pa

        # Ciddor Eqs. (4) and (5), with each density divided by its reference.
        dry_air = (
            standard_dry_air
            * (1 - water_mole_fraction)
            * (pressure_pa / 101325)
            * (288.15 / temperature_k)
        )
        water_vapor = (
            standard_water_vapor
            * (enhanced_vapor_pressure / 1333)
            * (293.15 / temperature_k)
        )
        if ciddor_compressibility:
            moist_z = _ciddor_compressibility(
                temperature_k, pressure_pa, water_mole_fraction
            )
            dry_air *= _ciddor_compressibility(288.15, 101325.0, 0.0) / moist_z
            water_vapor *= _ciddor_compressibility(293.15, 1333.0, 1.0) / moist_z
        return dry_air + water_vapor

    if 1.3 <= wavelength_um <= 2.5:
        # Mathar Eq. (7), in the order of the terms in the paper.
        delta_inv_t = 1 / temperature_k - 1 / 290.65
        delta_p = pressure_pa - 75000
        delta_h = 100 * relative_humidity - 10
        state_terms = np.array(
            [
                1,
                delta_inv_t,
                delta_inv_t * delta_inv_t,
                delta_h,
                delta_h * delta_h,
                delta_p,
                delta_p * delta_p,
                delta_inv_t * delta_h,
                delta_inv_t * delta_p,
                delta_h * delta_p,
            ]
        )
        coefficients = state_terms @ _MATHAR
        # Mathar Eq. (6), with the Table I wavenumber origin in cm⁻¹.
        delta_wavenumber = 1e4 / wavelength_um - 1e4 / 2.25
        return np.polynomial.polynomial.polyval(delta_wavenumber, coefficients)
    raise ValueError("HO refractivity requires wavelengths between 0.3 and 2.5 µm")


def refraction_power(fx, fy, separation):
    """Power ratio for the difference of one phase mode and its translation."""
    return 4 * np.sin(np.pi * (fx * separation[0] + fy * separation[1])) ** 2


def chromatic_power(
    grid,
    layers,
    optical_side,
    cutoff,
    refractivity_difference,
    fractional_difference,
    zenith,
    azimuth,
):
    """Return differential refraction and correction chromatism in phase per bin.

    See the derivations of the chromatic correction and
    differential-refraction terms. [Jolissaint & Kendrew (2010)](https://doi.org/10.1051/ao4elt/201005021)
    """
    side = int(2 * cutoff / grid.spacing)
    if side < 1 or side > optical_side:
        raise ValueError("The AO correction bandwidth exceeds the optical grid")
    # The reference embeds its own centred auxiliary square on the native grid.
    shift = (optical_side - side + 1) // 2
    band = slice(shift, shift + side)
    result = np.zeros((2, optical_side, optical_side))
    if refractivity_difference == 0:
        return result
    modes = (np.arange(side) - side // 2) * grid.spacing
    fx, fy = np.meshgrid(modes, modes, indexing="ij")
    radial = np.hypot(fx, fy)
    power = von_karman_spectrum(fx, fy, grid.fried, grid.outer_scale) * grid.spacing**2
    power *= piston_filter(grid.diameter, radial)
    direction = np.array([np.cos(azimuth), np.sin(azimuth)])
    shift_angle = np.tan(refractivity_difference * np.tan(zenith))
    refraction = sum(
        layer.weight
        * refraction_power(
            fx, fy, direction * shift_angle * layer.height / layer.cone_scale
        )
        for layer in layers
    )
    result[0, band, band] = power * refraction * (radial < cutoff)
    result[1, band, band] = power * fractional_difference**2
    return result


class ChromaticPhaseModel:
    """Prepare refractivity and evaluate wavelength-dependent HO phase errors."""

    def __init__(self, config, wavelength):
        """Resolve the guide and science refractive indices for a science wavelength in metres."""
        zenith = config.telescope.zenith_angle
        zenith = 0.0 if zenith is None else zenith.to_value(u.rad)
        guide = config.high_order_sources.wavelengths[0].to_value(u.m)
        refractivity_difference = fractional_difference = 0.0
        if guide != wavelength:
            air_conditions = {
                "temperature_k": config.air_temperature.to_value(u.K),
                "pressure_pa": config.air_pressure.to_value(u.Pa),
                "relative_humidity": config.relative_humidity.to_value(u.one),
                "ciddor_compressibility": config.ciddor_compressibility,
            }
            guide_index = refractivity(guide, **air_conditions)
            refractivity_difference = (
                refractivity(wavelength, **air_conditions) - guide_index
            )
            fractional_difference = refractivity_difference / guide_index
        self._zenith = zenith
        self._difference = refractivity_difference
        self._fraction = fractional_difference

    def power(self, grid, layers, optical_side, cutoff, azimuth):
        """Return differential refraction and correction chromatism by frequency bin.

        The result has shape `(2, optical_side, optical_side)`, with
        differential refraction first. The spatial cutoff is in cycles per
        metre and the field azimuth is in radians.
        """
        return chromatic_power(
            grid,
            layers,
            optical_side,
            cutoff,
            self._difference,
            self._fraction,
            self._zenith,
            azimuth,
        )
