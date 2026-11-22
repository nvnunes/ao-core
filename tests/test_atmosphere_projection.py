"""Nominal-to-observing atmospheric projection with physical input conventions."""

import numpy as np
import pytest
from astropy import units as u

from ao_core.models.atmosphere import project_atmosphere
from ao_core.models.config import AtmosphereConfig


def _profile(**overrides):
    values = {
        "reference_wavelength": 500 * u.nm,
        "fried_parameter": 0.2 * u.m,
        "layer_heights": [0, 5000] * u.m,
        "layer_weights": [0.5, 0.5] * u.one,
        "wind_speeds": [8, 12] * u.m / u.s,
        "wind_directions": [15, 90] * u.deg,
    }
    values.update(overrides)
    return AtmosphereConfig(**values)


def test_projection_scales_height_and_fried_parameter_once_without_altering_winds():
    nominal = _profile()
    projected, airmass = project_atmosphere(nominal, 60 * u.deg)
    assert airmass == pytest.approx(2)
    np.testing.assert_allclose(projected.layer_heights.value, [0, 10000])
    assert projected.fried_parameter.to_value(u.m) == pytest.approx(0.2 * 2 ** (-0.6))
    np.testing.assert_array_equal(projected.wind_speeds, nominal.wind_speeds)
    np.testing.assert_array_equal(projected.wind_directions, nominal.wind_directions)
    np.testing.assert_array_equal(nominal.layer_heights.value, [0, 5000])
    assert nominal.fried_parameter.to_value(u.m) == 0.2
    zenith, mass = project_atmosphere(nominal, None)
    assert mass == 1
    np.testing.assert_array_equal(zenith.layer_heights, nominal.layer_heights)


def test_seeing_defines_fried_parameter_at_its_reference_wavelength():
    profile = _profile(seeing=0.6 * u.arcsec)
    projected, _ = project_atmosphere(profile, 0 * u.deg)
    assert projected.fried_parameter.to_value(u.m) == pytest.approx(
        0.976 * 500e-9 / (0.6 * u.arcsec.to(u.rad))
    )


@pytest.mark.parametrize(
    "angle", [90 * u.deg, -1 * u.deg, [10, 20] * u.deg, np.nan * u.deg]
)
def test_projection_rejects_invalid_observing_angle(angle):
    with pytest.raises(ValueError, match="angle"):
        project_atmosphere(_profile(), angle)


def test_projection_requires_angular_quantity():
    with pytest.raises(TypeError, match="angular quantity"):
        project_atmosphere(_profile(), 30)
