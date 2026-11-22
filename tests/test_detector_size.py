"""Configured detector geometry across pixel integration, moments and prior."""

from configparser import ConfigParser

import numpy as np
import pytest
from astropy import units as u

from ao_core.models._gaussian_prior import subtract_clip_moments
from ao_core.models.config import DetectorConfig
from ao_core.models.sensing import (
    DirectCentroid,
    PixelSpot,
    centered_measurement_noise,
    sample_centroid_errors,
)


def _detector(size):
    parser = ConfigParser()
    parser.read_dict(
        {
            "sensor_LO": {
                "FieldOfView": str(size),
                "PixelScale": "40",
                "SigmaRON": "0.5",
                "ThresholdWCoG": "0.5",
            }
        }
    )
    detector = DetectorConfig.low_order_from_ini(parser)
    return detector, int(detector.field_of_view.to_value(u.pix))


@pytest.mark.parametrize("size", [3, 4, 5, 7])
def test_configured_window_integrates_uniform_surface_brightness(size):
    config, pixels = _detector(size)
    image = np.full((40, 40), 0.8 / 40**2)
    spot = PixelSpot(
        image,
        5 * u.mas / u.pix,
        100 * u.photon,
        config.pixel_scale,
        detector_pixels=pixels,
    )
    offsets = np.array([[0, 0], [60, -35]])
    actual = spot.flux(offsets * u.mas).value
    coordinates = np.arange(size) - (size - 1) / 2
    expected = []
    for x, y in offsets:
        low_x = (coordinates - 0.5) * 40 - x
        low_y = (coordinates - 0.5) * 40 - y
        width = np.maximum(0, np.minimum(low_x + 40, 100) - np.maximum(low_x, -100))
        height = np.maximum(0, np.minimum(low_y + 40, 100) - np.maximum(low_y, -100))
        expected.append((np.outer(height, width) * (80 / 200**2)).ravel())
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        spot.derivative_flux(-0.3 * image).value, -0.3 * actual[:1], atol=1e-12
    )
    centroid = DirectCentroid(
        100 * u.photon, np.eye(2) * 40 * u.mas / u.pix, detector_pixels=pixels
    )
    moments = centroid.calculate(actual[:1] * u.photon, diagnostics=True)
    np.testing.assert_allclose(moments["mean"].value, 0, atol=1e-10)
    assert abs(moments["mass_error"].value[0]) < 1e-8


@pytest.mark.parametrize("size", [3, 4, 7])
def test_centroid_jacobian_and_sampled_covariance_use_configured_coordinates(size):
    config, pixels = _detector(size)
    axis = np.arange(size) - (size - 1) / 2
    x, y = np.meshgrid(axis, axis)
    flux = (20 + 0.6 * x - 0.4 * y).reshape(1, -1)
    detector = DirectCentroid(
        30 * u.photon, np.eye(2) * 40 * u.mas / u.pix, detector_pixels=pixels
    )
    moment = detector.calculate(flux * u.photon, jacobian=True, diagnostics=True)
    assert moment["jacobian"].shape == (1, size**2, 2)
    assert np.max(abs(moment["mass_error"].value)) < 1e-8
    step = 1e-3
    perturbed = np.repeat(flux, 2, axis=0)
    perturbed[:, 0] += np.array([-step, step])
    finite_difference = np.diff(
        detector.calculate(perturbed * u.photon)["mean"].value, axis=0
    )[0] / (2 * step)
    np.testing.assert_allclose(
        moment["jacobian"].value[0, 0], finite_difference, rtol=2e-6, atol=1e-8
    )
    error = sample_centroid_errors(
        np.random.default_rng(741 + size),
        flux,
        moment["mean"].value,
        detector.coordinates,
        detector.conversion,
        config.read_noise.value,
        config.threshold.value,
        65536,
    )
    expected = moment["covariance"].value[0]
    np.testing.assert_allclose(
        np.cov(error.T, bias=True),
        expected,
        rtol=0.04,
        atol=0.025 * np.max(np.diag(expected)),
    )


@pytest.mark.parametrize("size", [3, 4, 5, 7])
def test_configured_noise_prior_matches_independent_two_dimensional_pixel_sum(size):
    config, pixels = _detector(size)
    photons, ee, width, scale = 3000, 0.7, 100, 42
    actual, _ = centered_measurement_noise(
        [photons],
        [ee],
        [width],
        pixel_mas=40,
        angular_scale_mas=scale,
        read_noise=config.read_noise.value,
        threshold=config.threshold.value,
        detector_pixels=pixels,
    )
    fine_axis = (np.arange(204) - 101.5) * 10
    x, y = np.meshgrid(fine_axis, fine_axis)
    gaussian = np.exp(-(x**2 + y**2) / (2 * (width / 2.355) ** 2))
    gaussian *= photons * ee / gaussian.sum()
    first = (204 - 4 * size) // 2
    window = gaussian[first : first + 4 * size, first : first + 4 * size]
    frame = window.reshape(size, 4, size, 4).sum(axis=(1, 3))
    mean, variance = subtract_clip_moments(frame, 0.5, 0.5)
    coords = np.arange(size) - (size - 1) / 2
    xx, yy = np.meshgrid(coords, coords)
    mass = mean.sum()
    expected = (
        np.diag(
            [
                np.sum(variance * (xx - np.sum(mean * xx) / mass) ** 2),
                np.sum(variance * (yy - np.sum(mean * yy) / mass) ** 2),
            ]
        )
        * scale**2
        / mass**2
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert actual[0, 0] == pytest.approx(actual[1, 1], rel=1e-12)


@pytest.mark.parametrize("size", [0, -1, True, 3.5, "5"])
def test_invalid_detector_size_is_rejected_by_all_three_calculations(size):
    with pytest.raises(ValueError, match="detector_pixels"):
        PixelSpot(
            np.ones((8, 8)),
            5 * u.mas / u.pix,
            10 * u.photon,
            40 * u.mas / u.pix,
            detector_pixels=size,
        )
    with pytest.raises(ValueError, match="detector_pixels"):
        DirectCentroid(
            10 * u.photon, np.eye(2) * 40 * u.mas / u.pix, detector_pixels=size
        )
    with pytest.raises(ValueError, match="detector_pixels"):
        centered_measurement_noise(
            [10],
            [0.8],
            [100],
            pixel_mas=40,
            angular_scale_mas=40,
            read_noise=0.5,
            threshold=0.5,
            detector_pixels=size,
        )


def test_centroid_rejects_a_different_pixel_count():
    detector = DirectCentroid(
        10 * u.photon, np.eye(2) * 40 * u.mas / u.pix, detector_pixels=3
    )
    with pytest.raises(ValueError, match="batch-by-9"):
        detector.calculate(np.ones((1, 25)) * u.photon)
