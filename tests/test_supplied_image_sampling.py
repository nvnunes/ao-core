"""Physical image sampling for modal responses, independent of native files."""

import numpy as np
import pytest
from astropy import units as u
from scipy.fft import fftfreq
from scipy.special import ndtr

from ao_core.models.optics import SuppliedImageModalResponse
from ao_core.models.sensing import PixelSpot


def optics():
    return SuppliedImageModalResponse(
        np.ones((16, 16)),
        np.zeros((16, 16, 2)),
        fft_size=128,
        field_crop=20,
        detector_side=5,
        phase_per_unit_rad=1,
    )


@pytest.mark.parametrize(
    "shape,pixel",
    [((121, 121), 0.8), ((101, 101), 1.15), ((80, 91), 1.7), ((200, 200), 1.0)],
)
def test_sampled_translation_response_matches_integrated_gaussian(shape, pixel):
    response = optics()
    sigma = 8.0
    edges = [(np.arange(n + 1) - n / 2) * pixel for n in shape]
    image = np.outer(*(np.diff(ndtr(e / sigma)) for e in edges)) * 0.7
    original = image.copy()
    fx, fy = np.meshgrid(fftfreq(response.nfft), fftfreq(response.nfft))
    kernels = -2j * np.pi * np.stack([fx, fy])
    kernels[:, response.nfft // 2, :] = 0
    kernels[:, :, response.nfft // 2] = 0
    derivatives = response.image_derivatives(
        image,
        kernels,
        pixel_scale=pixel * u.mas / u.pix,
        optical_pixel_scale=1 * u.mas / u.pix,
    )
    spot = PixelSpot(image, pixel * u.mas / u.pix, 1 * u.photon, 4 * u.mas / u.pix)
    actual = np.stack([spot.derivative_flux(d).value[0] for d in derivatives])
    bounds = (np.arange(6) - 2.5) * 4
    probability = np.diff(ndtr(bounds / sigma))
    density = np.exp(-0.5 * (bounds / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    gradient = -np.diff(density)
    expected = 0.7 * np.stack(
        [
            np.outer(probability, gradient).ravel(),
            np.outer(gradient, probability).ravel(),
        ]
    )
    # The analytic integral also bounds the finite-pixel interpolation error.
    np.testing.assert_allclose(actual, expected, rtol=5e-4, atol=2e-8)
    np.testing.assert_array_equal(image, original)
    np.testing.assert_allclose(derivatives.sum(axis=(-2, -1)), 0, atol=1e-10)


def test_matched_grid_preserves_the_existing_integrated_response():
    axis = np.arange(16) - 7.5
    x, y = np.meshgrid(axis, axis)
    pupil = (x * x + y * y < 7**2).astype(float)
    response = SuppliedImageModalResponse(
        pupil,
        np.stack([x * (x * x + y * y - 25), y * (x * x + y * y - 25)], axis=-1),
        fft_size=128,
        field_crop=20,
        detector_side=5,
        phase_per_unit_rad=0.01,
    )
    axis = np.arange(128) - 63.5
    image = np.exp(-(axis[:, None] ** 2 + axis[None, :] ** 2) / 128)
    image *= 0.6 / image.sum()
    kernels = response.kernel_otfs()
    expected_flux, expected_derivative = response.psf_derivatives(image, kernels)
    derivatives = response.image_derivatives(
        image,
        kernels,
        pixel_scale=1 * u.mas / u.pix,
        optical_pixel_scale=1 * u.mas / u.pix,
    )
    spot = PixelSpot(image, 1 * u.mas / u.pix, 1 * u.photon, 4 * u.mas / u.pix)
    np.testing.assert_allclose(
        spot.flux([[0, 0]] * u.mas).value[0], expected_flux, atol=1e-15
    )
    actual = np.stack([spot.derivative_flux(d).value[0] for d in derivatives], axis=-1)
    np.testing.assert_allclose(actual, expected_derivative, rtol=1e-12, atol=1e-16)


@pytest.mark.parametrize("pixel", [-1, 0, np.nan])
def test_invalid_sampling_is_rejected(pixel):
    response = optics()
    with pytest.raises(ValueError):
        response.image_derivatives(
            np.ones((5, 5)),
            response.kernel_otfs(),
            pixel_scale=pixel * u.mas / u.pix,
            optical_pixel_scale=1 * u.mas / u.pix,
        )


@pytest.mark.parametrize("crop", [17.3, 20.7, 21.0])
def test_fractional_detector_boundaries_integrate_constant_and_signed_images(crop):
    response = SuppliedImageModalResponse(
        np.ones((16, 16)),
        np.zeros((16, 16, 1)),
        fft_size=128,
        field_crop=crop,
        detector_side=5,
        phase_per_unit_rad=1,
    )
    block = crop / 5
    np.testing.assert_allclose(response.bin(np.ones((128, 128))), block**2, rtol=1e-12)
    x = np.arange(128) - 63.5
    signed = np.broadcast_to(x, (128, 128))
    expected = np.tile((np.arange(5) - 2) * block**3, 5)
    np.testing.assert_allclose(response.bin(signed), expected, rtol=1e-12, atol=1e-10)
    spot = PixelSpot(
        np.ones((128, 128)), 1 * u.mas / u.pix, 1 * u.photon, block * u.mas / u.pix
    )
    np.testing.assert_allclose(
        response.bin(signed), spot.derivative_flux(signed).value[0], atol=1e-10
    )


def test_quadratic_tilt_uses_curvature_of_the_supplied_mean():
    from types import SimpleNamespace

    from scipy.ndimage import fourier_shift

    from ao_core.models._reference_psf import mean_psf_tilt_hessian
    from ao_core.models.pupil import ARCSEC
    from ao_core.models.uncertainty import MeanPsf

    axis = np.arange(31) - 15
    xx, yy = np.meshgrid(axis, axis)
    image = np.exp(-(xx**2 + yy**2) / 18)
    reference = MeanPsf(image=image / image.sum(), pixel_scale=10 * u.mas / u.pix)
    positions = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])
    pupil = SimpleNamespace(coordinates=positions, basis=positions.T)
    responses = np.zeros((1, *image.shape))
    responses[0, 15, 15] = 1
    wavelength = 2.2e-6
    actual = mean_psf_tilt_hessian(reference, responses, pupil, wavelength)[0]

    step = 1e-3
    padded = np.pad(reference.image, 15)
    spectrum = np.fft.fft2(padded)
    shift = step * wavelength / (2 * np.pi * ARCSEC / 1000 * 10)

    def peak(x, y):
        return np.fft.ifft2(fourier_shift(spectrum, (y, x))).real[30, 30]

    diagonal = (peak(shift, 0) + peak(-shift, 0) - 2 * peak(0, 0)) / step**2
    cross = (peak(shift, shift) - peak(shift, -shift)
             - peak(-shift, shift) + peak(-shift, -shift)) / (4 * step**2)
    np.testing.assert_allclose(
        actual, [[diagonal, cross], [cross, diagonal]], atol=2e-10, rtol=2e-6
    )
