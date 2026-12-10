"""Check numerical agreement and fallback for the Fourier blur dispatch."""

import numpy as np
import pytest
from astropy import units as u

from ao_core.dispatch import Backend, Precision
from ao_core.models._full_psf import _centroid_noise_otf
from ao_core.models.lo import (
    CentroidErrorFourierTable,
    FourierCentroidErrorDistribution,
)


@pytest.fixture
def distribution():
    errors = np.array([[1.5, 0.5], [-0.5, 1.5], [-1.0, -2.0], [0.1, 0.8]]) * u.mas
    tables = (
        CentroidErrorFourierTable.from_samples(
            errors, fft_side=64, frequency_band=0.14 / u.mas,
        ),
        CentroidErrorFourierTable.from_samples(
            errors[:, ::-1], fft_side=96, frequency_band=0.16 / u.mas,
        ),
    )
    return FourierCentroidErrorDistribution(
        tables=tables,
        responses=np.array([
            [[[0.6, -0.2], [0.4, 0.7]], [[-0.15, 0.1], [0.0, 0.2]]],
            [[[0.4, 0.0], [-0.2, -0.5]], [[0.2, 0.1], [0.05, 0.2]]],
        ]),
        noiseless_covariance=np.zeros((1, 2, 2)) * u.mas**2,
        noise_covariance=np.eye(2) * u.mas**2,
    )


def test_fourier_blur_cpu_fallback(distribution, monkeypatch):
    monkeypatch.setattr("ao_core.dispatch._backend_available", lambda backend: backend != Backend.MPS)
    expected = distribution.noise_otf(side=32, pixel_scale=4 * u.mas)
    actual = _centroid_noise_otf(distribution, 4 * u.mas, 32, backend=Backend.MPS, precision=Precision.F32)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("side", [31, 32])
def test_fourier_blur_metal(distribution, side, monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        pytest.skip("Metal shader execution is unavailable")

    expected = distribution.noise_otf(side=side, pixel_scale=4 * u.mas)

    def reject_cpu(*args, **kwargs):
        pytest.fail("The Fourier blur fell back to CPU")

    monkeypatch.setattr(FourierCentroidErrorDistribution, "noise_otf", reject_cpu)
    actual = _centroid_noise_otf(distribution, 4 * u.mas, side, backend=Backend.MPS, precision=Precision.F32)
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)

    with pytest.raises(ValueError, match="frequency query exceeds the table band"):
        _centroid_noise_otf(distribution, 0.5 * u.mas, side, backend=Backend.MPS, precision=Precision.F32)
