"""Compose supplied high-order PSFs with angular image displacement."""

from __future__ import annotations

import numpy as np
from astropy import units as u

from ._units import _quantity
from .lo import (
    FourierCentroidErrorDistribution,
    LowOrderDistribution,
    SampledCentroidErrorDistribution,
)
from .optics import (
    apply_finite_fov_otfs,
    covariance_matched_displacement_otfs,
    image_plane_gaussian_otf,
)


class FullPsfModel:
    """Combine high-order images and a low-order blur on the supplied grid."""

    @staticmethod
    def apply_blur(
        *,
        ho_psfs: np.ndarray,
        pixel_scale: u.Quantity,
        displacement_distribution: (
            LowOrderDistribution | SampledCentroidErrorDistribution | FourierCentroidErrorDistribution
        ),
    ) -> np.ndarray:
        """Return one blurred PSF per input image in the distribution precision.

        Supply a (science, rows, columns) cube and a positive angular pixel
        scale. Sampled and Fourier centroid-error rendering require square images. Gaussian
        distributions support rectangular images. The finite-field result
        retains the flux within the input footprint and leaves the supplied
        PSFs untouched.
        """
        distribution = displacement_distribution
        centroid_error = (SampledCentroidErrorDistribution, FourierCentroidErrorDistribution)
        if not isinstance(distribution, (LowOrderDistribution, *centroid_error)):
            raise TypeError("Supply a low-order displacement distribution.")
        psfs = np.array(ho_psfs, dtype=distribution.dtype, copy=True)
        if psfs.ndim != 3 or any(size == 0 for size in psfs.shape):
            raise ValueError("ho_psfs must have nonempty (science, rows, columns) axes.")
        if isinstance(distribution, centroid_error):
            if psfs.shape[1] != psfs.shape[2]:
                raise ValueError("Centroid-error rendering requires square PSFs.")
            _apply_centroid_error_blur(psfs, distribution, pixel_scale)
        else:
            _apply_displacement_mixture(psfs, distribution, pixel_scale, psfs.dtype)
        return psfs


def _apply_displacement_mixture(
    psfs: np.ndarray,
    distribution: LowOrderDistribution,
    pixel_scale: u.Quantity,
    dtype: np.dtype,
) -> None:
    """Apply the fitted angular distribution on the padded PSF grid in place."""
    work_shape = tuple(2 * size for size in psfs.shape[-2:])
    pixel = _quantity(pixel_scale, u.mas, "pixel_scale", 0, dtype=dtype).value
    if pixel <= 0:
        raise ValueError("pixel_scale must be positive.")
    if len(distribution.covariances) != len(psfs):
        raise ValueError("There must be one displacement mixture per PSF.")
    for index, matrices in enumerate(distribution.covariances.value):
        otf = sum(
            weight
            * image_plane_gaussian_otf(
                covariance / pixel**2, work_shape, dtype=dtype
            )
            for weight, covariance in zip(
                distribution.weights, matrices, strict=True
            )
        )
        apply_finite_fov_otfs(psfs[index : index + 1], otf[None])


def _apply_centroid_error_blur(psfs, distribution, pixel_scale):
    """Multiply the covariance-matched noise and noiseless Gaussian OTFs."""
    side = 2 * psfs.shape[-1]
    pixel = float(_quantity(pixel_scale, u.mas, "pixel_scale", 0).value)
    if isinstance(distribution, FourierCentroidErrorDistribution):
        noise_otf = distribution.noise_otf(side=side, pixel_scale=pixel_scale)
    else:
        noise_otf, _ = covariance_matched_displacement_otfs(
            distribution.noise_displacements.to_value(u.mas),
            distribution.noise_covariance.to_value(u.mas**2),
            pixel,
            side,
        )
    otfs = np.stack(
        [
            image_plane_gaussian_otf(covariance / pixel**2, (side, side), dtype=psfs.dtype)
            * noise_otf
            for covariance in distribution.noiseless_covariance.to_value(u.mas**2)
        ]
    )
    apply_finite_fov_otfs(psfs, otfs)
