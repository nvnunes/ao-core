"""Gaussian transfer functions and finite-field PSF convolution."""

from __future__ import annotations

import numpy as np
from numpy.typing import DTypeLike
from scipy.fft import fft2, ifft2

from ._units import validate_float_dtype


def gaussian_covariance_tolerance(values: np.ndarray):
    """Return the dtype-scale roundoff per two-axis covariance matrix."""
    return 8 * np.finfo(values.dtype).eps * np.max(np.abs(values), axis=(-2, -1))


def _validated_gaussian_covariance(
    values: np.ndarray, dtype: np.dtype, *, label: str
) -> np.ndarray:
    """Return a symmetric Gaussian covariance, clipping only dtype-scale roundoff."""
    covariance = np.asarray(values)
    if covariance.shape != (2, 2) or covariance.dtype.kind not in "fiu":
        raise ValueError(f"{label} must be a finite real 2 x 2 matrix.")
    covariance = covariance.astype(dtype, copy=False)
    if not np.all(np.isfinite(covariance)):
        raise ValueError(f"{label} must be a finite real 2 x 2 matrix.")
    tolerance = gaussian_covariance_tolerance(covariance)
    if not np.allclose(covariance, covariance.T, rtol=0, atol=tolerance):
        raise ValueError(f"{label} must be symmetric.")
    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues = np.linalg.eigvalsh(covariance)
    if eigenvalues[0] < -tolerance:
        raise ValueError(f"{label} must be positive semidefinite.")
    if eigenvalues[0] < 0:
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        covariance = (eigenvectors * np.maximum(eigenvalues, 0)) @ eigenvectors.T
    return covariance


def _centered_pad(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    source_y, source_x = psf.shape
    target_y, target_x = shape
    if target_y < source_y or target_x < source_x:
        raise ValueError(
            f"Target padded shape {shape} cannot contain PSF shape {psf.shape}."
        )
    before_y = (target_y - source_y) // 2
    before_x = (target_x - source_x) // 2
    return np.pad(
        psf,
        (
            (before_y, target_y - source_y - before_y),
            (before_x, target_x - source_x - before_x),
        ),
        mode="constant",
    )


def _center_crop(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    target_y, target_x = shape
    source_y, source_x = psf.shape
    if target_y > source_y or target_x > source_x:
        raise ValueError(
            f"Target crop shape {shape} cannot exceed PSF shape {psf.shape}."
        )
    start_y = (source_y - target_y) // 2
    start_x = (source_x - target_x) // 2
    return psf[start_y : start_y + target_y, start_x : start_x + target_x]


def image_plane_gaussian_otf(
    covariance_pix2: np.ndarray,
    shape: tuple[int, int],
    *,
    mean_shift_pix: np.ndarray | None = None,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """Sample the Gaussian optical transfer function on the padded FFT grid.

    Args:
        covariance_pix2: Finite ``(2, 2)`` covariance in squared pixels, with both
            axes in x/y order. The calculation uses its symmetric part.
        shape: Number of rows and columns in the padded image.
        mean_shift_pix: Optional finite x/y displacement in pixels. The
            default uses a centred Gaussian.
        dtype: Real calculation precision, float32 or float64.

    Returns:
        Complex OTF sampled at NumPy's unshifted FFT frequencies, suitable for
        `apply_finite_fov_otfs()`.

    Raises:
        ValueError: If the dimensions, covariance, displacement or dtype
            are invalid.
    """
    dtype = validate_float_dtype(dtype)
    covariance = _validated_gaussian_covariance(covariance_pix2, dtype, label="covariance_pix2")
    if len(shape) != 2 or any(int(size) != size or size < 1 for size in shape):
        raise ValueError(f"shape must contain two positive integers; got {shape}.")
    mean = (
        np.zeros(2, dtype=dtype)
        if mean_shift_pix is None
        else np.asarray(mean_shift_pix, dtype=dtype)
    )
    if mean.shape != (2,) or not np.all(np.isfinite(mean)):
        raise ValueError("mean_shift_pix must contain finite x/y displacements.")
    ny, nx = shape
    fy = np.fft.fftfreq(ny).astype(dtype)
    fx = np.fft.fftfreq(nx).astype(dtype)
    fx_grid, fy_grid = np.meshgrid(fx, fy)
    exponent = (
        -2.0
        * np.pi**2
        * (
            covariance[0, 0] * fx_grid**2
            + covariance[1, 1] * fy_grid**2
            + 2.0 * covariance[0, 1] * fx_grid * fy_grid
        )
    )
    phase = -2j * np.pi * (mean[0] * fx_grid + mean[1] * fy_grid)
    return np.exp(exponent + phase)


def apply_finite_fov_otfs(psfs: np.ndarray, otfs: np.ndarray) -> None:
    """Pad, blur and crop each image in place using its supplied OTF.

    Clip numerical negatives after cropping. The retained flux can differ
    from the input flux because light can leave the output field. If a blur
    fails partway through the cube, earlier images may already be updated.

    Args:
        psfs: Writable float32 or float64 cube with shape ``(N, y, x)``.
        otfs: Matching OTFs of shape ``(N, 2*y, 2*x)`` in NumPy's unshifted
            FFT frequency order.

    Raises:
        ValueError: If shapes, precision, values or retained flux are invalid,
            or if the input cube is read-only.
    """
    psfs_array = np.asarray(psfs)
    dtype = validate_float_dtype(psfs_array.dtype)
    complex_dtype = np.complex64 if dtype.itemsize == 4 else np.complex128
    otfs_array = np.asarray(otfs, dtype=complex_dtype)
    if psfs_array.ndim != 3:
        raise ValueError(f"psfs must have shape (N, y, x); got {psfs_array.shape}.")
    expected = (psfs_array.shape[0], 2 * psfs_array.shape[1], 2 * psfs_array.shape[2])
    if otfs_array.shape != expected:
        raise ValueError(f"otfs must have shape {expected}; got {otfs_array.shape}.")
    if not np.all(np.isfinite(psfs_array)) or not np.all(np.isfinite(otfs_array)):
        raise ValueError("psfs and otfs must contain only finite values.")
    if np.any(np.sum(psfs_array, axis=(-2, -1), dtype=psfs_array.dtype) <= 0.0):
        raise ValueError("psfs must have strictly positive finite total flux.")
    work_shape = tuple(otfs_array.shape[-2:])
    original_shape = tuple(psfs_array.shape[-2:])
    for index, otf in enumerate(otfs_array):
        padded = _centered_pad(psfs_array[index], work_shape)
        raw = np.real(ifft2(fft2(padded) * otf))
        raw = _center_crop(raw, original_shape)
        raw = np.clip(raw.astype(psfs_array.dtype, copy=False), 0.0, None)
        if float(np.sum(raw, dtype=psfs_array.dtype)) <= 0.0:
            raise ValueError(
                f"Finite-FOV blur produced non-positive flux for PSF {index}."
            )
        psfs_array[index] = raw
