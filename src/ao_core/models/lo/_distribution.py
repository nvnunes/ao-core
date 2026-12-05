"""Angular displacement distributions and their physical validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import units as u
from numpy.typing import DTypeLike

from .._psf_blur import _validated_gaussian_covariance
from .._units import _PhysicalRecord, _quantity, validate_float_dtype


def _require_full_rank_noise_covariance(covariance: np.ndarray, *, label: str) -> None:
    """Reject rank loss within the roundoff of a two-axis noise covariance."""
    smallest, largest = np.linalg.eigvalsh(covariance)
    if not smallest > 2 * np.finfo(covariance.dtype).eps * largest:
        raise ValueError(f"{label} must be positive definite")


def _readonly_array(
    value: object,
    *,
    dtype: np.dtype | type,
    label: str,
    ndim: int,
) -> np.ndarray:
    array = np.asarray(value, dtype=dtype)
    if array.ndim != ndim or any(size == 0 for size in array.shape):
        raise ValueError(f"{label} must be a non-empty {ndim}D array.")
    owner = array
    while isinstance(owner, np.ndarray):
        owner = owner.base
    if isinstance(owner, bytes):
        array = array.view()
    else:
        array = np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must contain only finite values.")
    return array


def _validate_mixture_weights(weights: np.ndarray) -> None:
    if np.any(weights <= 0) or not np.isclose(
        weights.sum(), 1, rtol=8 * np.finfo(weights.dtype).eps, atol=0
    ):
        raise ValueError("positive mixture weights must sum to one")


@dataclass(frozen=True, kw_only=True, eq=False)
class LowOrderDistribution(_PhysicalRecord):
    """Applied centred Gaussian mixture in angular image coordinates.

    Attributes:
        weights: Positive component weights summing to one, (components,).
        covariances: Applied component covariances, (science,components,2,2),
            with physical x/y axes and angular-squared units.
        dtype: Float32 by default or explicit float64 calculation/storage.

    Values have immutable backing and protected unit metadata. Invalid weights,
    dimensions, symmetry or materially non-PSD covariances raise. This record
    describes applied blur without requiring a calibrated provider at load time.
    """

    weights: np.ndarray
    covariances: u.Quantity
    dtype: DTypeLike = np.float32

    def __post_init__(self):
        dtype = validate_float_dtype(self.dtype)
        weights = _readonly_array(
            self.weights, dtype=dtype, label="mixture weights", ndim=1
        )
        covariance = _quantity(
            self.covariances, u.mas**2, "mixture covariances", ndim=4, dtype=dtype
        )
        if not len(covariance) or covariance.shape[1:] != (len(weights), 2, 2):
            raise ValueError(
                "mixture covariances must have shape (science,components,2,2)"
            )
        _validate_mixture_weights(weights)
        for component in covariance.value.reshape(-1, 2, 2):
            _validated_gaussian_covariance(component, dtype, label="mixture covariances")
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "covariances", covariance)

    @property
    def covariance(self) -> u.Quantity:
        """Return the weighted (science,2,2) covariance in mas squared."""
        return np.einsum("c,scab->sab", self.weights, self.covariances.value) * u.mas**2


@dataclass(frozen=True, kw_only=True, eq=False)
class SampledCentroidErrorDistribution(_PhysicalRecord):
    """Noiseless Gaussian motion plus a sampled angular noise distribution.

    Attributes:
        noiseless_covariance: Physical float64 (science,2,2) angular-squared
            covariance of the noiseless motion. The science axis must be nonempty; each
            matrix must be symmetric and positive semidefinite.
        noise_displacements: Retained float64 (frames,2) angular noise samples,
            with at least six finite samples.
            The record and each contiguous half must have full-rank covariance.
            Science-grid rendering centres and matches them to noise_covariance
            using the reference covariance-matching/empirical-OTF calculation.
        noise_covariance: Analytical float64 (2,2) Lyapunov covariance shared
            across the field, in angular-squared units. It must be symmetric
            and strictly positive definite.
        dtype: Completed total-covariance/output precision, float32 or float64.

    Arrays are immutable. This record retains the applied blur independently
    of the model inputs and science image sampling.
    """

    noiseless_covariance: u.Quantity
    noise_displacements: u.Quantity
    noise_covariance: u.Quantity
    dtype: DTypeLike = np.float32

    def __post_init__(self):
        dtype = validate_float_dtype(self.dtype)
        for name, unit, ndim in (
            ("noiseless_covariance", u.mas**2, 3),
            ("noise_displacements", u.mas, 2),
            ("noise_covariance", u.mas**2, 2),
        ):
            object.__setattr__(
                self,
                name,
                _quantity(
                    getattr(self, name), unit, name, ndim=ndim, dtype=np.float64
                ),
            )
        if (
            self.noiseless_covariance.shape[-2:] != (2, 2)
            or not len(self.noiseless_covariance)
            or self.noise_covariance.shape != (2, 2)
            or self.noise_displacements.shape[1] != 2
            or len(self.noise_displacements) < 6
        ):
            raise ValueError(
                "Numerical distribution requires (science,2,2), (frames,2) and (2,2) arrays"
            )
        for covariance in self.noiseless_covariance.value:
            _validated_gaussian_covariance(
                covariance, covariance.dtype, label="noiseless_covariance"
            )
        noise = self.noise_covariance.value
        if not np.allclose(noise, noise.T, rtol=1e-10, atol=1e-12 * np.max(np.abs(noise))):
            raise ValueError("noise_covariance must be symmetric")
        _require_full_rank_noise_covariance(noise, label="noise_covariance")
        samples = self.noise_displacements.value
        for record in (samples, *np.array_split(samples, 2)):
            _require_full_rank_noise_covariance(
                np.cov(record, rowvar=False, bias=True), label="empirical noise covariance"
            )
        object.__setattr__(self, "dtype", dtype)

    @property
    def covariance(self) -> u.Quantity:
        """Return completed (science,2,2) total covariance in output precision."""
        return u.Quantity(
            self.noiseless_covariance.value + self.noise_covariance.value,
            u.mas**2,
            dtype=self.dtype,
        )
