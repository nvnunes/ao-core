"""Propagate joint guide-star centroid errors in Fourier space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import units as u
from numpy.typing import DTypeLike, NDArray
from scipy.ndimage import map_coordinates, spline_filter

from .._displacement import _covariance_root, _empirical_otf
from .._psf_blur import _validated_gaussian_covariance
from .._units import _count, _PhysicalRecord, _quantity, validate_float_dtype
from ..control import TipTiltControl, filter_input, integrator_transition
from ._distribution import _readonly_array, _require_full_rank_noise_covariance

_FREQUENCY_UNIT = u.mas**-1
_TAIL_FRACTION = 1e-9


def _noise_covariance(value, label):
    covariance = _quantity(value, u.mas**2, label, ndim=2)
    matrix = covariance.value
    if matrix.shape != (2, 2) or not np.allclose(
        matrix, matrix.T, rtol=1e-10, atol=1e-12 * np.max(np.abs(matrix))
    ):
        raise ValueError(f"{label} must be a symmetric (2, 2) covariance.")
    _require_full_rank_noise_covariance(matrix, label=label)
    return covariance


def _noise_otf_frequency(side: int, pixel_scale: u.Quantity) -> NDArray:
    _count(side, "side", minimum=2)
    pixel = _quantity(pixel_scale, u.mas, "pixel_scale", ndim=0).value
    if pixel <= 0:
        raise ValueError("pixel_scale must be positive.")
    return np.fft.fftfreq(side, d=pixel)


def _conjugate_symmetric(coefficients):
    tolerance = 64 * np.finfo(float).eps * np.max(np.abs(coefficients))
    return np.allclose(coefficients, coefficients[::-1, ::-1].conj(), rtol=0, atol=tolerance)


@dataclass(frozen=True, kw_only=True, eq=False)
class CentroidErrorFourierTable(_PhysicalRecord):
    """One guide star's centred joint x/y centroid-error distribution.

    Attributes:
        coefficients: Cubic B-spline coefficients of the characteristic
            function in FFT sign convention. Supply an odd square array in
            (frequency_y, frequency_x) order with zero frequency at its centre.
        covariance: Covariance of the same centroid errors, with physical x/y
            axes and angular-squared units. It must be positive definite.
        frequency_spacing: Positive spacing of both frequency axes in inverse
            angular units.
        frequency_band: Positive maximum absolute query frequency per axis.
            The coefficients must include two extra grid points past that band
            for cubic interpolation.
    """

    coefficients: NDArray
    covariance: u.Quantity
    frequency_spacing: u.Quantity
    frequency_band: u.Quantity

    def __post_init__(self):
        if np.asarray(self.coefficients).dtype.kind not in "cfiu":
            raise ValueError("coefficients must be numeric.")
        coefficients = _readonly_array(
            self.coefficients, dtype=np.complex128, label="coefficients", ndim=2
        )
        spacing = _quantity(self.frequency_spacing, _FREQUENCY_UNIT, "frequency_spacing", 0)
        band = _quantity(self.frequency_band, _FREQUENCY_UNIT, "frequency_band", 0)
        side = len(coefficients)
        if (
            coefficients.shape != (side, side)
            or side % 2 == 0
            or not 0 < band.value <= (side // 2 - 2) * spacing.value
            or spacing.value <= 0
        ):
            raise ValueError("Expected an odd square Fourier table covering the stated frequency band.")
        centre = np.full((2, 1), side // 2, dtype=float)
        dc = map_coordinates(coefficients, centre, order=3, prefilter=False).item()
        if not np.isclose(dc, 1, rtol=1e-6, atol=0):
            raise ValueError("The centroid-error characteristic function must equal one at zero frequency.")
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "covariance", _noise_covariance(self.covariance, "covariance"))
        object.__setattr__(self, "frequency_spacing", spacing)
        object.__setattr__(self, "frequency_band", band)


    @classmethod
    def from_samples(
        cls, centroid_errors: u.Quantity, *, fft_side: int, frequency_band: u.Quantity,
        frequency_spacing: u.Quantity | None = None, limit_to_grid: bool = False,
    ) -> CentroidErrorFourierTable:
        """Build the Fourier table from paired x/y angular centroid errors.

        Supply a finite (frames, 2) array with positive-definite covariance.
        The errors are centred together, deposited on a square displacement
        grid and transformed by FFT. Retain the requested inverse-angular band
        plus the margin needed for cubic interpolation. Use a larger FFT side
        if the requested band does not fit within the sampled frequencies.
        Supply frequency_spacing in inverse angular units for a common fixed
        grid across samples. The empirical histogram is periodic on this grid.
        With limit_to_grid, retain the available usable band when the
        requested band exceeds the FFT grid.
        """
        errors = _quantity(centroid_errors, u.mas, "centroid_errors", ndim=2).value
        if errors.shape[1] != 2 or len(errors) < 3:
            raise ValueError("centroid_errors must have shape (frames, 2) with at least three frames.")
        _count(fft_side, "fft_side", minimum=8)
        band = _quantity(frequency_band, _FREQUENCY_UNIT, "frequency_band", ndim=0)
        if band.value <= 0:
            raise ValueError("frequency_band must be positive.")

        centred = errors - errors.mean(axis=0)
        covariance = centred.T @ centred / len(centred)
        _require_full_rank_noise_covariance(covariance, label="centroid_errors covariance")
        width = max(1.25 * fft_side, 2 * np.max(np.abs(centred)) + 8)
        if frequency_spacing is not None:
            spacing = _quantity(frequency_spacing, _FREQUENCY_UNIT, "frequency_spacing", ndim=0)
            if spacing.value <= 0:
                raise ValueError("frequency_spacing must be positive.")
            width = 1 / spacing.value
        pixel = width / fft_side
        covered_band = band.value
        radius = int(np.ceil(covered_band * width)) + 3
        max_radius = (fft_side - 2) // 2
        if radius > max_radius:
            if not limit_to_grid:
                raise ValueError("frequency_band exceeds the Fourier grid. Increase fft_side or reduce the band.")
            radius = max_radius
            covered_band = (radius - 3) / width

        samples = _empirical_otf(centred, pixel, fft_side, oversample=1)
        coefficients = spline_filter(samples, output=np.complex128, mode="grid-wrap")
        indices = np.arange(-radius, radius + 1) % fft_side
        return cls(
            coefficients=coefficients[np.ix_(indices, indices)],
            covariance=covariance * u.mas**2,
            frequency_spacing=(1 / width) / u.mas,
            frequency_band=covered_band / u.mas,
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class FourierCentroidErrorDistribution(_PhysicalRecord):
    """Noiseless Gaussian motion plus independent transformed centroid errors.

    Attributes:
        noiseless_covariance: One angular-squared two-axis covariance per
            science position, with shape (science, 2, 2).
        noise_covariance: Covariance of the shared, matched command noise.
        tables: One joint Fourier table per guide star, in reconstructor order.
        responses: Dimensionless matched responses with shape (star, lag, 2, 2).
            Each matrix maps the star's centroid error to science displacement.
        dtype: Precision of the total covariance and blurred image.
    """

    noiseless_covariance: u.Quantity
    noise_covariance: u.Quantity
    tables: tuple[CentroidErrorFourierTable, ...]
    responses: NDArray
    dtype: DTypeLike = np.float32

    def __post_init__(self):
        dtype = validate_float_dtype(self.dtype)
        noiseless = _quantity(self.noiseless_covariance, u.mas**2, "noiseless_covariance", 3)
        for covariance in noiseless.value:
            _validated_gaussian_covariance(covariance, np.float64, label="noiseless_covariance")
        tables = tuple(self.tables)
        responses = _readonly_array(self.responses, dtype=np.float64, label="responses", ndim=4)
        if not all(isinstance(table, CentroidErrorFourierTable) for table in tables):
            raise TypeError("Supply one CentroidErrorFourierTable per guide star.")
        if responses.shape[0] != len(tables) or responses.shape[-2:] != (2, 2):
            raise ValueError("responses must have shape (star, lag, 2, 2) matching the tables.")
        object.__setattr__(self, "noiseless_covariance", noiseless)
        object.__setattr__(self, "noise_covariance", _noise_covariance(self.noise_covariance, "noise_covariance"))
        object.__setattr__(self, "tables", tables)
        object.__setattr__(self, "responses", responses)
        object.__setattr__(self, "dtype", dtype)

    @property
    def covariance(self) -> u.Quantity:
        """Return the total (science, 2, 2) covariance in output precision."""
        return u.Quantity(self.noiseless_covariance + self.noise_covariance, dtype=self.dtype)

    def noise_otf(self, *, side: int, pixel_scale: u.Quantity) -> NDArray:
        """Evaluate the noise OTF on a square FFT grid in unshifted order.

        Supply the FFT side length and positive angular pixel scale. Queries
        beyond a table's frequency band raise ValueError.
        """
        frequency = _noise_otf_frequency(side, pixel_scale)
        conjugate_symmetric = all(_conjugate_symmetric(table.coefficients) for table in self.tables)
        row, column = np.indices((side, side))
        if conjugate_symmetric:
            opposite_row, opposite_column = (-row) % side, (-column) % side
            selected = row * side + column <= opposite_row * side + opposite_column
            if side % 2 == 0:
                # The FFT grid has a negative Nyquist frequency but no positive partner.
                selected |= (row == side // 2) | (column == side // 2)
            frequencies = np.column_stack((frequency[column[selected]], frequency[row[selected]]))
        else:
            frequencies = np.column_stack((frequency[column.ravel()], frequency[row.ravel()]))
        otf = np.ones(len(frequencies), dtype=np.complex128)
        for table, responses in zip(self.tables, self.responses, strict=True):
            centre = len(table.coefficients) // 2
            band = table.frequency_band.value
            spacing = table.frequency_spacing.value
            for response in responses:
                query = frequencies @ response
                if np.max(np.abs(query)) > band:
                    raise ValueError("Centroid-error frequency query exceeds the table band.")
                coordinates = query.T[::-1] / spacing + centre
                otf *= map_coordinates(table.coefficients, coordinates, order=3, prefilter=False)
        if not conjugate_symmetric:
            return otf.reshape(side, side)
        full = np.empty((side, side), dtype=otf.dtype)
        full[selected] = otf
        full[~selected] = full[opposite_row[~selected], opposite_column[~selected]].conj()
        return full


def _matched_responses(
    control: TipTiltControl,
    tables: tuple[CentroidErrorFourierTable, ...],
    target: NDArray,
) -> NDArray:
    """Match the propagated covariance, then discard lags below the tail budget."""
    controller = control.controller
    gain, delay = controller.gain, controller.delay
    transition = integrator_transition(control.feedback, gain, delay)
    horizon = max(512, delay)
    while np.linalg.norm(np.linalg.matrix_power(transition, horizon), 2) > 1e-10:
        horizon *= 2

    impulse = np.zeros((2, 2, horizon + 1))
    impulse[:, :, 0] = np.eye(2)
    command = filter_input(impulse, control.feedback, gain, delay)
    responses = np.moveaxis(command[:, :, delay:], -1, 0) @ control.reconstructor_blocks[:, None]
    covariances = np.stack([table.covariance.value for table in tables])
    contributions = (responses @ covariances[:, None] @ responses.swapaxes(-1, -2)).sum(axis=0)
    raw_covariance = contributions.sum(axis=0)
    _require_full_rank_noise_covariance(raw_covariance, label="propagated centroid covariance")
    match = _covariance_root(target) @ _covariance_root(raw_covariance, inverse=True)
    tail = np.cumsum(np.trace(contributions, axis1=-2, axis2=-1)[::-1])[::-1]
    length = max(1, int(np.count_nonzero(tail > tail[0] * _TAIL_FRACTION)))
    # The mirror command shifts the science image in the opposite direction.
    return -match @ responses[:, :length]
