"""Typed lookups for LO prediction from precomputed inputs."""

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from astropy import units as u
from numpy.typing import NDArray

from ..control import FixedGainIntegrator
from ._blur import FourierCentroidErrorBlurModel, GaussianBlurModel, LoBlurModel
from ._fourier_centroid_error import CentroidErrorFourierTable


@dataclass(frozen=True, kw_only=True)
class LoInputs:
    """Controller and per-star sensing inputs in guide-star order.

    Gains are dimensionless and variances are in mas². Coma responses have
    shape (star, order) in mas/nm OPD. Photon counts use the fitted
    product's photometric convention.
    """

    controller: FixedGainIntegrator
    sensing_gains: u.Quantity
    sensing_variances: u.Quantity
    coma_responses: NDArray
    photons_per_frame: u.Quantity


@dataclass(frozen=True, kw_only=True)
class NgsHoMetrics:
    """Guide-star encircled energy fractions and angular widths in star order."""

    ee: u.Quantity
    fwhm: u.Quantity


@dataclass(frozen=True, kw_only=True)
class FilteredLoCovariances:
    """Filtered LO covariance blocks ordered by direction, feedback strength and axis.

    A science direction has two unfiltered tilt axes. Guide axes are
    grouped by star and strength, with x/y interleaved within each order.
    Blocks use mas² for tilt, nm² for coma and mas nm for mixed terms.
    """

    filtered_tilt: NDArray
    science_filtered_tilt: NDArray
    filtered_coma: NDArray
    filtered_tilt_coma: NDArray
    science_filtered_coma: NDArray


@dataclass(frozen=True, kw_only=True)
class NormalizedCentroidErrorFourierTable:
    """Fourier table on the dimensionless unit-variance grid."""

    coefficients: NDArray
    frequency_spacing: float
    frequency_band: float

    def scale(self, variance: u.Quantity) -> CentroidErrorFourierTable:
        """Express the table in inverse mas using its angular variance."""
        var = variance.to_value(u.mas**2)
        sigma = np.sqrt(var)
        return CentroidErrorFourierTable(
            coefficients=self.coefficients,
            covariance=(var * np.eye(2)) * u.mas**2,
            frequency_spacing=(self.frequency_spacing / sigma) / u.mas,
            frequency_band=(self.frequency_band / sigma) / u.mas,
        )


@runtime_checkable
class LoInputProvider(Protocol):
    """Look up fitted inputs for `LoBlurModel` for one bound system and atmosphere.

    A Fourier provider can supply a `cache_identity` for its fitted inputs,
    its bound `zenith` and its `calculation_dtype` to enable warmup-only noise
    OTF caching. The cache applies when the provider and prediction use the
    same precision.

    Optional product identities are `ngs_ho_metrics_fingerprint`,
    `covariance_fingerprint`, `coma_response_fingerprint`,
    `sensing_fingerprint` and `reconstructor_noise_fingerprint`. The identities
    together must cover the fitted inputs used to form the noise OTF. Hybrid
    uses the Fourier bank fingerprint as `cache_identity`.
    """

    @property
    def noise_model(self) -> Literal["gaussian", "fourier"]:
        """Return the blur that uses these fitted inputs."""
        ...

    def lookup_lo_inputs(
        self,
        *,
        family: Literal["single", "multi"],
        ngs_positions: u.Quantity,
        ngs_magnitudes: u.Quantity,
    ) -> LoInputs:
        """Return the controller, fitted sensing values and incident counts.

        Family refers to each star's original asterism. A grouped query for
        the single family may contain stars from several one-star asterisms.
        """
        ...

    def lookup_ngs_ho_metrics(
        self,
        *,
        ngs_positions: u.Quantity,
    ) -> NgsHoMetrics:
        """Return EE and FWHM in guide-star order."""
        ...

    def lookup_reconstructor_noise(
        self,
        *,
        photons_per_frame: u.Quantity,
        ee: u.Quantity,
        fwhm: u.Quantity,
    ) -> u.Quantity:
        """Return the design prior in mas² with interleaved x/y coordinates."""
        ...

    def lookup_normalized_centroid_error(
        self,
        *,
        family: Literal["single", "multi"],
        ngs_positions: u.Quantity,
        ngs_magnitudes: u.Quantity,
    ) -> tuple[NormalizedCentroidErrorFourierTable, ...]:
        """Return normalized Fourier tables in input star order.

        Use the same originating-asterism family as the sensing query.
        """
        ...

    def lookup_unfiltered_lo_covariances(
        self,
        *,
        left_positions: u.Quantity,
        right_positions: u.Quantity,
    ) -> u.Quantity:
        """Return one x/y tilt block in mas² per aligned pair."""
        ...

    def lookup_filtered_lo_covariances(
        self,
        *,
        feedback_strengths: NDArray,
        ngs_positions: u.Quantity,
        science_positions: u.Quantity,
    ) -> FilteredLoCovariances:
        """Evaluate covariance blocks at these solved feedback strengths.

        Return blocks in the supplied guide and science order. Queries
        grouped across cases may repeat positions.
        """
        ...


def solve_supplied_lo(
    provider: LoInputProvider,
    *,
    ngs_positions: u.Quantity,
    ngs_magnitudes: u.Quantity,
    science_positions: u.Quantity,
    dtype,
    error_breakdown: bool = False,
) -> LoBlurModel.Result:
    """Solve and blur one asterism using fitted inputs at the supplied positions."""
    result, _ = _solve_supplied_lo(
        provider,
        ngs_positions=ngs_positions,
        ngs_magnitudes=ngs_magnitudes,
        science_positions=science_positions,
        dtype=dtype,
        error_breakdown=error_breakdown,
    )
    return result


def _guide_lo_query(positions, magnitudes):
    n = len(positions)
    if positions.shape != (n, 2) or magnitudes.shape != (n,) or not n:
        raise ValueError("Guide-star positions and magnitudes must be aligned")
    if len(np.unique(positions.to_value(u.arcsec), axis=0)) != n:
        raise ValueError("Guide-star positions must be distinct")
    return {
        "family": "single" if n == 1 else "multi",
        "ngs_positions": positions,
        "ngs_magnitudes": magnitudes,
    }


def _solve_supplied_lo(
    provider, *, ngs_positions, ngs_magnitudes, science_positions, dtype, error_breakdown
):
    guide = _guide_lo_query(ngs_positions, ngs_magnitudes)
    inputs = provider.lookup_lo_inputs(**guide)
    control, guide_covariance = _solve_fitted_control(provider, ngs_positions, inputs)
    blocks = _fitted_covariance_blocks(
        provider, ngs_positions, science_positions, control, guide_covariance,
        error_breakdown=error_breakdown,
    )
    blur = _fitted_blur_model(provider, guide, inputs, dtype)
    result = blur.compute_blur(
        control=control,
        covariance_blocks=blocks,
        sensing_variances=inputs.sensing_variances,
        coma_responses=inputs.coma_responses,
    )
    return result, inputs


def _solve_fitted_control(provider, ngs_positions, inputs):
    n = len(ngs_positions)
    guide_covariance = None
    if (
        inputs.sensing_gains.shape != (n,)
        or inputs.sensing_variances.shape != (n,)
        or inputs.photons_per_frame.shape != (n,)
        or inputs.coma_responses.ndim != 2
        or inputs.coma_responses.shape[0] != n
    ):
        raise ValueError(
            "Fitted LO inputs must contain one entry per requested guide star"
        )
    photons = inputs.photons_per_frame.to_value(u.photon)
    if not np.all(np.isfinite(photons)) or np.any(photons <= 0):
        raise ValueError("Fitted guide-star photon counts must be positive and finite")
    covariance = provider.lookup_unfiltered_lo_covariances
    design = None
    if n > 1:
        metrics = provider.lookup_ngs_ho_metrics(ngs_positions=ngs_positions)
        if metrics.ee.shape != (n,) or metrics.fwhm.shape != (n,):
            raise ValueError(
                "Fitted NGS metrics must align with the requested guide stars"
            )
        prior = provider.lookup_reconstructor_noise(
            photons_per_frame=inputs.photons_per_frame,
            ee=metrics.ee,
            fwhm=metrics.fwhm,
        )
        guide_covariance = (
            covariance(
                left_positions=np.repeat(ngs_positions, n, axis=0),
                right_positions=np.tile(ngs_positions, (n, 1)),
            )
            .reshape(n, n, 2, 2)
            .transpose(0, 2, 1, 3)
            .reshape(2 * n, 2 * n)
        )
        centre_covariance = (
            covariance(
                left_positions=np.zeros((n, 2)) * u.arcsec,
                right_positions=ngs_positions,
            )
            .transpose(1, 0, 2)
            .reshape(2, 2 * n)
        )
        design = LoBlurModel.ReconstructorCovariances(
            ngs_covariance=guide_covariance,
            centre_ngs_covariance=centre_covariance,
            noise_prior=prior,
        )
    control = LoBlurModel.solve_control(
        controller=inputs.controller,
        sensing_gains=inputs.sensing_gains,
        reconstructor_covariances=design,
    )
    return control, guide_covariance


def _fitted_covariance_blocks(
    provider, ngs_positions, science_positions, control, guide_covariance,
    *, error_breakdown, filtered=None,
):
    n, m = len(ngs_positions), len(science_positions)
    if science_positions.shape != (m, 2) or not m:
        raise ValueError("Science positions must have shape (points, 2)")
    covariance = provider.lookup_unfiltered_lo_covariances
    if filtered is None:
        filtered = provider.lookup_filtered_lo_covariances(
            feedback_strengths=control.scalar_feedback.strengths,
            ngs_positions=ngs_positions,
            science_positions=science_positions,
        )
    science_tilt = covariance(
        left_positions=science_positions,
        right_positions=science_positions,
    ).to_value(u.mas**2)
    unfiltered = None
    if error_breakdown:
        guide_tilt = (
            guide_covariance
            if n > 1
            else covariance(
                left_positions=ngs_positions,
                right_positions=ngs_positions,
            )[0]
        )
        science_guide = covariance(
            left_positions=np.repeat(science_positions, n, axis=0),
            right_positions=np.tile(ngs_positions, (m, 1)),
        ).to_value(u.mas**2)
        science_guide = science_guide.reshape(m, n, 2, 2).transpose(0, 2, 1, 3)
        unfiltered = guide_tilt.to_value(u.mas**2), science_guide.reshape(m, 2, 2 * n)
    return LoBlurModel.CovarianceBlocks(
        science_tilt=science_tilt,
        filtered_tilt=filtered.filtered_tilt,
        science_filtered_tilt=filtered.science_filtered_tilt,
        filtered_coma=filtered.filtered_coma,
        filtered_tilt_coma=filtered.filtered_tilt_coma,
        science_filtered_coma=filtered.science_filtered_coma,
        unfiltered_tilt=unfiltered,
    )


def _fitted_blur_model(provider, guide, inputs, dtype, *, normalized=None):
    if provider.noise_model == "fourier":
        if normalized is None:
            normalized = provider.lookup_normalized_centroid_error(**guide)
        tables = tuple(
            table.scale(variance)
            for table, variance in zip(
                normalized, inputs.sensing_variances, strict=True
            )
        )
        blur = FourierCentroidErrorBlurModel(dtype=dtype, tables=tables)
    elif provider.noise_model == "gaussian":
        blur = GaussianBlurModel(dtype=dtype)
    else:
        raise ValueError("Supplied LO inputs require Gaussian or Fourier blur")
    return blur
