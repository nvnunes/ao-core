"""Compose supplied high-order PSFs with angular image displacement."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import partial
from typing import TYPE_CHECKING, Literal

import numpy as np
from astropy import units as u

from ao_core.dispatch import Backend, Precision, dispatch

from ._exposure import whole_frame_counts
from ._units import _PhysicalRecord, _quantity
from .cache import RamCache
from .config import NaturalGuideStar, SourceConfig
from .ho import HoPsfConfiguration, HoPsfModel, HoPsfPrediction
from .ho._model import NgsHoLookup, ScienceHoLookup
from .lo import (
    FourierCentroidErrorDistribution,
    LoBlurModel,
    LoSensingSettings,
    LowOrderDistribution,
    SampledCentroidErrorDistribution,
)
from .lo._metal_fourier_centroid_error import fourier_noise_otf_mps
from .lo._supplied import LoInputProvider
from .optics import (
    apply_finite_fov_otfs,
    covariance_matched_displacement_otfs,
    image_plane_gaussian_otf,
)
from .residual import TiltErrorBreakdown

_DEFAULT_BATCH_BUFFER_BYTES = 4_000_000_000

if TYPE_CHECKING:
    from .uncertainty import UncertaintyMetricPrediction


@dataclass(frozen=True, kw_only=True)
class FullPsfInputs:
    """Independently supplied science HO images and fitted inputs for `LoBlurModel`.

    Fitted LO inputs take precedence over the guide image callback.
    Science HO selection is independent of the LO input path.
    For buffer planning, `science_ho_shape` bounds the supplied image rows
    and columns at every wavelength. Set it when images can exceed the
    detector field of view or when the field of view is unavailable.
    """

    science_ho: ScienceHoLookup | None = None
    ngs_ho: NgsHoLookup | None = None
    lo: LoInputProvider | None = None
    science_ho_shape: tuple[int, int] | None = None

    def __post_init__(self):
        if self.lo is not None and not isinstance(self.lo, LoInputProvider):
            raise TypeError("Precomputed LO inputs must implement LoInputProvider")
        if self.science_ho_shape is not None:
            if self.science_ho is None:
                raise ValueError("science_ho_shape requires a science HO lookup")
            if len(self.science_ho_shape) != 2 or any(
                type(size) is not int or size < 1 for size in self.science_ho_shape
            ):
                raise ValueError("science_ho_shape must contain two positive integers")


class FullPsfOutput(Enum):
    """Optional intermediate products from Full PSF prediction.

    Attributes:
        SCIENCE_HO: Unblurred science prediction in `science_ho`.
        DISPLACEMENT: Applied blur in `displacement_distribution`.
        LO_COVARIANCE: Total angular covariance in `lo_covariance`.
        LO_DIAGNOSTICS: Low-order solve details in `lo_diagnostics`.
        ERROR_BREAKDOWN: Radial variance terms in `error_breakdown`.
    """

    SCIENCE_HO = auto()
    DISPLACEMENT = auto()
    LO_COVARIANCE = auto()
    LO_DIAGNOSTICS = auto()
    ERROR_BREAKDOWN = auto()


@dataclass(frozen=True, kw_only=True, eq=False)
class FullPsfCase(_PhysicalRecord):
    """One asterism and the field, wavelengths and exposures to predict.

    Use resolved natural guide stars for calculated LO or a SourceConfig
    with aligned directions and magnitudes for fitted LO. Science positions
    are Cartesian arcsecond pairs. Each exposure applies to every position
    and wavelength in the case. Axis order and repetitions are preserved.
    """

    asterism: tuple[NaturalGuideStar, ...] | SourceConfig
    science_positions: u.Quantity
    wavelengths: u.Quantity
    exposures: u.Quantity | None = None

    def __post_init__(self):
        guide = self.asterism
        if isinstance(guide, SourceConfig):
            if guide.directions is None or guide.magnitudes is None:
                raise ValueError("A fitted asterism requires directions and magnitudes")
        else:
            guide = tuple(guide)
            if not guide or not all(isinstance(star, NaturalGuideStar) for star in guide):
                raise TypeError("asterism must contain resolved NaturalGuideStar records")
            object.__setattr__(self, "asterism", guide)
        positions = _quantity(self.science_positions, u.arcsec, "science_positions", 2)
        if positions.shape[1] != 2:
            raise ValueError("science_positions must contain x/y pairs")
        object.__setattr__(self, "science_positions", positions)
        object.__setattr__(self, "wavelengths", _positive_axis(self.wavelengths, u.m, "wavelengths"))
        if self.exposures is not None:
            object.__setattr__(self, "exposures", _positive_axis(self.exposures, u.s, "exposures"))


def _positive_axis(values, unit, name):
    values = _quantity(values, unit, name, 1)
    if np.any(values.value <= 0):
        raise ValueError(f"{name} must be a nonempty vector of positive values")
    return values


@dataclass(frozen=True, kw_only=True, eq=False)
class FullPsfRequest:
    """A shared AO configuration and ordered prediction cases.

    With cases supplied, the case geometry replaces the observing directions,
    science wavelengths and guide stars in config. Leave request-level
    exposures unset and supply durations on each case for sampling uncertainty.
    For one configured observation, omit cases and configure exactly one
    science wavelength. Set request-level exposures to request sampling uncertainty.
    """

    config: HoPsfConfiguration
    exposures: u.Quantity | None = None
    lo_settings: LoSensingSettings = field(default_factory=LoSensingSettings)
    cases: tuple[FullPsfCase, ...] | None = None

    def __post_init__(self):
        if not isinstance(self.config, HoPsfConfiguration):
            raise TypeError("config must be a HoPsfConfiguration")
        if not isinstance(self.lo_settings, LoSensingSettings):
            raise TypeError("lo_settings must be LoSensingSettings")
        if self.cases is not None:
            cases = tuple(self.cases)
            if not cases or not all(isinstance(case, FullPsfCase) for case in cases):
                raise ValueError("cases must contain one or more FullPsfCase records")
            if self.exposures is not None:
                raise ValueError("Set exposures on each batch case")
            object.__setattr__(self, "cases", cases)
        if self.exposures is not None:
            object.__setattr__(self, "exposures", _positive_axis(self.exposures, u.s, "exposures"))


def _case_from_config(request, *, fitted):
    config = request.config
    science = config.science_sources
    if science is None or science.directions is None:
        raise ValueError("Full PSF prediction requires science field directions")
    if science.wavelengths is None or len(science.wavelengths) != 1:
        raise ValueError("Full PSF prediction requires one science wavelength")

    asterism = config.ngs
    if fitted:
        asterism = config.low_order_sources
        if asterism is None or asterism.directions is None or asterism.magnitudes is None:
            raise ValueError("Supplied LO inputs require guide positions and magnitudes")
    elif not asterism:
        raise ValueError("LO prediction requires at least one resolved NGS")
    return FullPsfCase(
        asterism=asterism,
        science_positions=science.directions,
        wavelengths=science.wavelengths,
        exposures=request.exposures,
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class FullPsfUncertainty:
    """Sampling metric means, variances and coefficients for a Full PSF request."""

    metrics: Mapping[str, UncertaintyMetricPrediction]


@dataclass(frozen=True, kw_only=True, eq=False)
class FullPsfPrediction(HoPsfPrediction):
    """Convolved PSFs and their full-plane flux, with optional uncertainty.

    Images use the model precision and retain the high-order flux scale.
    """

    uncertainty: FullPsfUncertainty | None = None
    science_ho: HoPsfPrediction | None = None
    displacement_distribution: (
        LowOrderDistribution
        | SampledCentroidErrorDistribution
        | FourierCentroidErrorDistribution
        | None
    ) = None
    lo_covariance: u.Quantity | None = None
    lo_diagnostics: LoBlurModel.Result | None = None
    error_breakdown: TiltErrorBreakdown | None = None


class FullPsfModel:
    """Combine science HO images with the displacement predicted by `LoBlurModel`."""

    def __init__(
        self,
        *,
        model: Literal["full", "reduced"] = "full",
        backend: str = Backend.CPU,
        precision: str | None = None,
        cache: RamCache | None = None,
    ):
        """Select HO/LO modes, execution precision and an optional caller-owned cache."""
        ho = HoPsfModel(model=model, backend=backend, precision=precision, cache=cache)
        self.cache = cache
        self._model, self._backend, self._precision = ho.model, ho.backend, ho.precision

    @property
    def model(self) -> Literal["full", "reduced"]:
        """High- and low-order model variant."""
        return self._model

    @property
    def backend(self):
        """Execution backend."""
        return self._backend

    @property
    def precision(self) -> Precision:
        """Resolved contraction precision."""
        return self._precision

    def predict(
        self,
        request: FullPsfRequest,
        *,
        inputs: FullPsfInputs | None = None,
        requested_outputs: tuple[FullPsfOutput, ...] = (),
        include_uncertainty: bool = False,
        max_buffer_bytes: int | None = None,
    ) -> FullPsfPrediction | tuple[tuple[FullPsfPrediction, ...], ...]:
        """Return science images and optional sampling uncertainty.

        With cases supplied, return a tuple in case order containing a tuple
        of field predictions in wavelength order. Each field prediction uses
        the case's science position order. Metric variances and coefficients
        use (exposure, science position) order. Without cases, schedule the
        configured observation as one case and return its field prediction.

        Set `include_uncertainty=True` and supply exposure durations to return
        metric variances and sampling coefficients. Exposures use the shared
        native HO and LO frame cadence. Requesting uncertainty preserves
        the mean PSFs. A supplied cache can retain reusable preparation
        and calculated science HO images across calls.
        Supply the science HO lookup independently of the LO input source.
        For a configured observation the science lookup receives the original
        field positions in order, including repeats. Fitted LO takes guide
        directions and magnitudes from the configured low-order sources or
        from each explicit case's asterism. Use `requested_outputs` to retain
        selected science HO and LO products.

        Explicit batches default to a 4 GB buffer budget. Set a positive
        integer `max_buffer_bytes` to override it or to check a configured
        observation. The estimate covers major execution arrays and results.
        If the request exceeds the budget, raise `MemoryError` with the
        estimated bytes and limit before prediction. Allow headroom for loaded
        products, provider-sized inputs and numeric library overhead.
        """
        if not isinstance(request, FullPsfRequest):
            raise TypeError("request must be a FullPsfRequest")
        if type(include_uncertainty) is not bool:
            raise TypeError("include_uncertainty must be a boolean")
        if max_buffer_bytes is not None:
            if type(max_buffer_bytes) is not int:
                raise TypeError("max_buffer_bytes must be an integer")
            if max_buffer_bytes <= 0:
                raise ValueError("max_buffer_bytes must be positive")
        if inputs is None:
            inputs = FullPsfInputs()
        elif not isinstance(inputs, FullPsfInputs):
            raise TypeError("inputs must be a FullPsfInputs")
        if any(not isinstance(output, FullPsfOutput) for output in requested_outputs):
            raise TypeError("requested_outputs must contain FullPsfOutput values")
        from ._full_psf_batch import predict_batch

        cases = request.cases
        single_observation = cases is None
        if cases is None:
            case = _case_from_config(request, fitted=inputs.lo is not None)
            cases = (case,)
        elif max_buffer_bytes is None:
            max_buffer_bytes = _DEFAULT_BATCH_BUFFER_BYTES

        predictions = predict_batch(
            self,
            config=request.config,
            lo_settings=request.lo_settings,
            cases=cases,
            inputs=inputs,
            requested_outputs=requested_outputs,
            include_uncertainty=include_uncertainty,
            preserve_science_rows=single_observation and inputs.science_ho is not None,
            max_buffer_bytes=max_buffer_bytes,
        )
        if single_observation:
            return predictions[0][0]
        return predictions

    @staticmethod
    def _exposure_frames(config, exposures):
        ho, lo = config.high_order_loop, config.low_order_loop
        if (
            ho is None
            or lo is None
            or ho.frame_interval is None
            or lo.frame_interval is None
        ):
            raise ValueError("Sampling requires resolved HO and LO frame times")
        dt = lo.frame_interval.to_value(u.s)
        if ho.frame_interval.to_value(u.s) != dt:
            raise ValueError("Sampling requires matching native HO and LO frame times")
        maximum = float(exposures.value.max())
        config.sampling_uncertainty_model._science_nodes(maximum)
        return whole_frame_counts(exposures, dt), dt

    @staticmethod
    def apply_blur(
        *,
        ho_psfs: np.ndarray,
        pixel_scale: u.Quantity,
        displacement_distribution: (
            LowOrderDistribution
            | SampledCentroidErrorDistribution
            | FourierCentroidErrorDistribution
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
        centroid_error = (
            SampledCentroidErrorDistribution,
            FourierCentroidErrorDistribution,
        )
        if not isinstance(distribution, (LowOrderDistribution, *centroid_error)):
            raise TypeError("Supply a low-order displacement distribution.")
        psfs = np.array(ho_psfs, dtype=distribution.dtype, copy=True)
        if psfs.ndim != 3 or any(size == 0 for size in psfs.shape):
            raise ValueError(
                "ho_psfs must have nonempty (science, rows, columns) axes."
            )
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
            * image_plane_gaussian_otf(covariance / pixel**2, work_shape, dtype=dtype)
            for weight, covariance in zip(distribution.weights, matrices, strict=True)
        )
        apply_finite_fov_otfs(psfs[index : index + 1], otf[None])


def _apply_centroid_error_blur(psfs, distribution, pixel_scale):
    """Multiply the covariance-matched noise and noiseless Gaussian OTFs."""
    side = 2 * psfs.shape[-1]
    noise_otf = _centroid_noise_otf(distribution, pixel_scale, side)
    _apply_centroid_error_otf(psfs, distribution.noiseless_covariance, pixel_scale, noise_otf)


def _centroid_noise_otf(distribution, pixel_scale, side, *, backend=Backend.CPU, precision=Precision.F64):
    if isinstance(distribution, FourierCentroidErrorDistribution):
        return dispatch(
            "centroid_noise_otf",
            backend,
            precision,
            {
                (Backend.CPU, Precision.F32): distribution.noise_otf,
                (Backend.CPU, Precision.F64): distribution.noise_otf,
                (Backend.MPS, Precision.F32): partial(fourier_noise_otf_mps, distribution),
            },
            side=side,
            pixel_scale=pixel_scale,
        )
    pixel = float(_quantity(pixel_scale, u.mas, "pixel_scale", 0).value)
    noise_otf, _ = covariance_matched_displacement_otfs(
        distribution.noise_displacements.to_value(u.mas),
        distribution.noise_covariance.to_value(u.mas**2),
        pixel,
        side,
    )
    return noise_otf


def _apply_centroid_error_otf(psfs, noiseless_covariance, pixel_scale, noise_otf):
    pixel = float(_quantity(pixel_scale, u.mas, "pixel_scale", 0).value)
    covariances = np.asarray(noiseless_covariance.to_value(u.mas**2), dtype=np.float64)
    if len(covariances) != len(psfs):
        raise ValueError("There must be one noiseless covariance per PSF.")
    for index, covariance in enumerate(covariances):
        otf = image_plane_gaussian_otf(
            covariance / pixel**2, noise_otf.shape, dtype=psfs.dtype
        )
        apply_finite_fov_otfs(psfs[index : index + 1], (otf * noise_otf)[None])
