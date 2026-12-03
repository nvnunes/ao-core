"""Compose supplied high-order PSFs with angular image displacement."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, Literal

import numpy as np
from astropy import units as u

from ._units import _quantity
from .ho import HoPsfConfiguration, HoPsfModel, HoPsfPrediction, HoPsfRequest
from .ho._model import NgsHoLookup, ScienceHoLookup, _HoOutput
from .lo import (
    FourierCentroidErrorDistribution,
    LoBlurModel,
    LoBlurRequest,
    LoSensingSettings,
    LowOrderDistribution,
    SampledCentroidErrorDistribution,
)
from .lo._blur import _LoOutput
from .lo._supplied import LoInputProvider
from .optics import (
    apply_finite_fov_otfs,
    covariance_matched_displacement_otfs,
    image_plane_gaussian_otf,
)
from .residual import TiltErrorBreakdown

if TYPE_CHECKING:
    from .uncertainty import UncertaintyMetricPrediction


@dataclass(frozen=True, kw_only=True)
class FullPsfInputs:
    """Independently supplied science HO images and fitted inputs for `LoBlurModel`.

    Fitted LO inputs take precedence over the guide image callback.
    Science HO selection is independent of the LO input path.
    """

    science_ho: ScienceHoLookup | None = None
    ngs_ho: NgsHoLookup | None = None
    lo: LoInputProvider | None = None

    def __post_init__(self):
        if self.lo is not None and not isinstance(self.lo, LoInputProvider):
            raise TypeError("Precomputed LO inputs must implement LoInputProvider")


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
class FullPsfRequest:
    """One resolved AO configuration and optional whole-frame exposures."""

    config: HoPsfConfiguration
    exposures: u.Quantity | None = None
    lo_settings: LoSensingSettings = field(default_factory=LoSensingSettings)

    def __post_init__(self):
        if not isinstance(self.config, HoPsfConfiguration):
            raise TypeError("config must be a HoPsfConfiguration")
        if not isinstance(self.lo_settings, LoSensingSettings):
            raise TypeError("lo_settings must be LoSensingSettings")
        if self.exposures is not None:
            exposures = _quantity(self.exposures, u.s, "exposures", 1)
            if not len(exposures) or np.any(exposures.value <= 0):
                raise ValueError(
                    "exposures must be a nonempty vector of positive durations"
                )
            object.__setattr__(self, "exposures", exposures)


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
        backend: Literal["cpu", "mps"] = "cpu",
        precision: Literal["float64", "float32"] | None = None,
    ):
        ho = HoPsfModel(model=model, backend=backend, precision=precision)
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
    def precision(self):
        """Resolved contraction precision."""
        return self._precision

    def predict(
        self,
        request: FullPsfRequest,
        *,
        inputs: FullPsfInputs | None = None,
        requested_outputs: tuple[FullPsfOutput, ...] = (),
        include_uncertainty: bool = False,
    ) -> FullPsfPrediction:
        """Return field PSFs in request order with optional metric uncertainty.

        Set `include_uncertainty=True` and supply exposure durations to return
        metric variances and sampling coefficients. Exposures use the shared
        native HO and LO frame cadence. Both paths return the same PSFs.
        Each call prepares one science wavelength and one asterism for the
        requested positions and releases its preparation on return.
        Supply either input lookup independently. The fitted LO lookup uses
        guide positions and magnitudes from the configured low-order sources.
        Use `requested_outputs` to retain selected science HO and LO products.
        """
        if not isinstance(request, FullPsfRequest):
            raise TypeError("request must be a FullPsfRequest")
        if type(include_uncertainty) is not bool:
            raise TypeError("include_uncertainty must be a boolean")
        if inputs is None:
            inputs = FullPsfInputs()
        elif not isinstance(inputs, FullPsfInputs):
            raise TypeError("inputs must be a FullPsfInputs")
        if any(not isinstance(output, FullPsfOutput) for output in requested_outputs):
            raise TypeError("requested_outputs must contain FullPsfOutput values")
        exposures = None
        if include_uncertainty:
            if request.exposures is None:
                raise ValueError("Sampling uncertainty requires exposures")
            exposures = self._exposure_frames(request)
            if self.model == "full":
                from .ho._reduced import has_directional_modal_correction

                has_directional_modal_correction(request.config)
        config = request.config
        if config.tilt_removal != "pupil_fit":
            raise ValueError("Full PSF prediction requires pupil-fit HO tilt removal")
        if include_uncertainty and config.detector_origin != "geometric":
            raise ValueError(
                "Sampling uncertainty requires a geometrically centred PSF"
            )
        if self.model == "reduced":
            return self._predict_reduced(request, inputs, requested_outputs, exposures)
        return self._predict_full(request, inputs, requested_outputs, exposures)

    def _predict_reduced(self, request, inputs, requested_outputs, exposures):
        config = request.config
        ho = HoPsfModel(model="reduced", backend=self.backend, precision=self.precision)
        ho_request = HoPsfRequest(config=config)
        ho_outputs = (_HoOutput.REDUCED_FIELDS,) if exposures is not None else ()
        ho_prediction, prepared, fields = ho._predict(
            ho_request, provider=inputs.science_ho, requested_outputs=ho_outputs
        )
        del ho, ho_request

        lo = LoBlurModel(model="reduced", backend=self.backend, precision=self.precision)
        lo_request = LoBlurRequest(
            config=config,
            settings=request.lo_settings,
            ngs_ho=inputs.ngs_ho,
            error_breakdown=FullPsfOutput.ERROR_BREAKDOWN in requested_outputs,
            sensing_diagnostics=FullPsfOutput.LO_DIAGNOSTICS in requested_outputs,
        )
        sampling_outputs = (_LoOutput.SAMPLING_INPUTS,) if exposures is not None else ()
        lo_prediction, lo_inputs = lo._predict(
            lo_request, provider=inputs.lo, requested_outputs=sampling_outputs
        )
        del lo, lo_request

        psfs = self._convolve(ho_prediction, lo_prediction)
        positions = ho_prediction.positions
        metadata = ho_prediction.metadata
        full_flux = ho_prediction.full_flux
        selected_outputs = self._select_outputs(
            ho_prediction, lo_prediction, requested_outputs
        )
        uncertainty = None
        if exposures is not None:
            noiseless = lo_prediction.residual_covariance.noiseless
            del ho_prediction, lo_prediction
            from ._joint_sampling import SamplingUncertaintyModel

            sampling = SamplingUncertaintyModel(
                model="reduced", backend=self.backend, precision=self.precision
            )
            uncertainty = sampling.predict(
                request,
                psfs,
                positions=positions,
                metadata=metadata,
                full_flux=full_flux,
                prepared=prepared,
                fields=fields,
                lo=lo_inputs,
                noiseless=noiseless,
                exposures=exposures,
            )
            del sampling

        return FullPsfPrediction(
            positions=positions,
            psfs=psfs,
            metadata=metadata,
            full_flux=full_flux,
            uncertainty=uncertainty,
            **selected_outputs,
        )

    def _predict_full(self, request, inputs, requested_outputs, exposures):
        config = request.config
        ho = HoPsfModel(model="full", backend=self.backend, precision=self.precision)
        ho_request = HoPsfRequest(config=config)
        ho_prediction, _, _ = ho._predict(ho_request, provider=inputs.science_ho)
        del ho, ho_request

        lo = LoBlurModel(model="full", backend=self.backend, precision=self.precision)
        lo_request = LoBlurRequest(
            config=config,
            settings=request.lo_settings,
            ngs_ho=inputs.ngs_ho,
            error_breakdown=FullPsfOutput.ERROR_BREAKDOWN in requested_outputs,
            sensing_diagnostics=FullPsfOutput.LO_DIAGNOSTICS in requested_outputs,
        )
        sampling_outputs = (_LoOutput.SAMPLING_INPUTS,) if exposures is not None else ()
        lo_prediction, lo_inputs = lo._predict(
            lo_request, provider=inputs.lo, requested_outputs=sampling_outputs
        )
        del lo, lo_request

        psfs = self._convolve(ho_prediction, lo_prediction)
        positions = ho_prediction.positions
        metadata = ho_prediction.metadata
        full_flux = ho_prediction.full_flux
        selected_outputs = self._select_outputs(
            ho_prediction, lo_prediction, requested_outputs
        )
        uncertainty = None
        if exposures is not None:
            noiseless = lo_prediction.residual_covariance.noiseless
            del ho_prediction, lo_prediction
            from ._joint_sampling import SamplingUncertaintyModel

            sampling = SamplingUncertaintyModel(
                model="full", backend=self.backend, precision=self.precision
            )
            uncertainty = sampling.predict(
                request,
                psfs,
                positions=positions,
                metadata=metadata,
                full_flux=full_flux,
                lo=lo_inputs,
                noiseless=noiseless,
                exposures=exposures,
            )
            del sampling

        return FullPsfPrediction(
            positions=positions,
            psfs=psfs,
            metadata=metadata,
            full_flux=full_flux,
            uncertainty=uncertainty,
            **selected_outputs,
        )

    def _convolve(self, ho_prediction, lo_prediction):
        psfs = self.apply_blur(
            ho_psfs=ho_prediction.psfs,
            pixel_scale=ho_prediction.metadata.pixel_scale,
            displacement_distribution=lo_prediction.displacement_distribution,
        )
        psfs.setflags(write=False)
        return psfs

    @staticmethod
    def _select_outputs(ho_prediction, lo_prediction, requested_outputs):
        distribution = lo_prediction.displacement_distribution
        return {
            "science_ho": ho_prediction
            if FullPsfOutput.SCIENCE_HO in requested_outputs
            else None,
            "displacement_distribution": (
                distribution
                if FullPsfOutput.DISPLACEMENT in requested_outputs
                else None
            ),
            "lo_covariance": (
                distribution.covariance
                if FullPsfOutput.LO_COVARIANCE in requested_outputs
                else None
            ),
            "lo_diagnostics": (
                lo_prediction
                if FullPsfOutput.LO_DIAGNOSTICS in requested_outputs
                else None
            ),
            "error_breakdown": (
                lo_prediction.error_breakdown
                if FullPsfOutput.ERROR_BREAKDOWN in requested_outputs
                else None
            ),
        }

    @staticmethod
    def _exposure_frames(request):
        ho, lo = request.config.high_order_loop, request.config.low_order_loop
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
        maximum = float(request.exposures.value.max())
        request.config.sampling_uncertainty_model._science_nodes(maximum)
        frames = np.rint(request.exposures.value / dt).astype(int)
        if np.any(frames < 1) or not np.allclose(
            frames * dt, request.exposures.value, rtol=0, atol=1e-12
        ):
            raise ValueError(
                "Sampling requires a positive number of whole native frames"
            )
        return frames, dt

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
            image_plane_gaussian_otf(
                covariance / pixel**2, (side, side), dtype=psfs.dtype
            )
            * noise_otf
            for covariance in distribution.noiseless_covariance.to_value(u.mas**2)
        ]
    )
    apply_finite_fov_otfs(psfs, otfs)
