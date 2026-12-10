"""Closed-loop tip–tilt solve and angular displacement models."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from functools import cached_property
from typing import TYPE_CHECKING, Literal

import numpy as np
from astropy import units as u
from numpy.typing import DTypeLike, NDArray

from ao_core.dispatch import Backend, Precision

from .._cache_keys import CacheKeys
from .._units import _PhysicalRecord, _quantity, validate_float_dtype
from ..cache import RamCache, _cache_key
from ..control import (
    FixedGainIntegrator,
    TipTiltControl,
    filter_input,
    integrator_transition,
)
from ..ho import HoPsfConfiguration
from ..ho._model import NgsHoLookup
from ..reconstruction import lo_reconstructor
from ..residual import (
    TiltCommandCovariances,
    TiltErrorBreakdown,
    TiltResidualCovariances,
    assemble_tilt_residual_covariances,
    tilt_error_breakdown,
)
from ._distribution import (
    LowOrderDistribution,
    SampledCentroidErrorDistribution,
)
from ._fourier_centroid_error import (
    CentroidErrorFourierTable,
    FourierCentroidErrorDistribution,
    _matched_responses,
    _noise_covariance,
)

if TYPE_CHECKING:
    from ._supplied import LoInputProvider

_CENTROID_FFT_SIDE = 2048
_ONE_NGS_NOISE_FRAMES = 2**20
_MULTI_NGS_NOISE_FRAMES = 2**18


def centroid_noise_frames(num_ngs=None):
    """Return the draw count for one asterism or the largest supported count."""
    if num_ngs is None:
        return max(_ONE_NGS_NOISE_FRAMES, _MULTI_NGS_NOISE_FRAMES)
    return _ONE_NGS_NOISE_FRAMES if num_ngs == 1 else _MULTI_NGS_NOISE_FRAMES


@dataclass(frozen=True, kw_only=True)
class LoSensingSettings(_PhysicalRecord):
    """Analytical sensing settings for `LoBlurModel`, independent of the PSF variant.

    Displacements are in mas. The optional design prior is in mas² with
    interleaved guide-star x/y coordinates. The multiplier applies when
    calculating that prior from the guide images. Direct Fourier requires
    a positive normalized frequency band per axis.
    """

    one_ngs_displacements: tuple[float, ...] = (0, 10, 30, 50, 70)
    multi_ngs_displacements: tuple[float, ...] = (20, 40)
    reconstructor_noise_variance_multiplier: float = 1.0
    reconstructor_noise_covariance: u.Quantity | None = None
    noise_model: Literal["gaussian", "sampled", "fourier"] | None = None
    fourier_frequency_band: float | None = None

    @cached_property
    def _ngs_sensing_offsets_key(self):
        return _cache_key(
            self.one_ngs_displacements, self.multi_ngs_displacements,
            self.reconstructor_noise_variance_multiplier,
        )

    def __post_init__(self):
        multiplier = self.reconstructor_noise_variance_multiplier
        if not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("The reconstructor noise multiplier must be positive")
        if self.noise_model not in (None, "gaussian", "sampled", "fourier"):
            raise ValueError(
                "Analytical LO noise_model must be gaussian, sampled or fourier"
            )
        band = self.fourier_frequency_band
        if self.noise_model == "fourier" and band is None:
            raise ValueError("Direct Fourier requires fourier_frequency_band.")
        if band is not None and (not np.isfinite(band) or band <= 0):
            raise ValueError("fourier_frequency_band must be positive and finite.")
        for name in ("one_ngs_displacements", "multi_ngs_displacements"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        prior = self.reconstructor_noise_covariance
        if prior is not None:
            dtype = np.float32 if getattr(prior, "dtype", None) == np.float32 else np.float64
            prior = _quantity(prior, u.mas**2, "reconstructor_noise_covariance", 2, dtype=dtype)
            object.__setattr__(self, "reconstructor_noise_covariance", prior)


@dataclass(frozen=True, kw_only=True)
class LoSensingDiagnostics:
    """Calculated guide images and measured values in guide-star order."""

    psfs: tuple[NDArray, ...]
    pixel_scale: u.Quantity
    centroid_scale: u.Quantity
    photons_per_frame: u.Quantity
    gains: u.Quantity
    variances: u.Quantity
    coma_responses: u.Quantity
    noise_prior: u.Quantity
    fwhm: u.Quantity
    ee: u.Quantity


@dataclass(frozen=True, kw_only=True)
class LoBlurRequest:
    """A resolved configuration for one analytical LO blur prediction."""

    config: HoPsfConfiguration
    settings: LoSensingSettings = field(default_factory=LoSensingSettings)
    ngs_ho: NgsHoLookup | None = None
    error_breakdown: bool = False
    sensing_diagnostics: bool = False

    def __post_init__(self):
        if not isinstance(self.config, HoPsfConfiguration):
            raise TypeError("config must be a HoPsfConfiguration")
        if not isinstance(self.settings, LoSensingSettings):
            raise TypeError("settings must be LoSensingSettings")


class _LoOutput(Enum):
    SAMPLING_INPUTS = auto()


@dataclass(frozen=True, kw_only=True)
class LoBlurModel:
    """Solve closed-loop tilt and form an angular displacement distribution.

    Use `predict()` with a resolved analytical configuration. The model
    selects Gaussian displacement for Reduced and sampled centroid errors
    for Full. The backend and precision control the analytical path.

    Applications supplying covariance blocks solve the controller first with
    `solve_control()`. Use its scalar feedback strengths to obtain the
    blocks, then pass them to a blur implementation's `compute_blur()`.
    On that path, `dtype` selects the output distribution precision.
    """

    model: Literal["full", "reduced"] = "full"
    backend: str = Backend.CPU
    precision: str | None = None
    dtype: DTypeLike = None
    cache: RamCache | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        if self.cache is not None and not isinstance(self.cache, RamCache):
            raise TypeError("cache must be a RamCache")
        if self.model not in ("full", "reduced"):
            raise ValueError("LO blur model must be 'full' or 'reduced'")
        if self.backend not in (Backend.CPU, Backend.MPS):
            raise ValueError("LO blur backend must be 'cpu' or 'mps'")
        explicit = self.dtype if self.precision is None else self.precision
        if explicit is None:
            explicit = np.float32 if self.backend == Backend.MPS else np.float64
        dtype = validate_float_dtype(explicit)
        if self.backend == Backend.MPS and dtype != np.dtype(np.float32):
            raise ValueError("LO blur backend='mps' requires precision='float32'")
        object.__setattr__(self, "dtype", dtype)
        if type(self) is LoBlurModel:
            object.__setattr__(self, "precision", Precision(dtype.name))

    def predict(self, request: LoBlurRequest) -> LoBlurModel.Result:
        """Predict analytical LO displacement at the configured science directions.

        Reduced uses Gaussian displacement. Full samples centroid errors
        through the solved feedback controller. A supplied cache can reuse
        compatible geometry, warmed guide solutions and warmed field covariances.
        Calculated guide images use the pupil, sensing wavelength and LO
        detector to set their sampling.
        """
        if type(self) is not LoBlurModel:
            raise TypeError("Use LoBlurModel for configuration-based prediction")
        result, _ = self._predict(request)
        return result

    def _predict(
        self,
        request: LoBlurRequest,
        *,
        provider: LoInputProvider | None = None,
        requested_outputs: tuple[_LoOutput, ...] = (),
    ):
        if not isinstance(request, LoBlurRequest):
            raise TypeError("request must be a LoBlurRequest")
        if provider is not None:
            return self._predict_precomputed(request, provider, requested_outputs)
        return self._predict_analytical(request, requested_outputs=requested_outputs)

    def _predict_precomputed(self, request, provider, requested_outputs):
        from ._supplied import _solve_supplied_lo

        config = request.config
        guide = config.low_order_sources
        if guide is None or guide.directions is None or guide.magnitudes is None:
            raise ValueError("Supplied LO inputs require guide positions and magnitudes")
        result, fitted = _solve_supplied_lo(
            provider,
            ngs_positions=guide.directions,
            ngs_magnitudes=guide.magnitudes,
            science_positions=config.science_sources.directions,
            dtype=self.dtype,
            error_breakdown=request.error_breakdown,
        )
        if _LoOutput.SAMPLING_INPUTS not in requested_outputs:
            return result, None

        from ._analytical import (
            _LoSamplingInputs,
            _prepare_lo_atmosphere_and_pupil,
            prepare_residual_coma,
        )
        from ._optics import _COMA_ORDERS

        if fitted.coma_responses.shape[1] > len(_COMA_ORDERS):
            raise ValueError("Sampling uncertainty supports coma orders 3, 5 and 7")
        control = result.control
        controller = control.controller
        frame_rate = controller.dtype.type(config.low_order_loop.frame_rate.to_value(u.Hz))
        if controller.frame_rate.to_value(u.Hz) != frame_rate:
            raise ValueError("Sampling uncertainty requires the fitted LO controller frame rate")
        key = None
        if self.cache is not None:
            cache_keys = CacheKeys(config._cache_keys, self.model, self.precision)
            key = cache_keys.residual_coma(controller=controller)
        sampling = _LoSamplingInputs(
            control=control,
            coma=prepare_residual_coma(
                config, controller, lambda: _prepare_lo_atmosphere_and_pupil(config), self.cache, key,
            ),
            stars=guide.directions.to_value(u.arcsec),
            variances=fitted.sensing_variances,
            coma_responses=fitted.coma_responses,
        )
        return result, sampling

    def _predict_analytical(self, request, *, requested_outputs):
        state = self._prepare_analytical(request)
        blur = self._analytical_blur_model(state)
        terms, residual, error_breakdown = state.field_covariances(
            blur, request.config.science_sources.directions.to_value(u.arcsec),
            error_breakdown=request.error_breakdown,
        )
        result = blur._result_from_field_covariances(state.control, terms, residual, error_breakdown)
        if request.sensing_diagnostics:
            result = replace(result, sensing=state.sensing_diagnostics)
        sampling = (
            state.sampling_inputs() if _LoOutput.SAMPLING_INPUTS in requested_outputs else None
        )
        return result, sampling

    def _prepare_analytical(
        self, request, *, geometry=None, guide_images=None, cache_keys=None, asterism_key=None,
    ):
        from ._analytical import _PreparedAnalyticalLo

        config = request.config
        if config.science_sources is None or config.science_sources.directions is None:
            raise ValueError("LO blur requires science field directions")
        if self.cache is not None and cache_keys is None:
            ngs_ho_lookup = (
                request.ngs_ho
                if not request.sensing_diagnostics and request.settings.reconstructor_noise_covariance is None
                else None
            )
            cache_keys = CacheKeys(
                config._cache_keys, self.model, self.precision, ngs_ho_lookup=ngs_ho_lookup,
            )
        return _PreparedAnalyticalLo(
            config, self.model, self.backend, self.precision,
            geometry=geometry, settings=request.settings, diagnostics=request.sensing_diagnostics,
            guide_images=guide_images, ngs_ho=request.ngs_ho, cache=self.cache,
            cache_keys=cache_keys, asterism_key=asterism_key,
        )

    def _analytical_blur_model(self, state):
        mode = state.settings.noise_model or (
            "gaussian" if self.model == "reduced" else "sampled"
        )
        frames = centroid_noise_frames(len(state.stars))
        if mode == "gaussian":
            blur = GaussianBlurModel(dtype=self.dtype)
        elif mode == "fourier":
            band = state.settings.fourier_frequency_band
            centroid_sd = np.sqrt(state.variances.to_value(u.mas**2))
            tables = tuple(
                CentroidErrorFourierTable.from_samples(
                    draws * u.mas,
                    fft_side=_CENTROID_FFT_SIDE,
                    frequency_band=(band / sd) / u.mas,
                    limit_to_grid=True,
                )
                for draws, sd in zip(state.sample_noise(frames), centroid_sd, strict=True)
            )
            blur = FourierCentroidErrorBlurModel(dtype=self.dtype, tables=tables)
        else:
            blur = SampledCentroidErrorBlurModel(
                dtype=self.dtype,
                sample_noise=state.sample_noise,
                frames=frames,
            )
        return blur

    @staticmethod
    def validate_covariance(matrix: NDArray, name: str) -> None:
        """Require a finite, symmetric covariance with the model's PSD tolerance."""
        tolerance = max(1e-10, 32 * np.finfo(matrix.dtype).eps)
        if (
            not np.isfinite(matrix).all()
            or not np.allclose(
                matrix, matrix.swapaxes(-1, -2), rtol=tolerance, atol=1e-8
            )
            or np.linalg.eigvalsh(matrix).min() < -1e-8
        ):
            raise ValueError(f"{name} must be symmetric positive semidefinite")

    @dataclass(frozen=True, kw_only=True, eq=False)
    class ReconstructorCovariances:
        """Multi-NGS inputs for R = C_as(C_ss + C_eta)^-1.

        The NGS covariance and pre-filter noise prior are (2N, 2N). The
        field-centre/NGS covariance is (2, 2N). NGS axes interleave x and y.
        """

        ngs_covariance: u.Quantity
        centre_ngs_covariance: u.Quantity
        noise_prior: u.Quantity

    @dataclass(frozen=True, kw_only=True, eq=False)
    class CovarianceBlocks:
        """The six LO covariance families evaluated at the requested directions.

        Let S be the science count, T the number of NGS times the number of
        scalar feedback strengths, and A twice the number of coma orders.
        Flatten science tilt axes as (science, x/y) and filtered NGS axes as
        (star, feedback strength, [coma order,] x/y).

        Attributes:
            science_tilt: (S, 2, 2) unfiltered science tilt, in mas².
            filtered_tilt: (2*T, 2*T) filtered NGS tilt, in mas².
            science_filtered_tilt: (2*S, 2*T) science tilt against filtered
                NGS tilt, in mas².
            filtered_coma: (A*T, A*T) filtered NGS coma, in nm² OPD.
            filtered_tilt_coma: (2*T, A*T) filtered NGS tilt against filtered
                NGS coma, in mas nm OPD.
            science_filtered_coma: (2*S, A*T) science tilt against filtered
                NGS coma, in mas nm OPD.
            unfiltered_tilt: Optional pair of NGS/NGS and science/NGS
                covariances in mas², shaped (2*N, 2*N) and (S, 2, 2*N).
                Supply this pair to compute the radial variance breakdown.
        """

        science_tilt: NDArray
        filtered_tilt: NDArray
        science_filtered_tilt: NDArray
        filtered_coma: NDArray
        filtered_tilt_coma: NDArray
        science_filtered_coma: NDArray
        unfiltered_tilt: tuple[NDArray, NDArray] | None = None

    @staticmethod
    def solve_control(
        *,
        reconstructor_covariances: LoBlurModel.ReconstructorCovariances | None,
        sensing_gains: u.Quantity,
        controller: FixedGainIntegrator,
    ) -> TipTiltControl:
        """Solve the reconstructor and validate both feedback responses.

        Args:
            reconstructor_covariances: Atmospheric covariances and noise prior
                for the reconstructor. One NGS uses identity weights.
            sensing_gains: One dimensionless gain per NGS.
            controller: Integrator used to check the stability of actual and
                effective feedback.

        Returns:
            The reconstructor, actual feedback and scalar feedback response.

        Raises:
            ValueError: If reconstruction inputs or feedback are invalid.
        """
        if sensing_gains.ndim != 1 or not sensing_gains.size:
            raise ValueError("sensing gains must be a nonempty NGS vector")

        ngs_count = len(sensing_gains)
        if ngs_count == 1:
            reconstructor = np.eye(2, dtype=controller.dtype)
        else:
            if reconstructor_covariances is None:
                raise ValueError(
                    "multiple NGS require atmospheric reconstruction covariances"
                )
            covariances = reconstructor_covariances
            if covariances.ngs_covariance.shape != (2 * ngs_count, 2 * ngs_count):
                raise ValueError("reconstructor covariance must have two axes per NGS")
            reconstructor = lo_reconstructor(
                covariances.ngs_covariance.to_value(u.mas**2),
                covariances.centre_ngs_covariance.to_value(u.mas**2),
                covariances.noise_prior.to_value(u.mas**2),
                dtype=controller.dtype,
            )
        return TipTiltControl(
            reconstructor=reconstructor * u.one,
            sensing_gains=sensing_gains,
            controller=controller,
        )

    @dataclass(frozen=True, kw_only=True)
    class Result:
        """Closed-loop terms and applied angular displacement distribution."""

        terms: TiltCommandCovariances
        residual_covariance: TiltResidualCovariances
        displacement_distribution: (
            LowOrderDistribution
            | SampledCentroidErrorDistribution
            | FourierCentroidErrorDistribution
        )
        error_breakdown: TiltErrorBreakdown | None = None
        control: TipTiltControl | None = None
        sensing: LoSensingDiagnostics | None = None

    def compute_blur(
        self,
        *,
        control: TipTiltControl,
        covariance_blocks: LoBlurModel.CovarianceBlocks,
        sensing_variances: u.Quantity,
        coma_responses: NDArray,
    ) -> LoBlurModel.Result:
        """Return the command terms, residual covariance and angular blur.

        Supply covariance blocks evaluated at the control solution's scalar
        feedback strengths, measurement-noise variances in mas², and a
        (star, coma order) array of sensing responses in mas per nm OPD.
        """
        terms, residual, error_breakdown = self._field_covariances(
            control, covariance_blocks, sensing_variances, coma_responses
        )
        return self._result_from_field_covariances(control, terms, residual, error_breakdown)

    def _result_from_field_covariances(self, control, terms, residual, error_breakdown):
        return self.Result(
            terms=terms,
            residual_covariance=residual,
            displacement_distribution=self.displacement_distribution(
                control, residual.noiseless, residual.command_noise
            ),
            error_breakdown=error_breakdown,
            control=control,
        )

    def _field_covariances(self, control, covariance_blocks, sensing_variances, coma_responses):
        terms, residual = _assemble_prediction_covariances(
            covariance_blocks, control, coma_responses, sensing_variances
        )
        error_breakdown = None
        if covariance_blocks.unfiltered_tilt is not None:
            ngs_tilt, science_ngs_tilt = covariance_blocks.unfiltered_tilt
            error_breakdown = tilt_error_breakdown(
                control=control,
                terms=terms,
                residual=residual,
                ngs_tilt=ngs_tilt,
                science_ngs_tilt=science_ngs_tilt,
                dtype=self.dtype,
            )
        return terms, residual, error_breakdown

    def displacement_distribution(
        self, control: TipTiltControl, noiseless: u.Quantity, command_noise: u.Quantity
    ) -> (
        LowOrderDistribution
        | SampledCentroidErrorDistribution
        | FourierCentroidErrorDistribution
    ):
        """Form the blur from a solved or restored loop.

        Supply noiseless (science, 2, 2) and command-noise (2, 2)
        covariances in angular-squared units.
        """
        raise TypeError(
            "Use predict() or select a displacement model for a solved loop."
        )


@dataclass(frozen=True, kw_only=True)
class GaussianBlurModel(LoBlurModel):
    """Represent the combined residual as one centred Gaussian."""

    dtype: DTypeLike = np.float32

    def displacement_distribution(self, control, noiseless, command_noise):
        """Form a Gaussian with the total residual covariance."""
        return LowOrderDistribution(
            weights=np.ones(1, dtype=self.dtype),
            covariances=(noiseless + command_noise)[:, None],
            dtype=self.dtype,
        )


@dataclass(frozen=True, kw_only=True)
class SampledCentroidErrorBlurModel(LoBlurModel):
    """Propagate sampled centroid error through the solved loop.

    Attributes:
        sample_noise: For a requested sample count, yield one (frames, 2)
            history of angular errors in mas per guide star.
        frames: Number of retained frames after the loop settles.
    """

    dtype: DTypeLike = np.float32

    sample_noise: Callable[[int], Iterable[NDArray]]
    frames: int

    def displacement_distribution(
        self,
        control,
        noiseless,
        command_noise,
    ) -> SampledCentroidErrorDistribution:
        """Propagate one angular centroid error history per NGS through the loop.

        Request the retained frames plus the initial settling interval. Use the
        actual feedback matrix and discard the initial zero-history transient.
        """
        controller = control.controller
        transition = integrator_transition(
            control.feedback, controller.gain, controller.delay
        )
        discard = 512
        while np.linalg.norm(np.linalg.matrix_power(transition, discard), 2) > 1e-10:
            discard *= 2
        driving = np.zeros((self.frames + discard, 2))
        for block, error in zip(
            control.reconstructor_blocks, self.sample_noise(len(driving)), strict=True
        ):
            error = np.asanyarray(error)
            if (
                isinstance(error, u.Quantity)
                or error.shape != driving.shape
                or error.dtype.kind not in "fiu"
                or not np.isfinite(error).all()
            ):
                raise ValueError(
                    "Supply one finite real array of shape (frames, 2) in mas per NGS."
                )
            driving += error @ block.T
        displacements = -filter_input(
            driving.T[:, None], control.feedback, controller.gain, controller.delay
        )[:, 0, discard:].T
        return SampledCentroidErrorDistribution(
            noiseless_covariance=noiseless,
            noise_displacements=displacements * u.mas,
            noise_covariance=command_noise,
            dtype=self.dtype,
        )


@dataclass(frozen=True, kw_only=True)
class FourierCentroidErrorBlurModel(LoBlurModel):
    """Propagate the joint centroid-error distributions through the solved loop.

    Attributes:
        tables: Fourier tables of centred, independent centroid errors, one per
            guide star in reconstructor order. The science FFT grid is supplied
            when the distribution is rendered.
    """

    dtype: DTypeLike = np.float32

    tables: tuple[CentroidErrorFourierTable, ...]

    def __post_init__(self):
        super().__post_init__()
        tables = tuple(self.tables)
        if not tables or not all(
            isinstance(table, CentroidErrorFourierTable) for table in tables
        ):
            raise TypeError("Supply one CentroidErrorFourierTable per guide star.")
        object.__setattr__(self, "tables", tables)

    def displacement_distribution(
        self,
        control,
        noiseless,
        command_noise,
    ) -> FourierCentroidErrorDistribution:
        """Form the noise law from the actual loop and target covariance in mas²."""
        if len(self.tables) != len(control.reconstructor_blocks):
            raise ValueError(
                "Supply one centroid-error Fourier table per reconstructor block."
            )
        target = _noise_covariance(command_noise, "command_noise")
        return FourierCentroidErrorDistribution(
            noiseless_covariance=noiseless,
            noise_covariance=target,
            tables=self.tables,
            responses=_matched_responses(control, self.tables, target.value),
            dtype=self.dtype,
        )


def _assemble_prediction_covariances(
    covariance: LoBlurModel.CovarianceBlocks,
    control: TipTiltControl,
    coma_responses: NDArray,
    sensing_variances: u.Quantity,
) -> tuple[TiltCommandCovariances, TiltResidualCovariances]:
    """Contract the filtered signals and propagate measurement noise."""
    projectors = control.scalar_feedback.projectors
    reconstructors = control.reconstructor_blocks
    if coma_responses.ndim != 2 or coma_responses.shape[0] != len(reconstructors):
        raise ValueError("coma_responses must have shape (NGS, coma orders).")
    signals = len(reconstructors) * len(projectors)
    coma_axes = 2 * coma_responses.shape[1]
    science_shape = np.shape(covariance.science_tilt)
    if len(science_shape) != 3 or science_shape[1:] != (2, 2) or not science_shape[0]:
        raise ValueError("science_tilt must have nonempty shape (science, 2, 2).")
    science = science_shape[0]
    for name, shape in (
        ("filtered_tilt", (2 * signals, 2 * signals)),
        ("science_filtered_tilt", (2 * science, 2 * signals)),
        ("filtered_coma", (coma_axes * signals, coma_axes * signals)),
        ("filtered_tilt_coma", (2 * signals, coma_axes * signals)),
        ("science_filtered_coma", (2 * science, coma_axes * signals)),
    ):
        if np.shape(getattr(covariance, name)) != shape:
            raise ValueError(f"{name} must have shape {shape}.")
    tilt = np.einsum("pab,gbc->gpac", projectors, reconstructors).reshape(-1, 2, 2)
    gains = np.repeat(control.sensing_gains.value, len(projectors))
    responses = np.repeat(coma_responses, len(projectors), axis=0)
    coma = (tilt[:, :, None, :] * responses[:, None, :, None]).reshape(
        signals, 2, coma_axes
    )
    filtered_tilt = covariance.filtered_tilt.reshape(signals, 2, signals, 2)
    filtered_coma = covariance.filtered_coma.reshape(
        signals, coma_axes, signals, coma_axes
    )
    tilt_coma = covariance.filtered_tilt_coma.reshape(signals, 2, signals, coma_axes)
    science_tilt = covariance.science_filtered_tilt.reshape(science, 2, signals, 2)
    science_coma = covariance.science_filtered_coma.reshape(
        science, 2, signals, coma_axes
    )

    dtype = control.reconstructor.dtype
    atmospheric_command = np.zeros((2, 2), dtype=dtype)
    ho_command = np.zeros_like(atmospheric_command)
    atmospheric_ho_command = np.zeros_like(atmospheric_command)
    science_atmospheric_command = np.zeros_like(covariance.science_tilt)
    science_ho_command = np.zeros_like(science_atmospheric_command)
    # Apply the gain product before contraction. Reassociating these products
    # can turn a zero atmospheric residual into a negative one in float32.
    for i, left in enumerate(tilt):
        left_coma = coma[i]
        gain = gains[i]
        science_atmospheric_command += gain * science_tilt[:, :, i, :] @ left.T
        science_ho_command += science_coma[:, :, i, :] @ left_coma.T
        for j, right in enumerate(tilt):
            right_coma = coma[j].T
            atmospheric_command += (
                (gain * gains[j]) * left @ filtered_tilt[i, :, j, :] @ right.T
            )
            ho_command += left_coma @ filtered_coma[i, :, j, :] @ right_coma
            atmospheric_ho_command += gain * left @ tilt_coma[i, :, j, :] @ right_coma

    terms = TiltCommandCovariances(
        science_tilt=covariance.science_tilt * u.mas**2,
        atmospheric_command=atmospheric_command * u.mas**2,
        science_atmospheric_command=science_atmospheric_command * u.mas**2,
        ho_command=ho_command * u.mas**2,
        atmospheric_ho_command=atmospheric_ho_command * u.mas**2,
        science_ho_command=science_ho_command * u.mas**2,
    )
    residual = assemble_tilt_residual_covariances(
        terms, command_noise=control.command_noise_covariance(sensing_variances)
    )
    _check_prediction_covariances(terms, residual)
    return terms, residual


def _check_prediction_covariances(
    terms: TiltCommandCovariances, residual: TiltResidualCovariances
) -> None:
    """Validate the assembled physical covariances at the prediction precision."""
    for name, covariance in (
        ("science_tilt_covariance", terms.science_tilt),
        ("atmospheric_command_covariance", terms.atmospheric_command),
        ("ho_command_covariance", terms.ho_command),
        ("atmospheric_residual_covariance", residual.atmospheric_residual),
    ):
        LoBlurModel.validate_covariance(covariance.value, name)
    if np.linalg.eigvalsh(residual.noiseless.value).min() < -1e-8:
        raise ValueError("noiseless covariance is not positive semidefinite")
    LoBlurModel.validate_covariance(
        residual.command_noise.value, "noise_command_covariance"
    )
    LoBlurModel.validate_covariance(residual.total.value, "total_covariance")
