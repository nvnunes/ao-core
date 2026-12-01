"""Closed-loop tip–tilt solve and angular displacement models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
from astropy import units as u
from numpy.typing import ArrayLike, DTypeLike, NDArray

from .._units import validate_float_dtype
from ..control import (
    FixedGainIntegrator,
    TipTiltControl,
    filter_input,
    integrator_transition,
)
from ..reconstruction import lo_reconstructor
from ..residual import (
    TiltCommandCovariances,
    TiltResidualCovariances,
    assemble_tilt_residual_covariances,
)
from ._distribution import (
    LowOrderDistribution,
    NumericalLowOrderDistribution,
    _readonly_array,
    _validate_mixture_weights,
)
from ._fourier_centroid_error import (
    CentroidErrorFourierTable,
    FourierCentroidErrorDistribution,
    _matched_responses,
    _noise_covariance,
)


@dataclass(frozen=True, kw_only=True)
class LoBlurModel(ABC):
    """Solve closed-loop tilt and form an angular displacement distribution.

    Use `solve_control()` before obtaining the covariance blocks at its
    scalar feedback strengths. Then use `compute_blur()` to contract those
    blocks and form the distribution.

    Attributes:
        dtype: Float32 or float64 precision for the output distribution.
            The controller determines the calculation precision.
    """

    dtype: DTypeLike = np.float32

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_float_dtype(self.dtype))

    @staticmethod
    def validate_covariance(matrix: NDArray, name: str) -> None:
        """Require a finite, symmetric covariance with the model's PSD tolerance."""
        tolerance = max(1e-10, 32 * np.finfo(matrix.dtype).eps)
        if (
            not np.isfinite(matrix).all()
            or not np.allclose(matrix, matrix.swapaxes(-1, -2), rtol=tolerance, atol=1e-8)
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
        """

        science_tilt: NDArray
        filtered_tilt: NDArray
        science_filtered_tilt: NDArray
        filtered_coma: NDArray
        filtered_tilt_coma: NDArray
        science_filtered_coma: NDArray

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
            LowOrderDistribution | NumericalLowOrderDistribution | FourierCentroidErrorDistribution
        )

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
        terms, residual = _assemble_prediction_covariances(
            covariance_blocks, control, coma_responses, sensing_variances
        )
        return self.Result(
            terms=terms,
            residual_covariance=residual,
            displacement_distribution=self.displacement_distribution(
                control, residual.noiseless, residual.command_noise
            ),
        )

    @abstractmethod
    def displacement_distribution(
        self, control: TipTiltControl, noiseless: u.Quantity, command_noise: u.Quantity
    ) -> LowOrderDistribution | NumericalLowOrderDistribution | FourierCentroidErrorDistribution:
        """Form the blur from a solved or restored loop.

        Supply noiseless (science, 2, 2) and command-noise (2, 2)
        covariances in angular-squared units.
        """


@dataclass(frozen=True, kw_only=True)
class GaussianBlurModel(LoBlurModel):
    """Represent the combined residual as one centred Gaussian."""

    def displacement_distribution(self, control, noiseless, command_noise):
        """Form a Gaussian with the total residual covariance."""
        return _gaussian_distribution(noiseless, command_noise, dtype=self.dtype)


@dataclass(frozen=True, kw_only=True)
class DualGaussianBlurModel(LoBlurModel):
    """Represent the angular blur as two centred Gaussian components.

    Attributes:
        weights: Two positive weights summing to one.
        noise_scales: Two positive noise covariance scales with weighted mean one.
    """

    weights: ArrayLike
    noise_scales: ArrayLike

    def __post_init__(self):
        super().__post_init__()
        weights = _readonly_array(
            self.weights, dtype=self.dtype, label="mixture weights", ndim=1
        )
        scales = _readonly_array(
            self.noise_scales, dtype=self.dtype, label="noise covariance scales", ndim=1
        )
        if weights.shape != (2,) or scales.shape != (2,):
            raise ValueError("Dual Gaussian blur requires two weights and two noise scales.")
        _validate_mixture_weights(weights)
        self.validate_noise_scales(weights, scales)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "noise_scales", scales)

    @staticmethod
    def validate_noise_scales(weights: NDArray, scales: NDArray) -> None:
        """Check that the supplied positive noise scales preserve total covariance."""
        tolerance = max(1e-10, 32 * np.finfo(scales.dtype).eps)
        if np.any(scales <= 0) or not np.isclose(weights @ scales, 1, rtol=tolerance):
            raise ValueError("noise mixture must preserve covariance")

    def displacement_distribution(self, control, noiseless, command_noise):
        """Add the noiseless covariance to each scaled noise component."""
        return _gaussian_distribution(
            noiseless, command_noise, dtype=self.dtype,
            weights=self.weights, noise_scales=self.noise_scales,
        )


@dataclass(frozen=True, kw_only=True)
class NumericalBlurModel(LoBlurModel):
    """Propagate sampled centroid error through the solved loop.

    Attributes:
        sample_noise: For a requested sample count, yield one (frames, 2)
            history of angular errors in mas per guide star.
        frames: Number of retained frames after the loop settles.
    """

    sample_noise: Callable[[int], Iterable[NDArray]]
    frames: int

    def displacement_distribution(
        self, control, noiseless, command_noise,
    ) -> NumericalLowOrderDistribution:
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
                raise ValueError("Supply one finite real array of shape (frames, 2) in mas per NGS.")
            driving += error @ block.T
        displacements = -filter_input(
            driving.T[:, None], control.feedback, controller.gain, controller.delay
        )[:, 0, discard:].T
        return NumericalLowOrderDistribution(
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

    tables: tuple[CentroidErrorFourierTable, ...]

    def __post_init__(self):
        super().__post_init__()
        tables = tuple(self.tables)
        if not tables or not all(isinstance(table, CentroidErrorFourierTable) for table in tables):
            raise TypeError("Supply one CentroidErrorFourierTable per guide star.")
        object.__setattr__(self, "tables", tables)

    def displacement_distribution(
        self, control, noiseless, command_noise,
    ) -> FourierCentroidErrorDistribution:
        """Form the noise law from the actual loop and target covariance in mas²."""
        if len(self.tables) != len(control.reconstructor_blocks):
            raise ValueError("Supply one centroid-error Fourier table per reconstructor block.")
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
    filtered_coma = covariance.filtered_coma.reshape(signals, coma_axes, signals, coma_axes)
    tilt_coma = covariance.filtered_tilt_coma.reshape(signals, 2, signals, coma_axes)
    science_tilt = covariance.science_filtered_tilt.reshape(science, 2, signals, 2)
    science_coma = covariance.science_filtered_coma.reshape(science, 2, signals, coma_axes)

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
    LoBlurModel.validate_covariance(residual.command_noise.value, "noise_command_covariance")
    LoBlurModel.validate_covariance(residual.total.value, "total_covariance")


def _gaussian_distribution(
    noiseless: u.Quantity,
    command_noise: u.Quantity,
    *,
    dtype: DTypeLike,
    weights: ArrayLike = (1.0,),
    noise_scales: ArrayLike = (1.0,),
) -> LowOrderDistribution:
    """Use one Gaussian by default or apply supplied noise mixture coefficients."""
    weights = np.asarray(weights, dtype=dtype)
    scales = np.asarray(noise_scales, dtype=dtype)
    return LowOrderDistribution(
        weights=weights,
        covariances=noiseless[:, None] + scales[None, :, None, None] * command_noise,
        dtype=dtype,
    )
