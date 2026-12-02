"""Response covariance contractions and residual covariance assembly."""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from astropy import units as u
from numpy.typing import DTypeLike

from ._field_covariance import FieldCovariance
from ._units import _input_dtype, _PhysicalRecord, _quantity
from ._wind_aligned import wind_aligned_tilt_covariance
from .control import TipTiltControl

__all__ = [
    "FieldCovariance",
    "TiltCommandCovariances",
    "TiltErrorBreakdown",
    "TiltResidualCovariances",
    "assemble_tilt_residual_covariances",
    "response_covariance",
    "source_minus_correction_covariance",
    "tilt_error_breakdown",
    "wind_aligned_tilt_covariance",
]


@dataclass(frozen=True, kw_only=True, eq=False)
class TiltCommandCovariances(_PhysicalRecord):
    """Science tilt and filtered command covariances in physical x/y order.

    Inputs are angular-squared quantities, stored in mas² at the precision of
    `science_tilt`. Terms involving science tilt have shape (science, 2, 2).
    Command-only terms have shape (2, 2). Cross covariances can be asymmetric.

    Attributes:
        science_tilt: Atmospheric tilt covariance at each science direction.
        atmospheric_command: Covariance of the command driven by sensed tilt.
        ho_command: Covariance of the command driven by sensed HO aberrations.
        atmospheric_ho_command: Cross covariance of the atmospheric command
            with the HO command, in that order.
        science_atmospheric_command: Cross covariance of science tilt with
            the atmospheric command, in that order.
        science_ho_command: Cross covariance of science tilt with the HO
            command, in that order.
    """

    science_tilt: u.Quantity
    atmospheric_command: u.Quantity
    ho_command: u.Quantity
    atmospheric_ho_command: u.Quantity
    science_atmospheric_command: u.Quantity
    science_ho_command: u.Quantity

    def __post_init__(self) -> None:
        _freeze_tilt_covariances(
            self, ("science_tilt", "science_atmospheric_command", "science_ho_command")
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class TiltResidualCovariances(_PhysicalRecord):
    """Assembled tip–tilt residual terms in mas² and physical x/y order.

    Attributes:
        atmospheric_residual: Residual atmospheric covariance at each science
            direction, with shape (science, 2, 2).
        ho_contribution: Signed change from HO-induced commands, including
            their cross covariances with the atmospheric residual. Same shape
            as `atmospheric_residual`.
        command_noise: Noise-driven command covariance of shape (2, 2),
            shared across the science directions.
    """

    atmospheric_residual: u.Quantity
    ho_contribution: u.Quantity
    command_noise: u.Quantity

    def __post_init__(self) -> None:
        _freeze_tilt_covariances(self, ("atmospheric_residual", "ho_contribution"))

    @property
    def noiseless(self) -> u.Quantity:
        """Return the sum of the atmospheric residual and HO contribution."""
        return self.atmospheric_residual + self.ho_contribution

    @property
    def total(self) -> u.Quantity:
        """Return the residual covariance including command noise at each direction."""
        return self.noiseless + self.command_noise


@dataclass(frozen=True, kw_only=True, eq=False)
class TiltErrorBreakdown(_PhysicalRecord):
    """Four radial variance contributions in mas², in science field order.

    Attributes:
        tilt_anisoplanatism: Residual variance for instantaneous correction.
        temporal_tilt: Signed change from instantaneous to actual correction.
        ho_tilt: Signed HO contribution, including its correlation with tilt.
        wfs_noise: Variance of the command driven by WFS measurement noise.
    """

    tilt_anisoplanatism: u.Quantity
    temporal_tilt: u.Quantity
    ho_tilt: u.Quantity
    wfs_noise: u.Quantity

    def __post_init__(self) -> None:
        dtype = _input_dtype(self.tilt_anisoplanatism, None)
        shape = np.shape(self.tilt_anisoplanatism)
        for item in fields(self):
            name = item.name
            values = _quantity(getattr(self, name), u.mas**2, name, 1, dtype=dtype)
            if values.shape != shape:
                raise ValueError("Tilt error terms must have matching science field lengths")
            object.__setattr__(self, name, values)


def _freeze_tilt_covariances(
    record: TiltCommandCovariances | TiltResidualCovariances,
    field_terms: tuple[str, ...],
) -> None:
    reference = getattr(record, field_terms[0])
    dtype = _input_dtype(reference, None)
    field_shape = np.shape(reference)[:1] + (2, 2)
    for item in fields(record):
        name = item.name
        shape = field_shape if name in field_terms else (2, 2)
        covariance = _quantity(
            getattr(record, name), u.mas**2, name, len(shape), dtype=dtype
        )
        if covariance.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
        object.__setattr__(record, name, covariance)


def assemble_tilt_residual_covariances(
    terms: TiltCommandCovariances, *, command_noise: u.Quantity
) -> TiltResidualCovariances:
    """Combine atmospheric tilt, HO-induced commands and command noise.

    The science tilt is reduced by the two filtered commands. The orientation
    of each cross covariance determines which transpose enters the result.
    The atmospheric and HO outputs are symmetrized to remove roundoff.
    Applications apply their own positive-semidefinite acceptance thresholds.

    Args:
        terms: Science tilt, filtered commands and their cross covariances.
        command_noise: Angular covariance of the noise-driven command,
            independent of atmospheric tilt and HO aberrations, with shape (2, 2).

    Returns:
        Atmospheric residual, signed HO contribution and command noise in mas².
    """
    science_atmospheric = terms.science_atmospheric_command.value
    atmospheric = source_minus_correction_covariance(
        terms.science_tilt.value,
        terms.atmospheric_command.value,
        science_atmospheric,
        science_atmospheric.swapaxes(-1, -2),
    )
    # Cov(t_atm - u_atm, u_HO) retains the argument order.
    residual_ho_cross = (
        terms.science_ho_command.value - terms.atmospheric_ho_command.value
    )
    ho_contribution = (
        terms.ho_command.value - residual_ho_cross - residual_ho_cross.swapaxes(-1, -2)
    )
    return TiltResidualCovariances(
        atmospheric_residual=((atmospheric + atmospheric.swapaxes(-1, -2)) / 2)
        * u.mas**2,
        ho_contribution=((ho_contribution + ho_contribution.swapaxes(-1, -2)) / 2)
        * u.mas**2,
        command_noise=command_noise,
    )


def tilt_error_breakdown(
    *,
    control: TipTiltControl,
    terms: TiltCommandCovariances,
    residual: TiltResidualCovariances,
    ngs_tilt: np.ndarray,
    science_ngs_tilt: np.ndarray,
    dtype: DTypeLike,
) -> TiltErrorBreakdown:
    """Split the radial tilt variance using instantaneous correction.

    Apply the delayed integrator's steady response to the same reconstructed
    NGS measurements. The temporal term is the signed difference between
    the actual and instantaneous residual variances.

    Args:
        control: Solved reconstructor, gains and effective feedback.
        terms: Applied covariance terms, including unfiltered science tilt.
        residual: Assembled atmospheric, HO and noise covariances.
        ngs_tilt: Unfiltered NGS covariance in mas², shape (2*N, 2*N).
        science_ngs_tilt: Unfiltered science–NGS covariance in mas², shape
            (science, 2, 2*N). Both NGS axes interleave x and y.
        dtype: Float32 or float64 output precision.

    Returns:
        Radial variance contributions in mas², one value per science position.
    """
    science_tilt = terms.science_tilt.value
    reconstructor = control.reconstructor.value
    axes = reconstructor.shape[1]
    if ngs_tilt.shape != (axes, axes) or science_ngs_tilt.shape != (
        len(science_tilt), 2, axes,
    ):
        raise ValueError("Unfiltered tilt covariances must match the science field and NGS")

    # The delayed integrator has DC gain equal to the inverse effective feedback.
    instantaneous = np.linalg.solve(
        control.scalar_feedback.effective_feedback,
        reconstructor * np.repeat(control.sensing_gains.value, 2),
    )
    cross = science_ngs_tilt @ instantaneous.T
    instantaneous_residual = source_minus_correction_covariance(
        science_tilt,
        instantaneous @ ngs_tilt @ instantaneous.T,
        cross,
        cross.swapaxes(-1, -2),
    )
    anisoplanatism = np.maximum(0, np.trace(instantaneous_residual, axis1=-2, axis2=-1))
    atmospheric = np.trace(residual.atmospheric_residual.value, axis1=-2, axis2=-1)
    ho = np.trace(residual.ho_contribution.value, axis1=-2, axis2=-1)
    noise = np.full(len(science_tilt), np.trace(residual.command_noise.value))
    return TiltErrorBreakdown(
        tilt_anisoplanatism=u.Quantity(anisoplanatism, u.mas**2, dtype=dtype),
        temporal_tilt=u.Quantity(atmospheric - anisoplanatism, u.mas**2, dtype=dtype),
        ho_tilt=u.Quantity(ho, u.mas**2, dtype=dtype),
        wfs_noise=u.Quantity(noise, u.mas**2, dtype=dtype),
    )


def response_covariance(
    left: np.ndarray, right: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Contract responses with a common Fourier sample axis at the end.

    This is the covariance of the left response with the right response.
    The weights include the layer spectrum and Fourier cell area. Complex
    conjugation applies to the right channels, retaining cross-term orientation.
    """
    return (left * weights) @ right.conj().swapaxes(-1, -2)


def source_minus_correction_covariance(
    source: np.ndarray,
    correction: np.ndarray,
    source_correction: np.ndarray,
    correction_source: np.ndarray,
) -> np.ndarray:
    """Assemble residual covariance from source, correction and both cross terms.

    Blocks have the same units, left and right axis order and lag convention.
    The two cross terms can differ at nonzero lag or between field directions.
    """
    return source + correction - source_correction - correction_source
