"""Atmospheric and residual-coma preparation for calculated LO prediction.

Physical pupil coordinates and configured LGS footprints feed the reference
spectral calculation. Preparation is independent of the NGS asterism; the
solved LO feedback strengths enter when evaluating filtered covariances.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import units as u
from scipy.fft import rfft2

from ..atmosphere import frozen_flow_frequency, von_karman_spectrum
from ..config import AtmosphereConfig, Configuration
from ..control import FixedGainIntegrator, scalar_integrator_transfer
from ..ho._common import project_common_correction
from ..pupil import LocalCubicPupilResponse
from ..reconstruction import modal_covariance_blocks
from ..residual import wind_aligned_tilt_covariance
from ._optics import _PupilModes

_TILT_FREQUENCY_ORDER = 24
_TILT_TRANSVERSE_ORDER = 12
_TILT_TRANSVERSE_LIMIT = 2.0
_ARCSEC_TO_RAD = u.arcsec.to(u.rad)


@dataclass(frozen=True)
class _ComaLayer:
    """Prepared frozen-flow frequencies, spectral weights and HO correction."""

    height: float
    frequency: np.ndarray
    weight: np.ndarray
    correction: np.ndarray


@dataclass(frozen=True)
class _ComaFourierResponse:
    """Fixed pupil responses and per-layer frozen-flow frequencies."""

    kx: np.ndarray
    ky: np.ndarray
    tilt: np.ndarray
    coma: np.ndarray
    frequencies: tuple[np.ndarray, ...]


def _coma_frequency_mask(configuration):
    side = configuration.coma_grid_size
    pitch = configuration.coma_grid_width / side
    fx = np.fft.rfftfreq(side, pitch)[None, :]
    fy = np.fft.fftfreq(side, pitch)[:, None]
    mask = (fx * fx + fy * fy < configuration.coma_frequency_cutoff**2) & ((fx != 0) | (fy != 0))
    return fx, fy, mask


def _deposit(weights, coordinates, size, width):
    """Deposit sampled modal weights with the reference bilinear convention."""
    positions = coordinates * size / width
    lower = np.floor(positions).astype(int)
    fraction = positions - lower
    result = np.zeros((len(weights), size, size), dtype=weights.dtype)
    for dx in (0, 1):
        for dy in (0, 1):
            factor = (fraction[:, 0] if dx else 1 - fraction[:, 0]) * (
                fraction[:, 1] if dy else 1 - fraction[:, 1]
            )
            index = ((lower[:, 1] + dy) % size) * size + (lower[:, 0] + dx) % size
            for k, row in enumerate(weights):
                result[k] += np.bincount(
                    index, row * factor, minlength=size * size
                ).reshape(size, size)
    return result


class ResidualComaCovarianceModel:
    """Evaluate coma and tilt–coma covariances in the common HO residual.

    Supply prepared pupil modes, the atmosphere projected to the observing
    zenith angle, the physical HO configuration at that angle, and the LO
    controller. Share the Fourier response from `prepare_response()` across
    zenith angles. A caller restoring prepared layers may supply their weights
    and corrections in layer order and reuse the same Fourier response.
    """

    grid_width = Configuration.coma_grid_width

    @staticmethod
    def prepare_response(
        pupil: _PupilModes, configuration: Configuration
    ) -> _ComaFourierResponse:
        """Prepare reusable pupil mode and wind response arrays for residual coma.

        Supply the result of `prepare_pupil_modes()` and the nominal physical
        configuration. Pass the returned response into the constructor for
        each projected atmosphere.
        """
        atmosphere = configuration.atmosphere
        phase_wavelength = float(atmosphere.reference_wavelength.to_value(u.m))
        size, width = configuration.coma_grid_size, configuration.coma_grid_width
        fx, fy, mask = _coma_frequency_mask(configuration)
        y, x = mask.nonzero()
        kx, ky = fx[0, x], fy[y, 0]
        tilt = rfft2(
            _deposit(pupil.tilt.astype(np.float64), pupil.coordinates, size, width)
        ).conj()[:, mask]
        coma = pupil.coma.T / len(pupil.coma) * phase_wavelength / (2 * np.pi) * 1e9
        coma = rfft2(
            _deposit(coma.astype(np.float64), pupil.coordinates, size, width)
        ).conj()[:, mask]

        frequencies = tuple(
            frozen_flow_frequency(kx, ky, speed, angle)
            for speed, angle in zip(
                atmosphere.wind_speeds.to_value(u.m / u.s),
                atmosphere.wind_directions.to_value(u.rad),
                strict=True,
            )
        )
        return _ComaFourierResponse(kx, ky, tilt, coma, frequencies)

    def __init__(
        self,
        pupil: _PupilModes,
        atmosphere: AtmosphereConfig,
        configuration: Configuration,
        controller: FixedGainIntegrator,
        fourier: _ComaFourierResponse,
        *,
        inversion_floor: float = 1e-12,
        estimator_regularization: float = 0.0,
        weights: np.ndarray | None = None,
        corrections: np.ndarray | None = None,
    ):
        # Preserve the reference calculation precision, including cached state.
        self.dtype = np.dtype(np.float64)
        self.controller = controller
        self.grid_width = configuration.coma_grid_width
        self.kx, self.ky = fourier.kx, fourier.ky
        self.tilt, self.coma = fourier.tilt, fourier.coma
        if (weights is None) != (corrections is None):
            raise ValueError("Supply both prepared coma weights and corrections.")
        if weights is None:
            self.layers = self._prepare_layers(
                pupil,
                atmosphere,
                configuration,
                fourier,
                inversion_floor,
                estimator_regularization,
            )
        else:
            self.layers = tuple(
                _ComaLayer(float(height), frequency, weight, correction)
                for height, frequency, weight, correction in zip(
                    atmosphere.layer_heights.to_value(u.m),
                    fourier.frequencies,
                    weights,
                    corrections,
                    strict=True,
                )
            )

    def _prepare_layers(
        self,
        pupil,
        atmosphere,
        configuration,
        fourier,
        inversion_floor,
        estimator_regularization,
    ):
        wavelength = configuration.atmosphere.reference_wavelength.to_value(u.m)
        modes = pupil.coma * (wavelength * 1e9 / (2 * np.pi * len(pupil.coordinates)))
        corrections = project_common_correction(
            configuration,
            pupil.coordinates,
            modes,
            self.kx,
            self.ky,
            self.grid_width,
            inversion_floor=inversion_floor,
            estimator_regularization=estimator_regularization,
        )
        density = von_karman_spectrum(
            self.kx,
            self.ky,
            float(atmosphere.fried_parameter.to_value(u.m)),
            float(atmosphere.outer_scale.to_value(u.m)),
        )
        density *= np.where(self.kx == 0, 1.0, 2.0) / self.grid_width**2
        return tuple(
            _ComaLayer(float(height), frequency, density * fraction, correction)
            for height, fraction, frequency, correction in zip(
                atmosphere.layer_heights.to_value(u.m),
                atmosphere.layer_weights.value,
                fourier.frequencies,
                corrections,
                strict=True,
            )
        )

    def filtered_covariances(self, stars, science, strengths):
        """Return filtered coma, science tilt–coma and filtered tilt–coma blocks.

        Supply Cartesian NGS and science positions in arcseconds and scalar
        feedback strengths. Coma axes are ordered by star, strength, radial
        order (3, 5, 7) and x/y. Tilt axes are ordered by position, strength
        for filtered tilt, then x/y. Blocks carry nm² OPD or mas times nm OPD.
        """
        tilt_axes = 2 * len(stars) * len(strengths)
        coma_axes = 6 * len(stars) * len(strengths)
        science_axes = 2 * len(science)
        coma_covariance = np.zeros((coma_axes, coma_axes), dtype=self.dtype)
        cross_covariance = np.zeros(
            (science_axes + tilt_axes, coma_axes), dtype=self.dtype
        )

        def phase(points, height):
            return np.exp(
                2j
                * np.pi
                * height
                * _ARCSEC_TO_RAD
                * (points[:, :1] * self.kx + points[:, 1:] * self.ky)
            )

        for layer in self.layers:
            t = phase(stars, layer.height)[:, None] * self.tilt[None]
            ts = phase(science, layer.height)[:, None] * self.tilt[None]
            c = (
                phase(stars, layer.height)[:, None] * self.coma[None]
                - layer.correction[None]
            )
            z = np.exp(-2j * np.pi * layer.frequency / self.controller.frame_rate.value)
            scalar = np.array(
                [
                    scalar_integrator_transfer(
                        z, b, self.controller.gain, self.controller.delay
                    )
                    for b in strengths
                ]
            )
            filtered_tilt = (t[:, None] * scalar[None, :, None]).reshape(tilt_axes, -1)
            filtered_coma = (c[:, None] * scalar[None, :, None]).reshape(coma_axes, -1)
            targets = np.vstack((ts.reshape(science_axes, -1), filtered_tilt))
            coma, cross = modal_covariance_blocks(
                filtered_coma, targets, layer.weight, real_contraction=True
            )
            coma_covariance += coma
            cross_covariance += cross
        return (
            coma_covariance,
            cross_covariance[:science_axes],
            cross_covariance[science_axes:],
        )


class AtmosphericTiltCovarianceModel:
    """Integrate wind-aligned atmospheric tilt covariance at one zenith angle.

    Supply the projected atmosphere, the LO controller and the pupil response
    from `prepare_response()`. The pupil response can be reused across zenith
    angles.
    """

    @staticmethod
    def prepare_response(
        pupil: _PupilModes, *, fft_size: int = Configuration.tilt_fft_size,
    ) -> LocalCubicPupilResponse:
        """Prepare tilt Fourier weights on the requested padded FFT grid."""
        images = np.zeros((2, *pupil.amplitude.shape))
        side = len(pupil.amplitude)
        images[:, pupil.illuminated % side, pupil.illuminated // side] = pupil.tilt
        return LocalCubicPupilResponse(
            images, pitch_m=pupil.pitch, fft_size=fft_size
        )

    def __init__(
        self,
        atmosphere: AtmosphereConfig,
        controller: FixedGainIntegrator,
        response: LocalCubicPupilResponse,
    ):
        self.atmosphere = atmosphere
        self.controller = controller
        self.response = response

    def joint_tilt(self, positions, strengths):
        """Return the joint tilt covariance in mas² for directions in arcseconds.

        The result flattens direction, unfiltered followed by the supplied
        scalar feedback strengths, then x/y on both axes.
        """
        return wind_aligned_tilt_covariance(
            self.atmosphere,
            positions * u.arcsec,
            self.response,
            self.controller,
            strengths,
            frequency_order=_TILT_FREQUENCY_ORDER,
            transverse_order=_TILT_TRANSVERSE_ORDER,
            transverse_limit=_TILT_TRANSVERSE_LIMIT,
        ).value.astype(np.float64)
