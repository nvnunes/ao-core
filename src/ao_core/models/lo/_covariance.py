"""Atmospheric and residual-coma preparation for calculated LO prediction.

Physical pupil coordinates and configured LGS footprints feed the reference
spectral calculation. Preparation is independent of the NGS asterism; the
solved LO feedback strengths enter when evaluating filtered covariances.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np
from astropy import units as u
from scipy.fft import rfft2

from ..atmosphere import frozen_flow_frequency, von_karman_spectrum
from ..config import AtmosphereConfig, Configuration
from ..control import (
    FixedGainIntegrator,
    polc_transfer,
    scalar_integrator_transfer,
)
from ..pupil import LocalCubicPupilResponse, sampled_pupil_fourier
from ..reconstruction import (
    factor_modal_covariance,
    modal_covariance_blocks,
)
from ..residual import wind_aligned_tilt_covariance
from ..sensing import lgs_footprint_phase, modal_lgs_response
from ._optics import _PupilModes

_LGS_MAX_RADIAL_ORDER = 9
_COMA_GRID_SIDE = 1024
_COMA_GRID_WIDTH = 128.0
_COMA_FREQUENCY_CUTOFF = 1.6
_TILT_FOURIER_SIDE = 4096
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
    """Fixed pupil responses and per-layer wind and HO controller terms."""

    kx: np.ndarray
    ky: np.ndarray
    tilt: np.ndarray
    coma: np.ndarray
    lgs_modes: np.ndarray
    wind_response: tuple[tuple[np.ndarray, np.ndarray], ...]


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


def _lgs_modal_weights(pupil, phase_wavelength, diameter):
    """Project phase onto ideal LGS modes, excluding piston and tip/tilt."""
    xy = pupil.coordinates
    radius = np.hypot(xy[:, 0], xy[:, 1]) / (diameter / 2)
    angle = np.arctan2(xy[:, 1], xy[:, 0])
    modes = [np.ones(len(xy)), xy[:, 0], xy[:, 1]]
    for n in range(2, _LGS_MAX_RADIAL_ORDER + 1):
        for m in range(-n, n + 1, 2):
            radial = np.zeros(len(xy))
            for k in range((n - abs(m)) // 2 + 1):
                radial += (
                    (-1) ** k
                    * factorial(n - k)
                    / (
                        factorial(k)
                        * factorial((n + abs(m)) // 2 - k)
                        * factorial((n - abs(m)) // 2 - k)
                    )
                    * radius ** (n - 2 * k)
                )
            modes.append(
                radial * (np.cos(m * angle) if m >= 0 else np.sin(abs(m) * angle))
            )
    basis, _ = np.linalg.qr(np.stack(modes, axis=1), mode="reduced")
    if basis.shape[1] != len(modes):
        raise ValueError("Pupil cannot resolve the retained LGS modal basis")
    return basis[:, 3:].T / np.sqrt(len(xy)) * phase_wavelength / (2 * np.pi) * 1e9


class ResidualComaCovarianceModel:
    """Evaluate coma and tilt–coma covariances in the common HO residual.

    Supply prepared pupil modes, the atmosphere projected to the observing
    zenith angle, its airmass, the physical HO configuration, and the LO
    controller. Share the Fourier response from `prepare_response()` across
    zenith angles. A caller restoring prepared layers may supply their weights
    and corrections in layer order and reuse the same Fourier response.
    """

    @staticmethod
    def prepare_response(
        pupil: _PupilModes, configuration: Configuration
    ) -> _ComaFourierResponse:
        """Prepare reusable modal and wind response arrays for residual coma.

        Supply the result of `prepare_pupil_modes()` and the nominal physical
        configuration. Pass the returned response into the constructor for
        each projected atmosphere.
        """
        atmosphere = configuration.atmosphere
        phase_wavelength = float(atmosphere.reference_wavelength.to_value(u.m))
        lgs_modes = _lgs_modal_weights(
            pupil,
            phase_wavelength,
            float(configuration.telescope.diameter.to_value(u.m)),
        )
        size, width = _COMA_GRID_SIDE, _COMA_GRID_WIDTH
        fy, fx = np.meshgrid(
            np.fft.fftfreq(size, width / size),
            np.fft.rfftfreq(size, width / size),
            indexing="ij",
        )
        mask = (fx * fx + fy * fy < _COMA_FREQUENCY_CUTOFF**2) & ((fx != 0) | (fy != 0))
        kx, ky = fx[mask], fy[mask]
        tilt = rfft2(
            _deposit(pupil.tilt.astype(np.float64), pupil.coordinates, size, width)
        ).conj()[:, mask]
        coma = pupil.coma.T / len(pupil.coma) * phase_wavelength / (2 * np.pi) * 1e9
        coma = rfft2(
            _deposit(coma.astype(np.float64), pupil.coordinates, size, width)
        ).conj()[:, mask]

        ho = configuration.high_order_loop
        wind_response = []
        for speed, angle in zip(
            atmosphere.wind_speeds.to_value(u.m / u.s),
            atmosphere.wind_directions.to_value(u.rad),
            strict=True,
        ):
            frequency = frozen_flow_frequency(kx, ky, speed, angle)
            transfer = polc_transfer(
                frequency,
                float(ho.gain.value),
                float(ho.frame_interval.to_value(u.s)),
                delay=int(ho.delay_frames),
            )
            wind_response.append((frequency, transfer))
        return _ComaFourierResponse(kx, ky, tilt, coma, lgs_modes, tuple(wind_response))

    def __init__(
        self,
        pupil: _PupilModes,
        atmosphere: AtmosphereConfig,
        configuration: Configuration,
        airmass: float | None,
        controller: FixedGainIntegrator,
        fourier: _ComaFourierResponse,
        *,
        weights: np.ndarray | None = None,
        corrections: np.ndarray | None = None,
    ):
        # Preserve the reference calculation precision, including cached state.
        self.dtype = np.dtype(np.float64)
        self.controller = controller
        self.kx, self.ky = fourier.kx, fourier.ky
        self.tilt, self.coma = fourier.tilt, fourier.coma
        if (weights is None) != (corrections is None):
            raise ValueError("Supply both prepared coma weights and corrections.")
        if weights is None:
            self.layers = self._prepare_layers(pupil, atmosphere, configuration, airmass, fourier)
        else:
            self.layers = tuple(
                _ComaLayer(float(height), frequency, weight, correction)
                for height, (frequency, _), weight, correction in zip(
                    atmosphere.layer_heights.to_value(u.m), fourier.wind_response,
                    weights, corrections, strict=True,
                )
            )

    def _prepare_layers(self, pupil, atmosphere, configuration, airmass, fourier):
        dtype = self.dtype
        complex_dtype = np.complex128
        sources, fitting = configuration.high_order_sources, configuration.fitting
        lasers = sources.directions.to_value(u.rad)
        beacon = float(sources.height.to_value(u.m)) * airmass
        heights = atmosphere.layer_heights.to_value(u.m)
        if np.any(heights >= beacon):
            raise ValueError("Atmospheric layers must lie below the LGS beacon")
        lenslets = configuration.high_order_lenslets
        offsets = (
            np.zeros((len(lasers), 2))
            if lenslets is None or lenslets.grid_offsets is None
            else lenslets.grid_offsets.to_value(u.m)
        )
        if offsets.shape != (len(lasers), 2):
            raise ValueError("LGS sensor-grid offsets must match the configured lasers")
        directions = fitting.directions.to_value(u.rad)
        weights = (
            np.full(len(directions), 1 / len(directions))
            if fitting.weights is None
            else fitting.weights.value
        )
        if np.any(weights < 0) or not np.isclose(np.sum(weights), 1):
            raise ValueError("Fitting weights must be nonnegative and sum to one")
        modes = fourier.lgs_modes
        size, width = _COMA_GRID_SIDE, _COMA_GRID_WIDTH
        density = von_karman_spectrum(
            self.kx,
            self.ky,
            float(atmosphere.fried_parameter.to_value(u.m)),
            float(atmosphere.outer_scale.to_value(u.m)),
        )
        density *= np.where(self.kx == 0, 1.0, 2.0) / width**2
        nlaser, nm = len(lasers), len(modes)
        cones = np.unique(1 - heights / beacon)
        images = np.zeros((nm, *pupil.amplitude.shape))
        side = len(pupil.amplitude)
        images[:, pupil.illuminated % side, pupil.illuminated // side] = modes
        evaluated = sampled_pupil_fourier(
            images,
            (side - 1) * pupil.pitch,
            cones[:, None] * self.kx,
            cones[:, None] * self.ky,
            fft_size=size,
        )
        projections = dict(
            zip(cones, evaluated.transpose(1, 0, 2).astype(complex_dtype), strict=True)
        )
        measured = np.zeros((nlaser * nm,) * 2, dtype=dtype)
        target = np.zeros((6, nlaser * nm), dtype=dtype)
        layers = []
        for height, fraction, (frequency, transfer) in zip(
            heights,
            atmosphere.layer_weights.value,
            fourier.wind_response,
            strict=True,
        ):
            cone = 1 - height / beacon
            phase = lgs_footprint_phase(
                self.kx, self.ky, height, lasers, cone=cone, offsets=offsets
            ).astype(complex_dtype)
            sensed = modal_lgs_response(projections[cone], phase)
            field = np.exp(
                2j
                * np.pi
                * height
                * (directions[:, :1] * self.kx + directions[:, 1:] * self.ky)
            ).astype(complex_dtype)
            desired = self.coma * (weights @ field)
            weight = (density * fraction).astype(dtype)
            cc, cross = modal_covariance_blocks(sensed, desired, weight)
            measured += cc
            target += cross
            layers.append((float(height), cone, phase, frequency, transfer, weight))
        inverse, _ = factor_modal_covariance((measured + measured.T) / 2)
        reconstruction = (target @ inverse).astype(dtype)
        prepared = []
        for height, cone, phase, frequency, transfer, weight in layers:
            kernels = reconstruction.reshape(6, nlaser, nm)
            correction = sum(
                kernels[:, g] @ projections[cone] * phase[g] for g in range(nlaser)
            )
            prepared.append(
                _ComaLayer(
                    height,
                    frequency,
                    weight,
                    (correction * transfer).astype(complex_dtype),
                )
            )
        return tuple(prepared)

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
        cross_covariance = np.zeros((science_axes + tilt_axes, coma_axes), dtype=self.dtype)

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
            filtered_tilt = (t[:, None] * scalar[None, :, None]).reshape(
                tilt_axes, -1
            )
            filtered_coma = (c[:, None] * scalar[None, :, None]).reshape(
                coma_axes, -1
            )
            targets = np.vstack((ts.reshape(science_axes, -1), filtered_tilt))
            coma, cross = modal_covariance_blocks(
                filtered_coma, targets, layer.weight, real_contraction=True
            )
            coma_covariance += coma
            cross_covariance += cross
        return coma_covariance, cross_covariance[:science_axes], cross_covariance[science_axes:]


class AtmosphericTiltCovarianceModel:
    """Integrate wind-aligned atmospheric tilt covariance at one zenith angle.

    Supply the projected atmosphere, the LO controller and the pupil response
    from `prepare_response()`. The pupil response can be reused across zenith
    angles.
    """

    @staticmethod
    def prepare_response(pupil: _PupilModes) -> LocalCubicPupilResponse:
        """Prepare tilt Fourier weights from `prepare_pupil_modes()`."""
        images = np.zeros((2, *pupil.amplitude.shape))
        side = len(pupil.amplitude)
        images[:, pupil.illuminated % side, pupil.illuminated // side] = pupil.tilt
        return LocalCubicPupilResponse(
            images, pitch_m=pupil.pitch, fft_size=_TILT_FOURIER_SIDE
        )

    def __init__(
        self, atmosphere: AtmosphereConfig, controller: FixedGainIntegrator,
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
