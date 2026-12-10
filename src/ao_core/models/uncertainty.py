"""Metric uncertainty results and preparation of explicit-grid reference optics."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
from astropy import units as u
from scipy.linalg import block_diag

from ao_core.dispatch import Backend, Precision, dispatch

from ._exposure import atmospheric_lags
from ._reference_psf import MeanPsf
from ._sampling_grid import SamplingSettings
from ._sensor import _CpuSensorPropagation
from ._sensor_metal import MpsSensorPropagation
from ._units import _PhysicalRecord
from .control import integrator_noise_lags
from .ho._modal import ModalHoCorrection, _required, project_modal_geometry
from .pupil import ARCSEC, make_pupil, optical_pupil
from .residual import FieldCovariance
from .sensing import diffraction_calibration, sensor_response

__all__ = [
    "MeanPsf",
    "SamplingSettings",
    "UncertaintyMetricPrediction",
]

_MAS_PER_RADIAN = 180 / np.pi * 3600000


@dataclass(frozen=True, eq=False)
class UncertaintyMetricPrediction(_PhysicalRecord):
    """Mean, variance and sampling uncertainty coefficient for one PSF metric.

    The reference mean has one value per point. Variance and coefficient
    have shape (exposure, point) and use the same mean for every exposure.
    """

    mean: u.Quantity
    variance: u.Quantity
    coefficient: u.Quantity


def _sampling_frame_interval(config):
    ho = _required(config.high_order_loop, "High-order loop", "frame_rate")
    lo = _required(config.low_order_loop, "Low-order loop", "frame_rate")
    high = float(ho.frame_interval.to_value(u.s))
    low = float(lo.frame_interval.to_value(u.s))
    if high != low:
        raise ValueError(
            "The sampling uncertainty model requires equal HO and LO loop rates"
        )
    return high


def _project_sampling_configuration(config):
    """Resolve the observing geometry used by the sampling calculations."""
    config = project_modal_geometry(config)
    low_order = _required(config.low_order_sources, "Guide stars", "wavelengths")
    return replace(
        config,
        low_order_sources=replace(
            low_order, directions=u.Quantity([star.position for star in config.ngs])
        ),
    )


def _ngs_optics(config, side, modal_order, reference_side):
    if config.pupil is None:
        raise ValueError("NGS sensing requires a resolved pupil")
    telescope = _required(config.telescope, "Telescope", "diameter")
    low_order = _required(config.low_order_sources, "Guide stars", "wavelengths")
    if len(low_order.wavelengths) != 1:
        raise ValueError("Require one shared guide-star sensing wavelength")
    detector = _required(
        config.low_order_detector,
        "Guide-star detector",
        "pixel_scale",
        "read_noise",
        "threshold",
    )
    wave = float(low_order.wavelengths.to_value(u.m)[0])
    amplitude = config.pupil.amplitude
    optical = optical_pupil(
        amplitude,
        np.zeros_like(amplitude),
        float(config.pupil.span.to_value(u.m)),
        float(telescope.diameter.to_value(u.m)),
        wave,
        side,
        modal_order,
        reference_side=reference_side,
    )
    pixel = wave / (optical.optical_size * optical.dx) * _MAS_PER_RADIAN
    pitch = float(detector.pixel_scale.to_value(u.mas / u.pix))
    if optical.optical_size * pixel / 2 < 2.5 * pitch + 70:
        raise ValueError(
            "Optical field does not cover the displaced five-pixel detector"
        )
    return optical, pixel, pitch, wave


def _ngs_photons_per_frame(config):
    dt = _sampling_frame_interval(config)
    return np.array([star.flux.to_value(u.photon / u.s) * dt for star in config.ngs])


def _prepare_sensing(
    configuration,
    wavelength,
    device,
    *,
    grid_settings,
    ngs_noise_covariance=None,
    sensor_workers=1,
):
    pupil = make_pupil(
        configuration.pupil.amplitude,
        configuration.pupil.science_path_opd.to_value(u.nm),
        float(configuration.pupil.span.to_value(u.m)),
        float(configuration.telescope.diameter.to_value(u.m)),
        wavelength,
        grid_settings.physical_side,
        grid_settings.modal_order,
    )
    optical, pixel, pitch, sensing_wave = _ngs_optics(
        configuration,
        grid_settings.sensor_side,
        grid_settings.modal_order,
        grid_settings._reference_side,
    )
    reference_wave = float(configuration.atmosphere.reference_wavelength.to_value(u.m))
    detector = configuration.low_order_detector
    precision = Precision.F32 if device == Backend.MPS else Precision.F64
    cpu = partial(_CpuSensorPropagation, derivative_workers=sensor_workers)
    propagation = dispatch(
        "prepare_ngs_propagation",
        device,
        precision,
        {
            (Backend.CPU, Precision.F32): cpu,
            (Backend.CPU, Precision.F64): cpu,
            (Backend.MPS, Precision.F32): MpsSensorPropagation,
        },
        optical,
    )
    conversion, _ = diffraction_calibration(
        optical, pixel, pitch, propagation=propagation
    )

    directions = configuration.low_order_sources.directions.to_value(u.rad)
    photons = _ngs_photons_per_frame(configuration)
    design = np.column_stack([pupil.coordinates, np.ones(len(pupil.coordinates))])
    coefficients = np.linalg.lstsq(design, pupil.basis[:2].T, rcond=None)[0]
    modal_to_angle = reference_wave / (2 * np.pi) * coefficients[:2] * _MAS_PER_RADIAN
    inverse_angle = np.linalg.inv(modal_to_angle)
    prior = None
    if ngs_noise_covariance is not None:
        transform = np.kron(np.eye(len(directions)), inverse_angle)
        prior = transform @ ngs_noise_covariance.to_value(u.mas**2) @ transform.T
    # The sensing grid uses unshifted polar rings. The science grid is staggered.
    field = ModalHoCorrection(
        configuration,
        pupil,
        wavelength * u.m,
        *grid_settings._sensing_grid,
        common_only=True,
    )
    gains, innovations, responses = [], [], []
    for count, theta in zip(photons, directions, strict=True):
        covariance = field.ngs_ho_covariance(theta) * (wavelength / sensing_wave) ** 2
        modes = range(2, len(pupil.basis))
        image, derivatives = propagation.calculate(covariance, modes)
        gain, innovation, response, _ = sensor_response(
            image,
            derivatives,
            pixel,
            pitch,
            count,
            conversion,
            len(directions),
            read_noise_e=float(detector.read_noise.value),
            threshold_e=float(detector.threshold.value),
        )
        gains.append(inverse_angle @ gain @ np.linalg.inv(inverse_angle))
        innovations.append(inverse_angle @ innovation @ inverse_angle.T)
        responses.append(inverse_angle @ response * reference_wave / sensing_wave)
    return pupil, (
        prior,
        np.array(gains),
        block_diag(*innovations),
        np.array(responses),
    )


class _PreparedGrid:
    """Own the fixed AO grid and the reference wavelength's noise lags."""

    def __init__(
        self,
        configuration,
        wavelength,
        exposures,
        grid,
        sensing,
        *,
        grid_settings,
        instantaneous=False,
        common_only=False,
    ):
        self.configuration = configuration
        self.pupil = configuration.pupil.amplitude
        self.physical, self.sensing = sensing
        self.radial_order, angular, period = grid
        self.grids = ((period, angular),)
        self.instantaneous = instantaneous
        self.common_only = common_only
        self.science_side = grid_settings.optical_side
        self.modal_order = grid_settings.modal_order
        self.reference_side = grid_settings._reference_side
        self.angular_offset = grid_settings.angular_offset
        self.spectral_interval = grid_settings.spectral_interval_s
        if common_only:
            ho = _required(
                configuration.high_order_loop, "High-order loop", "frame_rate"
            )
            self.dt = float(ho.frame_interval.to_value(u.s))
        else:
            self.dt = _sampling_frame_interval(configuration)
        self.windows = {}
        for time in exposures:
            frames = round(time / self.dt)
            window = 1 - np.arange(frames) / frames
            window[0] = 0.5
            self.windows[time] = window
        self.max_count = max(map(len, self.windows.values()), default=1)
        self._context = None
        self._noise_lags = None
        self._set_optics(wavelength)

    def _set_optics(self, wave):
        config = self.configuration
        support = float(config.pupil.span.to_value(u.m))
        diameter = float(config.telescope.diameter.to_value(u.m))
        self.optical = optical_pupil(
            self.pupil,
            config.pupil.science_path_opd.value,
            support,
            diameter,
            wave,
            self.science_side,
            self.modal_order,
            reference_side=self.reference_side,
        )

        self.metadata = {
            "support_m": support,
            "wavelength_m": wave,
            "pixel_scale_mas": wave
            / (self.optical.optical_size * self.optical.dx)
            * _MAS_PER_RADIAN,
        }

    def at_science_optics(self, wave):
        view = copy(self)
        view._set_optics(wave)
        if self._context is not None:
            ratio = self.metadata["wavelength_m"] / wave
            view._context = self._context.at_wavelength(wave * u.m)
            view._noise_lags = self._noise_lags * ratio**2
        return view

    def context(self, period, angular):
        if (period, angular) != self.grids[0]:
            raise ValueError("Fourier grid does not match the prepared request")
        if self._context is None:
            prior, gains, innovations, responses = self.sensing
            config = self.configuration
            wave = self.metadata["wavelength_m"]
            context = FieldCovariance(
                config,
                self.physical,
                wave * u.m,
                self.radial_order,
                angular,
                period,
                self.spectral_interval,
                instantaneous=self.instantaneous,
                tilt_noise_prior=prior,
                sensing_gains=gains,
                sensing_ho=responses,
                angular_offset=self.angular_offset,
                common_only=self.common_only,
            )
            if innovations is None:
                self._noise_lags = np.zeros((self.max_count, 2, 2))
            else:
                r = context.tilt_reconstructor
                lo = config.low_order_loop
                self._noise_lags = (
                    integrator_noise_lags(
                        context.tilt_feedback,
                        r @ innovations @ r.T,
                        float(lo.gain.value),
                        int(lo.delay_frames),
                        self.max_count,
                    )
                    * context.scale**2
                )
            self._context = context
        return self._context

    def point_lags(self, position, *, terms=None):
        period, angular = self.grids[0]
        context = self.context(period, angular)
        direction = np.asarray(position) * ARCSEC
        frames = round(period / self.dt)
        if self.max_count == 1:
            residual = context.residual_response(direction, terms=terms)
            weights = context.zero_lag_weights(frames)
            lags = ((residual * weights) @ residual.conj().T).real[None]
        else:
            spectrum = context.spectrum(direction, terms=terms)
            lags = atmospheric_lags(spectrum, frames, self.max_count)
        lags[:, :2, :2] += self._noise_lags
        return lags
