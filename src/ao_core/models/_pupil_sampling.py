"""Restore modal HO and LO corrections on the cropped science pupil."""

from copy import copy

import numpy as np
from astropy import units as u

from ._compact_optics import CompactPupilOptics
from ._temporal_pupil import atmospheric_offset_covariance, half_plane_correction_lags
from .cache import _cache_key
from .ho._modal import SETUP_TILE_NODES, ModalHoCorrection, project_modal_geometry
from .ho._model import _common_optical_inputs
from .ho._reduced import has_directional_modal_correction
from .pupil import ARCSEC, make_pupil, optical_pupil

_PUPIL_SIDE = 32

def _full_sampling_nodes(settings, duration):
    minimum = (
        settings.full_min_radial_nodes or settings.science_min_radial_nodes,
        settings.full_min_angular_nodes or settings.science_min_angular_nodes,
    )
    return settings._science_nodes(duration, minimum=minimum)


def _temporal_fourier_count(diameter, winds, dt, frames):
    moving = winds[winds > 0]
    crossing = 4 * diameter / moving.min() / dt if len(moving) else 0
    return int(np.ceil(max(2 * frames, crossing)))


class PupilSampling:
    """Prepare the modal correction and pupil used by Full uncertainty."""

    def __init__(self, config, wave, duration, dt, frames, *, atmospheric_lags=None, prepare_lags=True):
        settings = config.sampling_uncertainty_model
        projected = project_modal_geometry(config)
        pupil = config.pupil
        diameter = config.telescope.diameter.to_value(u.m)
        optics_inputs = (
            pupil.amplitude,
            pupil.science_path_opd.to_value(u.nm),
            pupil.span.to_value(u.m),
            diameter,
            wave,
        )
        order = settings.full_zernike_radial_order or settings.zernike_radial_order
        reference = settings.full_modal_pupil_samples or settings.modal_pupil_samples
        modal = make_pupil(*optics_inputs, reference, order)
        optical = optical_pupil(
            *optics_inputs, _PUPIL_SIDE, order, reference_side=reference
        )
        atmosphere = projected.atmosphere
        self.atmosphere, self.dt = atmosphere, dt
        self.optics = optics = CompactPupilOptics(
            pupil,
            optical,
            atmosphere,
            diameter,
            wave,
            _PUPIL_SIDE,
            remove_science_tilt=True,
        )
        self.directional = has_directional_modal_correction(config)
        radial, angular = _full_sampling_nodes(settings, duration)
        self.correction = correction = ModalHoCorrection(
            projected,
            modal,
            wave * u.m,
            radial,
            angular,
            angular_offset=0.5,
            instantaneous=True,
            compact=True,
            common_only=not self.directional,
        )
        rings_per_tile = max(1, SETUP_TILE_NODES // correction.angular_samples)
        self.rings = [
            slice(start, min(start + rings_per_tile, radial))
            for start in range(0, radial, rings_per_tile)
        ]
        offsets, self.pairs = optics.pupil_offsets
        if not prepare_lags:
            self.atmosphere_at_frame = None
        elif atmospheric_lags is not None and np.array_equal(atmospheric_lags[0], offsets):
            self.atmosphere_at_frame = atmospheric_lags[1]
        else:
            self.atmosphere_at_frame = atmospheric_offset_covariance(atmosphere, dt, offsets)
        self.atmospheric_lags = offsets, self.atmosphere_at_frame
        positions = optics.pupil.coordinates
        self.waves = np.exp(
            2j * np.pi * (positions @ np.stack((correction.fx, correction.fy)))
        )
        self.ramps = (positions - positions.mean(axis=0)) * (
            2 * np.pi * ARCSEC / 1000 / wave
        )
        self.projection, _ = np.linalg.qr(
            np.column_stack((np.ones(len(positions)), optics.tilt))
        )
        self.basis = np.column_stack(
            (self.ramps, self._remove_tilt(optics.pupil.basis[2:].T))
        )
        winds = atmosphere.wind_speeds.to_value(u.m / u.s)
        self.native_count = _temporal_fourier_count(diameter, winds, dt, frames)
        self.bins = np.rint(correction.frequencies * (self.native_count * dt)).astype(
            int
        )

    @classmethod
    def prepare(cls, config, wave, duration, dt, frames):
        """Prepare the reusable pupil and correction before attaching per-request lags."""
        return cls(config, wave, duration, dt, frames, prepare_lags=False)

    @staticmethod
    def preparation_key(config, wave, duration, dt, frames):
        settings = config.sampling_uncertainty_model
        return _cache_key(
            "full-uncertainty", *_common_optical_inputs(config), config.pupil,
            config.mirrors, config.mirror_geometries, config.residual_high_order_loop,
            config.inversion_floor, config.estimator_regularization, settings, wave,
            _full_sampling_nodes(settings, duration), dt,
            frames,
        )

    def for_request(self, atmospheric_lags):
        """Bind a fresh lag memo or share the active request's compatible one."""
        prepared = copy(self)
        offsets = self.atmospheric_lags[0]
        if atmospheric_lags is None or not np.array_equal(atmospheric_lags[0], offsets):
            at_frame = atmospheric_offset_covariance(self.atmosphere, self.dt, offsets)
        else:
            at_frame = atmospheric_lags[1]
        prepared.atmosphere_at_frame = at_frame
        prepared.atmospheric_lags = offsets, at_frame
        return prepared

    def _remove_tilt(self, values):
        q = self.projection
        return values - q @ (q.T @ values)

    def field(self, position):
        """Resolve the directional HO response for one science field position."""
        context = self.correction
        direction = position * ARCSEC
        high = context.common
        if self.directional:
            angular = context.angular_samples
            reconstructor = context.field_reconstructors(
                direction[None], self.rings, angular
            )
            high = np.empty_like(context.common)
            for layer in context.layer_slices:
                for ring in self.rings:
                    tile = slice(
                        layer.start + ring.start * angular,
                        layer.start + ring.stop * angular,
                    )
                    high[:, tile] = context.field_correction(reconstructor, tile, 1)[0]
        phase = np.exp(2j * np.pi * (context.spatial @ direction))
        return high, phase

    def lags(self, position, residual_tilt, indices, noise, dtype, *, field=None):
        """Yield one pupil covariance per lag, including mixed HO–LO terms."""
        context = self.correction
        high, phase = self.field(position) if field is None else field
        # The restored phase is the tilt-removed atmospheric source minus
        # the modal HO correction plus the residual LO angular ramp.
        correction = np.vstack((-residual_tilt / context.scale, high))
        blocks = half_plane_correction_lags(
            phase,
            correction,
            context.weights,
            self.bins,
            indices,
            self.native_count,
            self.waves,
        )
        for frame, modal, left, right in zip(indices, *blocks, strict=True):
            atmosphere = self.atmosphere_at_frame(int(frame))[self.pairs]
            atmosphere = self._remove_tilt(self._remove_tilt(atmosphere).T).T
            left, right = self._remove_tilt(left), self._remove_tilt(right)
            basis = self.basis
            phase = atmosphere + (basis @ modal - left) @ basis.T - (right @ basis.T).T
            covariance = (
                context.scale**2 * phase + self.ramps @ noise[frame] @ self.ramps.T
            )
            yield covariance.astype(dtype, copy=False)
